import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { rspack } from "@rspack/core";
import { preparePublicCell } from "../benchmarks/public-cell.mjs";

const context = import.meta.dirname;
const benchmarkDir = join(context, "../benchmarks");
const prerenderDir = join(context, "node_modules/.cache/vesperforge-site");
const prerenderFile = join(prerenderDir, "prerender.cjs");
const require = createRequire(import.meta.url);
const reactLicense = readFileSync(join(dirname(require.resolve("react/package.json")), "LICENSE"), "utf8");

const jsx = {
  test: /\.jsx$/,
  loader: "builtin:swc-loader",
  options: {
    jsc: {
      parser: { syntax: "ecmascript", jsx: true },
      transform: { react: { runtime: "automatic" } },
    },
  },
};

class PrerenderPlugin {
  apply(compiler) {
    compiler.hooks.thisCompilation.tap("PrerenderPlugin", (compilation) => {
      compilation.hooks.processAssets.tap(
        { name: "PrerenderPlugin", stage: rspack.Compilation.PROCESS_ASSETS_STAGE_REPORT },
        () => {
          const files = compilation.entrypoints.get("site").getFiles();
          const styles = files.filter((file) => file.endsWith(".css")).map((file) => `/${file}`);
          const scripts = files.filter((file) => file.endsWith(".js")).map((file) => `/${file}`);
          delete require.cache[prerenderFile];
          const { renderIndex, renderNotFound } = require(prerenderFile);
          compilation.emitAsset("index.html", new rspack.sources.RawSource(renderIndex(styles, scripts)));
          compilation.emitAsset("404.html", new rspack.sources.RawSource(renderNotFound(styles)));
        },
      );
    });
  }
}

const shared = { context, mode: "production", devtool: false };
export default [
  {
    ...shared,
    name: "prerender",
    target: "node",
    entry: "./src/prerender.jsx",
    output: {
      path: prerenderDir,
      filename: "prerender.cjs",
      library: { type: "commonjs2" },
    },
    externalsType: "commonjs",
    externals: [/^react(?:-dom)?(?:\/|$)/],
    module: { rules: [jsx] },
    optimization: { minimize: false },
  },
  {
    ...shared,
    name: "site",
    dependencies: ["prerender"],
    target: "web",
    entry: { site: "./src/client.jsx" },
    output: {
      path: join(context, "dist"),
      publicPath: "/",
      filename: "assets/[name]-[contenthash:8].js",
      chunkFilename: "assets/[name]-[contenthash:8].js",
      cssFilename: "assets/[name]-[contenthash:8].css",
      cssChunkFilename: "assets/[name]-[contenthash:8].css",
      assetModuleFilename: "assets/[name]-[contenthash:8][ext]",
      clean: true,
    },
    module: {
      rules: [
        jsx,
        {
          test: (resource) => resource === join(context, "../benchmarks/catalog.json"),
          type: "json",
          parser: {
            parse: (source) => JSON.parse(source, (key, value) => key === "publicCheckpoints" ? undefined : value),
          },
        },
        {
          include: join(benchmarkDir, "results"),
          test: /\.json$/,
          type: "json",
          parser: {
            parse: (source) => JSON.parse(source, (_, value) =>
              value && typeof value === "object" && Object.hasOwn(value, "provenance") ? preparePublicCell(value) : value),
          },
        },
        { test: /\.css$/i, type: "css" },
        { test: /\.(woff2?|ttf|otf|svg|ico|png|jpe?g|gif|webp|avif)$/i, type: "asset/resource" },
      ],
    },
    plugins: [
      new rspack.NormalModuleReplacementPlugin(/^\.\/public-cell\.mjs$/, join(context, "src/data/public-cell.js")),
      new rspack.CopyRspackPlugin({
        patterns: [
          { from: "public", to: ".", info: { minimized: true } },
        ],
      }),
      new rspack.BannerPlugin({ banner: `@license React
${reactLicense}`, entryOnly: true, test: /\.js$/ }),
      new PrerenderPlugin(),
    ],
    optimization: {
      minimizer: [
        new rspack.SwcJsMinimizerRspackPlugin({ extractComments: true }),
        new rspack.LightningCssMinimizerRspackPlugin(),
      ],
    },
    performance: { hints: false },
  },
];

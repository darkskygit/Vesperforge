import { rspack } from "@rspack/core";
import config from "../rspack.config.mjs";
import { serve } from "./serve.mjs";

const compiler = rspack(config);
let serving = false;
compiler.watch({}, (error, stats) => {
  if (error) {
    console.error(error);
    process.exitCode = 1;
    compiler.close(() => {});
    return;
  }
  console.log(stats.toString({ preset: "errors-warnings" }));
  if (!serving && !stats.hasErrors()) {
    serve(Number(process.argv[2] ?? process.env.PORT ?? 5173));
    serving = true;
  }
});

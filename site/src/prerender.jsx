import { renderToStaticMarkup, renderToString } from "react-dom/server";
import { App } from "./App.jsx";
import { NotFound } from "./components/NotFound.jsx";
import { ogReadouts } from "./data/preview.js";

export { Benchmarks, BenchNote, ModelPanel } from "./components/Benchmarks.jsx";
export { FullTable, ResultRows } from "./components/FullTable.jsx";
export { ScalePanel, ScalingChart } from "./components/ScalingChart.jsx";
export { ScalingReadout } from "./components/ScalingReadout.jsx";
export { LeadTag } from "./components/Bar.jsx";

function IndexMetadata() {
  const r = ogReadouts();
  const alt = `The Vesperforge mark and name on anodized silver, above measured figures: ${r.prefill} tok/s ${r.context} prefill, ${r.fourDecode} tok/s across four ${r.context} sessions, and up to ${r.maxSpeedup} faster decode than oMLX.`;
  return (
    <>
      <title>Vesperforge: native inference for Apple silicon</title>
      <meta name="description" content="Vesperforge runs million-token language models, image generation and upscaling natively on Apple silicon, in Rust and Metal, with an OpenAI-compatible server. No Python." />
      <meta property="og:title" content="Vesperforge" />
      <meta property="og:description" content="Frontier models at full speed, on the Mac on your desk." />
      <meta property="og:url" content="https://vesperforge.dev/" />
      <meta property="og:type" content="website" />
      <meta property="og:site_name" content="Vesperforge" />
      <meta property="og:image" content="https://vesperforge.dev/og.png" />
      <meta property="og:image:type" content="image/png" />
      <meta property="og:image:width" content="1200" />
      <meta property="og:image:height" content="630" />
      <meta name="twitter:card" content="summary_large_image" />
      <meta name="twitter:title" content="Vesperforge" />
      <meta name="twitter:description" content="Frontier models at full speed, on the Mac on your desk." />
      <meta name="twitter:image" content="https://vesperforge.dev/og.png" />
      <meta property="og:image:alt" content={alt} />
      <meta name="twitter:image:alt" content={alt} />
      <link rel="canonical" href="https://vesperforge.dev/" />
    </>
  );
}

function Page({ styles, scripts = [], notFound = false, children }) {
  return (
    <html lang="en-US" data-theme="dark">
      <head>
        <meta charSet="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <meta name="theme-color" content="#0b0c0e" />
        <meta name="color-scheme" content="dark light" />
        {notFound ? <>
          <meta name="robots" content="noindex" />
          <title>Not found: Vesperforge</title>
        </> : <IndexMetadata />}
        <link rel="icon" type="image/svg+xml" href="/favicon.svg" />
        <link rel="apple-touch-icon" href="/apple-touch-icon.png" />
        <script src="/theme.js"></script>
        {styles.map((src) => <link key={src} rel="stylesheet" href={src} />)}
        {scripts.map((src) => <script key={src} src={src} defer />)}
      </head>
      <body>{children}</body>
    </html>
  );
}

export function renderIndex(styles, scripts) {
  return "<!doctype html>" + renderToString(<Page styles={styles} scripts={scripts}><div id="app"><App /></div></Page>);
}

export function renderNotFound(styles) {
  return "<!doctype html>" + renderToStaticMarkup(<Page styles={styles} notFound><NotFound /></Page>);
}

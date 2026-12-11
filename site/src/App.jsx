import { AppleSiliconSection } from "./components/AppleSiliconSection.jsx";
import { BenchmarksSection } from "./components/BenchmarksSection.jsx";
import { Footer } from "./components/Footer.jsx";
import { Header } from "./components/Header.jsx";
import { Hero } from "./components/Hero.jsx";
import { ModelsSection } from "./components/ModelsSection.jsx";
import { QuickstartSection } from "./components/QuickstartSection.jsx";
import { useTheme } from "./components/ThemeSwitch.jsx";
import { WhySection } from "./components/WhySection.jsx";

export function App() {
  const theme = useTheme();
  return (
    <>
      <a href="#main" className="skip">Skip to content</a>
      <svg className="defs" aria-hidden="true" focusable="false">
        <defs>
          <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect className="hatch-ground" width="6" height="6" />
            <line className="hatch-line" x1="0" y1="0" x2="0" y2="6" />
          </pattern>
          {/* The wash under Vesperforge's line in the context charts (.scale-area); colors from tokens. */}
          <linearGradient id="scale-fill" x1="0" y1="0" x2="0" y2="1">
            <stop className="scale-fill-top" offset="0" />
            <stop className="scale-fill-bottom" offset="1" />
          </linearGradient>
        </defs>
      </svg>
      <Header theme={theme} />
      <main id="main">
        <Hero />
        <BenchmarksSection />
        <WhySection />
        <AppleSiliconSection />
        <ModelsSection />
        <QuickstartSection />
      </main>
      <Footer theme={theme} />
    </>
  );
}

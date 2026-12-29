import type { Metadata } from "next";
import { Sofia_Sans, Sofia_Sans_Condensed, Sofia_Sans_Extra_Condensed } from "next/font/google";
import type { ReactNode } from "react";
import { Logo } from "../components/Logo.tsx";
import { isSample, lastRace, season } from "../lib/data.ts";
import "./globals.css";

const sans = Sofia_Sans({ subsets: ["latin", "latin-ext"], weight: ["400", "600"], variable: "--sans" });
const condensed = Sofia_Sans_Condensed({
  subsets: ["latin", "latin-ext"],
  weight: ["500", "700", "800"],
  variable: "--condensed",
});
const head = Sofia_Sans_Extra_Condensed({ subsets: ["latin", "latin-ext"], weight: ["700", "800"], variable: "--head" });

export const metadata: Metadata = {
  metadataBase: new URL("https://www.tracksidelabs.com"),
  title: { default: "Trackside Labs", template: "%s | Trackside Labs" },
  description: "Where every race was won and lost, in seconds, beside what was predicted.",
  // "./" is the page itself, so every page names its one address, whichever host served it.
  alternates: { canonical: "./" },
  openGraph: { siteName: "Trackside Labs", type: "website", url: "./" },
};

export default function Layout({ children }: { children: ReactNode }) {
  const all = season();
  return (
    <html lang="en" className={`${sans.variable} ${condensed.variable} ${head.variable}`}>
      <body>
        <a className="skip" href="#main">
          Skip to content
        </a>
        <header className="top">
          <a className="brand" href="/">
            <Logo />
          </a>
          <nav aria-label="Main">
            <a href={`/races/${lastRace(all).slug}`}>Races</a>
            <a href={`/teams/${all.year}`}>Teams</a>
            <a href={`/accuracy/${all.year}`}>Accuracy</a>
          </nav>
        </header>
        <main id="main">{children}</main>
        <footer className="bottom">
          <div>
            {isSample && <p>Sample data: a few races of 2026 and a made-up next race.</p>}
            <p>
              Trackside Labs is unofficial and not associated in any way with the Formula 1 companies. Timing data from{" "}
              <a href="https://openf1.org">OpenF1</a> (CC BY-NC-SA 4.0) and FastF1.
            </p>
          </div>
          <a className="admin" href="https://app.tracksidelabs.com/?admin" rel="nofollow">
            Admin login
          </a>
        </footer>
      </body>
    </html>
  );
}

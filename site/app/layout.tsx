import type { Metadata } from "next";
import { Sofia_Sans, Sofia_Sans_Extra_Condensed } from "next/font/google";
import type { ReactNode } from "react";
import { Logo } from "../components/Logo.tsx";
import { isSample } from "../lib/data.ts";
import "./globals.css";

const sans = Sofia_Sans({ subsets: ["latin", "latin-ext"], weight: ["400", "600"], variable: "--sans" });
const condensed = Sofia_Sans_Extra_Condensed({
  subsets: ["latin", "latin-ext"],
  weight: ["500", "700", "800"],
  variable: "--condensed",
});

export const metadata: Metadata = {
  title: { default: "Trackside Labs", template: "%s | Trackside Labs" },
  description: "Where every race was won and lost, in seconds, and what we forecast before it.",
};

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${sans.variable} ${condensed.variable}`}>
      <body>
        <a className="skip" href="#main">
          Skip to content
        </a>
        <header className="top">
          <a className="brand" href="/">
            <Logo />
          </a>
          <nav aria-label="Main">
            <a href="/teams">Teams</a>
            <a href="/charts">Charts</a>
          </nav>
        </header>
        <main id="main">{children}</main>
        <footer className="bottom">
          {isSample && <p>Sample data: a few races of 2026, not the full season.</p>}
          <p>
            Trackside Labs is unofficial and not associated in any way with the Formula 1 companies. Timing data from{" "}
            <a href="https://openf1.org">OpenF1</a> (CC BY-NC-SA 4.0) and FastF1.
          </p>
        </footer>
      </body>
    </html>
  );
}

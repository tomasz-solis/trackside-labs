import type { ReactNode } from "react";
import type { SeasonPage } from "../lib/schema.ts";
import { Covered } from "./Covered.tsx";
import styles from "./Views.module.css";

const VIEWS = { "": "Team pace", "/drivers": "Drivers" };

type Props = { path: keyof typeof VIEWS; season: SeasonPage; headline: string; lead: string; children: ReactNode };

/** Half of the Teams tab, cars or drivers: the way to the other, a finding, then one set of choices for all that follows. */
export function View({ path, season, headline, lead, children }: Props) {
  return (
    <>
      <nav className={styles.views} aria-label="Teams">
        {Object.entries(VIEWS).map(([href, name]) => (
          <a key={href} href={`/teams/${season.year}${href}`} aria-current={href === path ? "page" : undefined}>
            {name}
          </a>
        ))}
      </nav>
      <div className="opening">
        <h1>{headline}</h1>
        <div>
          <p className="lead">{lead}</p>
          <Covered season={season} page={(year) => `/teams/${year}${path}`} />
        </div>
      </div>
      {children}
    </>
  );
}

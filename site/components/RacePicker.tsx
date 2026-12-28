import { Fragment } from "react";
import { seasons } from "../lib/data.ts";
import type { SeasonPage } from "../lib/schema.ts";
import styles from "./RacePicker.module.css";

/**
 * The dropdown of a season's races, in calendar order, and a way to the other seasons. It holds links, not
 * options: every race keeps its own address, and the arrow keys never leave the page by accident.
 */
export function RacePicker({ season, slug }: { season: SeasonPage; slug: string }) {
  const races = [...season.races, ...season.upcoming];
  const others = seasons().filter((one) => one.year !== season.year);
  return (
    <nav className={styles.bar} aria-label="Races">
      <span aria-hidden="true">Race</span>
      <button type="button" popoverTarget="races" className={styles.box}>
        <span className="sr">Race: </span>
        {races.find((race) => race.slug === slug)?.place}
        <svg viewBox="0 0 12 8" aria-hidden="true">
          <path d="M1 1.5l5 5 5-5" />
        </svg>
      </button>
      <ol id="races" popover="auto" className={styles.list}>
        {races.map((race) => (
          <li key={race.slug}>
            <a href={`/races/${race.slug}`} aria-current={race.slug === slug ? "page" : undefined}>
              <span>{race.round}</span> {race.place}
            </a>
          </li>
        ))}
      </ol>
      {others.length > 0 && (
        <p>
          Also:{" "}
          {others.map(({ year, races, upcoming }) => (
            <Fragment key={year}>
              <a href={`/races/${(races.at(-1) ?? upcoming[0])!.slug}`}>{year}</a>{" "}
            </Fragment>
          ))}
        </p>
      )}
    </nav>
  );
}

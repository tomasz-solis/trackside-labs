import { versions } from "../lib/accuracy.ts";
import type { SeasonPage } from "../lib/schema.ts";
import styles from "./Moments.module.css";

/** What each model version of the season changed. Shown when the reader asks for the versions. */
export function Versions({ season }: { season: SeasonPage }) {
  const place = (round: string) => season.races.find((race) => String(race.round) === round)!.place;
  return (
    <section className={styles.versions}>
      <h2>What each model version changed</h2>
      <ol>
        {versions(season, "race").map(({ version, what, round }) => (
          <li key={version}>
            <b>{version}</b>
            <span>
              {what} <em>{round ? `From ${place(round)}.` : "None of these predictions used it."}</em>
            </span>
          </li>
        ))}
      </ol>
    </section>
  );
}

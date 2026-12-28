import { worst, type Scored } from "../lib/accuracy.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { RaceName } from "./RaceName.tsx";
import styles from "./Worst.module.css";

/** The three races furthest off in a session, and what happened in them. */
export function Worst({ season, session }: { season: SeasonPage; session: Scored }) {
  const races = worst(season, session);
  return (
    <div>
      <h2>{session === "race" ? "Races" : "Qualifyings"} furthest off, and why</h2>
      {races.length === 0 && <p>No prediction to check yet.</p>}
      <ol className={styles.worst}>
        {races.map(({ race, off, reasons }) => (
          <li key={race.slug}>
            <h3>
              <RaceName race={race} />, {off}
            </h3>
            {reasons.map((reason) => (
              <p key={reason}>{reason}</p>
            ))}
          </li>
        ))}
      </ol>
    </div>
  );
}

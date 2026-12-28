import { reviewed } from "../lib/data.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { raceLine, winsFinding } from "../lib/story.ts";
import { RaceName } from "./RaceName.tsx";
import styles from "./Worst.module.css";

/** Who won the most races, and the last three before the one home is about. */
export function RacesBefore({ season }: { season: SeasonPage }) {
  const before = season.races.slice(-4, -1).reverse();
  if (!before.length) return null;
  return (
    <div>
      <h2>Race wins</h2>
      <p className="finding">{winsFinding(season)}</p>
      <ol className={styles.worst}>
        {before.map((race) => (
          <li key={race.slug}>
            <h3>
              <RaceName race={race} />
            </h3>
            <p>{raceLine(race, season.names)}</p>
          </li>
        ))}
      </ol>
      {reviewed(season) && (
        <p className="note">
          <a href={`/${season.year}`}>The {season.year} title race, points and every race</a>
        </p>
      )}
    </div>
  );
}

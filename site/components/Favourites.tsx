import { Fragment } from "react";
import type { SeasonRace } from "../lib/schema.ts";
import styles from "./Favourites.module.css";

/** One circle per race, filled when that driver won: the predicted winner, and the driver fastest in qualifying. */
export function Favourites({ races }: { races: readonly SeasonRace[] }) {
  if (races.length === 0) return null;
  const picks = [
    ["Predicted winner", races.map((race) => race.favourite === race.winner)],
    ["Fastest in qualifying", races.map((race) => race.fastest_in_qualifying === race.winner)],
  ] as const;
  return (
    <div>
      {picks.map(([name, won]) => (
        <Fragment key={name}>
          <p className={styles.row}>
            {name} <span>{won.filter(Boolean).length} of {races.length}</span>
          </p>
          <div className={styles.marks} aria-hidden="true">
            {won.map((one, index) => (
              <i key={index} className={one ? styles.won : undefined} />
            ))}
          </div>
        </Fragment>
      ))}
      <p className={styles.ends}>
        <span>{races[0]!.place}</span>
        <span>{races.length > 1 && races.at(-1)!.place}</span>
      </p>
      <p className="note">One circle for each predicted race. Filled: that driver won.</p>
    </div>
  );
}

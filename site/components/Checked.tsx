import { missing } from "../lib/accuracy.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { RaceName } from "./RaceName.tsx";
import styles from "./TeamRaces.module.css";

/** The numbers behind the accuracy page: who was predicted to win, who won, and how far off the predictions were. */
export function Checked({ season }: { season: SeasonPage }) {
  const name = (driver: string | null) => (driver ? (season.names[driver] ?? driver) : "–");
  const off = (values: Record<string, number>, round: number) => values[String(round)]?.toFixed(1) ?? "–";
  return (
    <>
      <table className={styles.table}>
        <thead>
          <tr>
            <th scope="col" rowSpan={2}>
              Race
            </th>
            <th scope="col" rowSpan={2}>
              Predicted
            </th>
            <th scope="col" rowSpan={2}>
              Winner
            </th>
            <th scope="colgroup" colSpan={2}>
              Places off
            </th>
          </tr>
          <tr>
            <th scope="col">
              <abbr title="Qualifying">Quali</abbr>
            </th>
            <th scope="col">Race</th>
          </tr>
        </thead>
        <tbody>
          {season.races.map((race) => (
            <tr key={race.slug}>
              <th scope="row">
                <RaceName race={race} />
              </th>
              <td>{name(race.favourite)}</td>
              <td>{name(race.winner)}</td>
              <td>{off(season.qualifying_accuracy.ours, race.round)}</td>
              <td>{off(season.race_accuracy.ours, race.round)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        Predicted: the driver first in the race prediction made at the chosen moment. {missing(season, "race")} These are the
        predictions as saved at the time, from every model version of that season.
      </p>
    </>
  );
}

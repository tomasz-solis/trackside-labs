import { missing } from "../lib/accuracy.ts";
import { seconds } from "../lib/chart.ts";
import type { SeasonPage, SeasonRace } from "../lib/schema.ts";
import { RaceName } from "./RaceName.tsx";
import styles from "./Season.module.css";

const LOST = { opening: "Opening lap", stops: "Stops and safety cars", racing: "Racing laps" };
const lost = ({ margin, biggest_loss: part }: SeasonRace) => (margin === null ? "–" : part ? LOST[part] : "No single part");

/** Every race of a season: who won, by how much, and who was predicted to. */
export function SeasonRaces({ season }: { season: SeasonPage }) {
  const { races, names } = season;
  const name = (driver: string | null) => (driver ? (names[driver] ?? driver) : "–");
  const most = Math.max(1, ...races.map((race) => race.margin ?? 0));
  return (
    <>
      <table className={`${styles.table} ${styles.races}`}>
        <thead>
          <tr>
            <th scope="col">Race</th>
            <th scope="col">Winner</th>
            <th scope="col" colSpan={2}>
              Winning margin, s
            </th>
            <th scope="col">Predicted winner</th>
            <th scope="col">Where second place lost most</th>
          </tr>
        </thead>
        <tbody>
          {races.map((race) => (
            <tr key={race.slug}>
              <th scope="row">
                <RaceName race={race} />
              </th>
              <td className={styles.winner}>{name(race.winner)}</td>
              <td className={styles.bar} aria-hidden="true">
                <i style={{ width: `${((100 * (race.margin ?? 0)) / most).toFixed(1)}%` }} />
              </td>
              <td className={styles.number}>{race.margin === null ? "–" : seconds(race.margin)}</td>
              <td className={race.favourite_won ? `${styles.predicted} ${styles.right}` : styles.predicted}>
                <small>Predicted: </small>
                {race.favourite ? name(race.favourite) : "none"}
              </td>
              <td className={styles.lost}>{lost(race)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        Bold name: the predicted winner won. {missing(season, "race")}{" "}
        {races
          .filter((race) => race.margin === null)
          .map(({ place, no_margin_reason: reason }) => `${place} has no margin${reason ? `: ${reason}` : ""}.`)
          .join(" ")}
      </p>
    </>
  );
}

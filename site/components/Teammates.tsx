import type { SeasonPage } from "../lib/schema.ts";
import { headToHead, leftOut, type Duel } from "../lib/teammates.ts";
import { pageOf } from "../lib/teams.ts";
import styles from "./Teammates.module.css";

const Result = ({ duel: { score, gap } }: { duel: Duel }) => (
  <td>
    <strong>{score.join(" : ")}</strong>
    <span>{gap}</span>
  </td>
);

/** Every pair of teammates in one table, in qualifying and in the race. */
export function Teammates({ season }: { season: SeasonPage }) {
  const rows = headToHead(season);
  if (!rows.length) return null;
  return (
    <section className={styles.part}>
      <h2>Teammates head to head</h2>
      <table className={styles.table}>
        <thead>
          <tr>
            <th scope="col">Teammates</th>
            <th scope="col">Qualifying</th>
            <th scope="col">Race pace</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ team, names, qualifying, race }) => (
            <tr key={team}>
              <th scope="row">
                <strong>{names.join(" : ")}</strong>
                <a href={pageOf(season.year, team)}>{team}</a>
              </th>
              <Result duel={qualifying} />
              <Result duel={race} />
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        The score counts the sessions in which each driver was faster. Below it: who is typically faster, when the races agree on it.
        Qualifying compares best laps, the race compares pace on racing laps. Races without enough clean laps from both do not count.
        {leftOut(rows)}
      </p>
    </section>
  );
}

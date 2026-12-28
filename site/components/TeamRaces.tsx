import type { SeasonPage, TeamPace } from "../lib/schema.ts";
import { RaceName } from "./RaceName.tsx";
import styles from "./TeamRaces.module.css";

/** The numbers behind every chart of a car. */
export function TeamRaces({ season, team }: { season: SeasonPage; team: TeamPace }) {
  const { slow, medium, fast } = team.corners;
  const columns = [
    [team.qualifying, 2],
    [team.by_round, 2],
    [team.top_speed, 1],
    [slow.by_round, 1],
    [medium.by_round, 1],
    [fast.by_round, 1],
  ] as const;

  return (
    <>
      <table className={styles.table}>
        <thead>
          <tr>
            <th scope="col" rowSpan={2}>
              Race
            </th>
            <th scope="colgroup" colSpan={2}>
              Pace
            </th>
            <th scope="col" rowSpan={2}>
              Top speed
            </th>
            <th scope="colgroup" colSpan={3}>
              Corners
            </th>
          </tr>
          <tr>
            <th scope="col">
              <abbr title="Qualifying">Quali</abbr>
            </th>
            <th scope="col">Race</th>
            <th scope="col">Slow</th>
            <th scope="col">Medium</th>
            <th scope="col">Fast</th>
          </tr>
        </thead>
        <tbody>
          {season.races
            .filter((race) => race.winner !== null)
            .map((race) => (
              <tr key={race.slug}>
                <th scope="row">
                  <RaceName race={race} />
                </th>
                {columns.map(([values, digits], index) => {
                  const value = values[String(race.round)];
                  return <td key={index}>{value === undefined ? "–" : value.toFixed(digits)}</td>;
                })}
              </tr>
            ))}
        </tbody>
      </table>
      <p className="note">
        How much slower than the fastest team: seconds in qualifying, seconds a lap in the race, km/h of top speed and
        percent in corners. A dash means there was nothing fair to compare.
      </p>
    </>
  );
}

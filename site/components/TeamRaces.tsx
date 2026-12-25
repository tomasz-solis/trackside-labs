import { signed, signedPace } from "../lib/chart.ts";
import type { SeasonPage, TeamPace } from "../lib/schema.ts";
import styles from "./TeamRaces.module.css";

/** The numbers behind every chart on a team page. */
export function TeamRaces({ season, team }: { season: SeasonPage; team: TeamPace }) {
  const pair = team.pairs[0];
  const name = (driver: string) => season.names[driver] ?? driver;
  const cell = (values: Record<string, number> | undefined, round: number, write: (value: number) => string) => {
    const value = values?.[String(round)];
    return <td>{value === undefined ? "–" : write(value)}</td>;
  };

  return (
    <>
      <table className={styles.table}>
        <thead>
          <tr>
            <th scope="col" rowSpan={2}>
              Race
            </th>
            <th scope="colgroup" colSpan={2}>
              To the fastest
            </th>
            {pair && (
              <th scope="colgroup" colSpan={2}>
                {name(pair.first)} to {name(pair.second)}
              </th>
            )}
            <th scope="col" rowSpan={2}>
              Top speed
            </th>
          </tr>
          <tr>
            {(pair ? [0, 1] : [0]).flatMap((group) => [
              <th key={`q${group}`} scope="col">
                <abbr title="Qualifying">Quali</abbr>
              </th>,
              <th key={`r${group}`} scope="col">
                Race
              </th>,
            ])}
          </tr>
        </thead>
        <tbody>
          {season.races
            .filter((race) => race.winner !== null)
            .map((race) => (
              <tr key={race.slug}>
                <th scope="row">{race.place}</th>
                {cell(team.qualifying, race.round, (value) => value.toFixed(2))}
                {cell(team.by_round, race.round, (value) => value.toFixed(2))}
                {pair && cell(pair.qualifying, race.round, signedPace)}
                {pair && cell(pair.race, race.round, signedPace)}
                {cell(team.top_speed, race.round, signed)}
              </tr>
            ))}
        </tbody>
      </table>
      <p className="note">
        Seconds, for the race seconds a lap. {pair && `Minus: ${name(pair.first)} was faster. `}Top speed in km/h
        against the middle car. A dash means there was nothing fair to compare.
      </p>
    </>
  );
}

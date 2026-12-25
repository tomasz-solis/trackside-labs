import { percent, ticks } from "../lib/chart.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { teamOrder } from "../lib/teams.ts";
import styles from "./Rows.module.css";

/** One dot per race. The season median and its range appear once enough races are in. */
export function TeamPace({ season }: { season: SeasonPage }) {
  const last = season.races.findLast((race) => season.team_pace.some((team) => String(race.round) in team.by_round));
  const settled = season.team_pace.some((team) => team.median !== null);
  const value = (team: SeasonPage["team_pace"][number]) =>
    settled ? team.median : (team.by_round[String(last?.round)] ?? null);
  const teams = teamOrder(season);
  const scale = { low: 0, high: Math.max(...teams.flatMap((team) => Object.values(team.by_round))) + 0.2 };

  return (
    <>
      <div className={styles.rows}>
        <div className={styles.axis} aria-hidden="true">
          <span />
          <span className={styles.track}>
            {ticks(scale).map((gap) => (
              <span key={gap} style={{ left: percent(gap, scale) }}>
                {gap} s
              </span>
            ))}
          </span>
          <span />
        </div>
        <ol>
          {teams.map((team) => (
            <li key={team.team}>
              <span>{team.team}</span>
              <span className={styles.track} aria-hidden="true">
                {team.low !== null && team.high !== null && (
                  <i
                    className={styles.range}
                    style={{ left: percent(team.low, scale), right: `calc(100% - ${percent(team.high, scale)})` }}
                  />
                )}
                {Object.entries(team.by_round).map(([round, gap]) => (
                  <i key={round} className={styles.dot} style={{ left: percent(gap, scale) }} />
                ))}
                {team.median !== null && <b style={{ left: percent(team.median, scale) }} />}
              </span>
              <span className={styles.number}>{value(team)?.toFixed(2) ?? "–"}</span>
            </li>
          ))}
        </ol>
      </div>
      <p className="note">
        Seconds a lap slower than the fastest team, on laps without a stop or safety car. Further left is faster. One
        dot per race.{" "}
        {settled
          ? "White mark and number: the middle one of its races. White line: where that middle most likely sits."
          : `The number is ${last?.place} only. One race is not a season order: that starts at race ${season.season_order_from_race}.`}
      </p>
    </>
  );
}

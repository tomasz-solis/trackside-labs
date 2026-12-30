import { accuracyOf, missing, sessionFinding, versions, type Scored } from "../lib/accuracy.ts";
import { percent, ticks } from "../lib/chart.ts";
import type { SeasonPage, SeasonRace } from "../lib/schema.ts";
import styles from "./Off.module.css";
import { RaceName } from "./RaceName.tsx";
import rows from "./Rows.module.css";

type Props = { season: SeasonPage; session: Scored; races: readonly SeasonRace[]; /** The end of the scale, the same for every chart the reader can pick. */ high: number };

/** One bar per race, in the order they were run: how many places the average driver finished from the prediction. */
export function Off({ season, session, races, high }: Props) {
  const { ours } = accuracyOf(season, session);
  const { title, text } = sessionFinding(season, session);
  const scale = { low: 0, high };
  const values = Object.values(ours);
  const average = values.length < 6 ? null : values.reduce((sum, value) => sum + value, 0) / values.length;
  const from = new Map(versions(season, session).flatMap(({ version, round }) => (round ? [[round, version] as const] : [])));
  return (
    <div className={styles.session}>
      <h2>{title}</h2>
      <p className="finding">{text}</p>
      <div className={`${rows.rows} ${styles.off}`}>
        <div className={rows.axis} aria-hidden="true">
          <span />
          <span className={rows.track}>
            {ticks(scale).map((tick) => (
              <span key={tick} style={{ left: percent(tick, scale) }}>
                {tick}
              </span>
            ))}
          </span>
          <span />
        </div>
        <ol>
          {races.map((race) => {
            const round = String(race.round);
            const value = ours[round];
            const version = from.get(round);
            return (
              <li key={race.slug} className={version && styles.changed}>
                <RaceName race={race} />
                <span className={rows.track} aria-hidden="true">
                  {value === undefined ? <span className={styles.none}>No prediction</span> : <i className={styles.bar} style={{ width: percent(value, scale) }} />}
                  {average !== null && value !== undefined && <i className={styles.average} style={{ left: percent(average, scale) }} />}
                  {version && (
                    <span className={`${styles.version} ${value! > high * 0.6 ? styles.inside : ""}`}>
                      <span>Model </span>
                      {version}
                    </span>
                  )}
                </span>
                <span className={rows.number}>
                  {value === undefined ? <span className="sr">no prediction</span> : value.toFixed(1)}
                  {value !== undefined && <span className="sr"> places off</span>}
                </span>
              </li>
            );
          })}
        </ol>
      </div>
      <p className="note">
        Bar: how many places the average driver finished from the prediction, so shorter is better.
        {average !== null && " White line: the average."} {missing(season, session)}
      </p>
    </div>
  );
}

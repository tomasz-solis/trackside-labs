import { percent, ticks, type Bounds } from "../lib/chart.ts";
import { slugOf } from "../lib/teams.ts";
import styles from "./Rows.module.css";

export type TeamRow = {
  team: string;
  /** One value per race. */
  values: readonly number[];
  middle: { median: number; low: number; high: number } | null;
  number: string;
};

type Props = { rows: readonly TeamRow[]; scale: Bounds; unit: (tick: number) => string; about?: string };

/** One row per team, one dot per race. The season median and its range appear once enough races are in. */
export function TeamRows({ rows, scale, unit, about }: Props) {
  return (
    <div className={styles.rows}>
      <div className={styles.axis} aria-hidden="true">
        <span />
        <span className={styles.track}>
          {ticks(scale).map((tick) => (
            <span key={tick} style={{ left: percent(tick, scale) }}>
              {unit(tick)}
            </span>
          ))}
        </span>
        <span />
      </div>
      <ol>
        {rows.map(({ team, values, middle, number }) => (
          <li key={team} className={team === about ? styles.about : undefined}>
            <a href={`/teams/${slugOf(team)}`} aria-current={team === about ? "page" : undefined}>
              {team}
            </a>
            <span className={styles.track} aria-hidden="true">
              {scale.low < 0 && <i className={styles.zero} style={{ left: percent(0, scale) }} />}
              {middle && (
                <i
                  className={styles.range}
                  style={{ left: percent(middle.low, scale), right: `calc(100% - ${percent(middle.high, scale)})` }}
                />
              )}
              {values.map((value, index) => (
                <i key={index} className={styles.dot} style={{ left: percent(value, scale) }} />
              ))}
              {middle && <b style={{ left: percent(middle.median, scale) }} />}
            </span>
            <span className={styles.number}>{number}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}

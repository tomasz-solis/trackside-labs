import { percent, ticks, type Bounds } from "../lib/chart.ts";
import styles from "./Rows.module.css";

export type Row = {
  name: string;
  href?: string;
  /** One value per race, by round. */
  by_round: Readonly<Record<string, number>>;
  /** The middle or average of its races and the range around it. */
  typical: { at: number; low: number; high: number } | null;
  number: string;
  /** The colour of a row the reader picked. */
  slot?: "first" | "second";
};

type Props = {
  rows: readonly Row[];
  scale: Bounds;
  steps?: number;
  unit: (tick: number) => string;
  about?: string;
  /** Two drivers around zero: minus belongs to the left one, plus to the right one, each in their colour. */
  sides?: readonly [left: string, right: string];
  /** What a driver is on their own side of zero. */
  what?: string;
  /** What a dot says when the reader points at it. */
  tell?: (round: string, value: number) => string;
  /** The race the reader picked. Only its dots are drawn, each beside a thin line for the usual race. */
  race?: string;
  /** Picks the race of a dot, or all races again. The dropdown does the same by keyboard. */
  onRace?: (round: string) => void;
};

/** One row per team or part of a lap, one dot per race or only the picked one. The typical race and its range appear once enough races are in. */
export function RaceRows({ rows, scale, steps, unit, about, sides, what = "faster", tell, race, onRace }: Props) {
  const at = (value: number) => percent(Math.max(scale.low, Math.min(scale.high, value)), scale);
  const dot = ([round, value]: readonly [string, number]) => (
    <i
      key={round}
      className={[
        styles.dot,
        sides && value && (value < 0 ? styles.first : styles.second),
        (value < scale.low || value > scale.high) && styles.beyond,
        round === race && styles.now,
      ]
        .filter(Boolean)
        .join(" ")}
      style={{ left: at(value) }}
      title={tell?.(round, value)}
      onClick={onRace && (() => onRace(round === race ? "" : round))}
    />
  );
  return (
    <div className={[styles.rows, race && styles.one, onRace && styles.pick].filter(Boolean).join(" ")}>
      {sides && (
        <p className={styles.sides} aria-hidden="true">
          <span className={styles.first}>{sides[0]} {what}</span>
          <span className={styles.second}>{sides[1]} {what}</span>
        </p>
      )}
      <div className={styles.axis} aria-hidden="true">
        <span />
        <span className={styles.track}>
          {ticks(scale, steps).map((tick) => (
            <span key={tick} style={{ left: percent(tick, scale) }}>
              {unit(tick)}
            </span>
          ))}
        </span>
        <span />
      </div>
      <ol>
        {rows.map(({ name, href, by_round, typical, number, slot }) => (
          <li key={name} className={name === about ? styles.about : sides ? undefined : slot && styles[slot]}>
            {href ? (
              <a href={href} aria-current={name === about ? "page" : undefined}>
                {name}
              </a>
            ) : (
              <span>{name}</span>
            )}
            <span className={styles.track} aria-hidden="true">
              {scale.low < 0 && <i className={styles.zero} style={{ left: percent(0, scale) }} />}
              {typical && !race && (
                <i
                  className={styles.range}
                  style={{ left: at(typical.low), right: `calc(100% - ${at(typical.high)})` }}
                />
              )}
              {Object.entries(by_round)
                .filter(([round]) => !race || round === race)
                .map(dot)}
              {typical && <b style={{ left: at(typical.at) }} />}
            </span>
            <span className={[styles.number, sides && slot && styles[slot]].filter(Boolean).join(" ")}>
              {number}
              {sides && slot && <span className="sr"> {what}: {sides[slot === "first" ? 0 : 1]}</span>}
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}

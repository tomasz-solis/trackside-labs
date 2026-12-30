import type { Called } from "../lib/accuracy.ts";
import { percent } from "../lib/chart.ts";
import styles from "./Predicted.module.css";

type Props = { rows: readonly Called[]; names: Record<string, string>; /** The colour of a driver the reader picked. */ slot?: (driver: string) => "first" | "second" | undefined };

/** One row per driver: an empty circle at the predicted place, a filled one where they finished. */
export function Landed({ rows, names, slot }: Props) {
  const scale = { low: 1, high: Math.max(rows.length, ...rows.map(([, , position]) => position ?? 0)) };
  return (
    <>
      <div className={styles.axis} aria-hidden="true">
        <span />
        <span className={styles.track}>
          {[1, 5, 10, 15, 20].map((position) => (
            <span key={position} style={{ left: percent(position, scale) }}>
              {position}
            </span>
          ))}
        </span>
      </div>
      <ol className={styles.rows}>
        {rows.map(([driver, predicted, position, stopped]) => {
          // A car that stopped says nothing about the prediction, so it stays grey.
          const moved = position === null || stopped ? 0 : predicted - position;
          const at = (place: number) => ({ left: percent(place, scale) });
          return (
            <li key={driver}>
              <span className={slot?.(driver) && styles[slot(driver)!]}>{names[driver] ?? driver}</span>
              <span
                className={`${styles.track} ${moved > 0 ? styles.better : moved < 0 ? styles.worse : ""}`}
                aria-hidden="true"
              >
                {position !== null && (
                  <i
                    className={styles.join}
                    style={{
                      left: percent(Math.min(predicted, position), scale),
                      right: `calc(100% - ${percent(Math.max(predicted, position), scale)})`,
                    }}
                  />
                )}
                <i className={styles.predicted} style={at(predicted)} />
                {position !== null && <i className={styles.finished} style={at(position)} />}
              </span>
              <span className={styles.number}>
                <span className="sr">
                  predicted {predicted}
                  {position !== null && `, ${stopped ? "out of the race, listed" : "finished"} ${position}`}
                </span>
                <span aria-hidden="true">
                  {stopped ? (
                    "Out"
                  ) : moved ? (
                    <>
                      <svg viewBox="0 0 10 8" className={moved > 0 ? undefined : styles.down}>
                        <path d="M5 0l5 8H0z" />
                      </svg>
                      {Math.abs(moved)}
                    </>
                  ) : (
                    "="
                  )}
                </span>
              </span>
            </li>
          );
        })}
      </ol>
      <p className={styles.key}>
        <span>
          <i className={styles.predicted} /> Predicted
        </span>
        <span>
          <i className={styles.finished} /> Finished
        </span>
        <span className={styles.better}>
          <i className={styles.finished} /> Higher than predicted
        </span>
        <span className={styles.worse}>
          <i className={styles.finished} /> Lower than predicted
        </span>
      </p>
    </>
  );
}

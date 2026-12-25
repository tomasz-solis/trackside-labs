"use client";

import { percent } from "../lib/chart.ts";
import { classified } from "../lib/compare.ts";
import type { Forecast, ResultRow } from "../lib/schema.ts";
import { useCompare } from "./Compare.tsx";
import styles from "./Predicted.module.css";

type Props = { forecast: Forecast; result: ResultRow[]; names: Record<string, string> };

/** One row per driver: an empty circle where we predicted them, a filled one where they finished. */
export function Predicted({ forecast, result, names }: Props) {
  const { race, picks } = useCompare();
  const scale = { low: 1, high: Math.max(forecast.rows.length, result.length) };
  const finished = new Map(result.map((row) => [row.driver, row.position]));
  const out = new Set(race.cars.filter((car) => !classified(car)).map((car) => car.driver));
  const named = (driver: string) =>
    driver === picks?.first ? styles.first : driver === picks?.second ? styles.second : undefined;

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
        {forecast.rows.map(({ driver, position: predicted }) => {
          const position = finished.get(driver);
          // A car that stopped says nothing about the prediction, so it stays grey.
          const moved = position === undefined || out.has(driver) ? 0 : predicted - position;
          const at = (place: number) => ({ left: percent(place, scale) });
          return (
            <li key={driver}>
              <span className={named(driver)}>{names[driver] ?? driver}</span>
              <span
                className={`${styles.track} ${moved > 0 ? styles.better : moved < 0 ? styles.worse : ""}`}
                aria-hidden="true"
              >
                {position !== undefined && (
                  <i
                    className={styles.join}
                    style={{
                      left: percent(Math.min(predicted, position), scale),
                      right: `calc(100% - ${percent(Math.max(predicted, position), scale)})`,
                    }}
                  />
                )}
                <i className={styles.predicted} style={at(predicted)} />
                {position !== undefined && <i className={styles.finished} style={at(position)} />}
              </span>
              <span className={styles.number}>
                <span className="sr">
                  predicted {predicted}
                  {position !== undefined && `, ${out.has(driver) ? "out of the race, listed" : "finished"} ${position}`}
                </span>
                <span aria-hidden="true">
                  {out.has(driver) ? (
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

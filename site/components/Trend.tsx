"use client";

import type { TrendData } from "../lib/accuracy.ts";
import { SeasonLines } from "./SeasonLines.tsx";
import styles from "./Trend.module.css";

const off = (value: number) => `${Math.abs(value).toFixed(1)} places off`;

/** How far off the predictions were, race after race. Zero is at the bottom, so a falling line means closer. */
export function Trend({ trend, high, title }: { trend: TrendData; /** The end of the scale, the same for every chart the reader can pick. */ high: number; title: string }) {
  const { races, values, line, notes, marks } = trend;
  // The chart puts its smallest value on top, and here that is the largest miss.
  const down = (all: readonly (number | null)[]) => all.map((value) => (value === null ? null : -value));
  return (
    <div className={styles.trend}>
      <SeasonLines
        races={races}
        lines={[{ slot: "first", name: "Prediction", values: down(values), line: down(line), joined: true, end: line.at(-1)?.toFixed(1) ?? "" }]}
        scale={{ low: -high, high: 0 }}
        marks={marks}
        up="Places off"
        down="0: exactly right"
        label={`${title}. How many places off the predictions were in each race.`}
        read={(value) => (value === null ? "none" : off(value))}
        dot={off}
        notes={(index) => notes[index] ?? []}
      >
        <span>
          <i className={styles.race} /> Each race
        </span>
        {line.at(-1) != null && (
          <span>
            <i className={styles.average} /> Average of the last five
          </span>
        )}
        <span>Point at a race for what happened.</span>
      </SeasonLines>
    </div>
  );
}

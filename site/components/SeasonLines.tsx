"use client";

import type { ReactNode } from "react";
import { percent, segments, spread, ticks, type Bounds } from "../lib/chart.ts";
import type { SeasonRace } from "../lib/schema.ts";
import styles from "./GapChart.module.css";
import { Below, Cursor, Slider, useScrub, type Reading } from "./Scrub.tsx";

const NAME = 4.6;

export type Line = {
  slot: "first" | "second";
  name: string;
  /** One dot per race. Null where there is nothing to show. */
  values: readonly (number | null)[];
  line: readonly (number | null)[];
  /** The general direction, drawn bold over a thin line and faint dots. */
  trend?: readonly (number | null)[];
  /** False where dots would only add noise. */
  dots?: boolean;
  /** Races whose dot is drawn open. */
  open?: readonly boolean[];
};

type Props = {
  races: readonly SeasonRace[];
  lines: readonly Line[];
  scale: Bounds;
  unit?: string;
  /** Who sits on zero, when somebody does. */
  benchmark?: string;
  /** What higher and lower in the chart mean. */
  up: string;
  down: string;
  label: string;
  /** A race in words, for the reading and for a dot's own label. */
  read: (value: number | null) => string;
  dot: (value: number) => string;
  /** Races from which something changed. */
  marks?: readonly { index: number; label: string }[];
  /** Races with nothing to show, marked at the bottom so that a gap is never silent. */
  gaps?: readonly number[];
  /** More about the race the reader points at. */
  notes?: (index: number) => string[];
  /** The race that is read out while the reader points at none, from 1. */
  race?: number;
  children: ReactNode;
};

/** Two lines over a season, race by race. The smallest value is on top. */
export function SeasonLines({ races, lines, scale, unit = "", benchmark, up, down, label, read, dot, marks = [], gaps = [], notes, race, children }: Props) {
  const last = Math.max(races.length, 2);
  const { at: pointed, setAt, pointer } = useScrub(races.length);
  const at = pointed ?? race ?? null;
  const across = { low: 1, high: last };
  const ends = [
    ...(benchmark ? [{ slot: "benchmark" as const, name: benchmark, end: 0 }] : []),
    ...lines.map(({ slot, name, values, line, trend }) => ({
      slot,
      name,
      end: trend?.at(-1) ?? line.at(-1) ?? values.findLast((value) => value !== null) ?? 0,
    })),
  ].sort((a, b) => a.end - b.end);
  const labels = spread(ends.map(({ end }) => parseFloat(percent(end, scale))), NAME, 98);

  const index = (at ?? races.length) - 1;
  const reading: Reading = {
    notes: notes?.(index),
    title: races[index]?.place ?? "",
    rows: [...lines].reverse().map(({ slot, name, values }) => {
      const value = values[index] ?? null;
      return { slot, name, text: read(value), top: value === null ? undefined : percent(value, scale) };
    }),
  };
  const tops = reading.rows.flatMap((row) => (row.top ? [parseFloat(row.top)] : []));
  const low = tops.length > 0 && tops.reduce((sum, top) => sum + top, 0) / tops.length < 50;

  return (
    <figure className={styles.figure}>
      <div className={`${styles.plot} ${styles.season}`} {...pointer}>
        <svg
          viewBox={`1 ${scale.low} ${last - 1} ${scale.high - scale.low}`}
          preserveAspectRatio="none"
          role="img"
          aria-label={label}
        >
          {benchmark && (
            <g>
              <polyline points={`1,0 ${last},0`} />
            </g>
          )}
          {lines.map(({ slot, line, trend }) => (
            <g key={slot} className={styles[slot]}>
              {[line, ...(trend ? [trend] : [])].map((one, index) =>
                segments(one).map((part) => (
                  <polyline
                    key={`${index}-${part[0]![0]}`}
                    className={trend && index === 0 ? styles.thin : undefined}
                    points={part.map((point) => point.join(",")).join(" ")}
                  />
                )),
              )}
            </g>
          ))}
        </svg>
        {ticks(scale).map((tick) => (
          <span
            key={tick}
            className={tick === 0 && benchmark ? `${styles.gap} ${styles.zero}` : styles.gap}
            style={{ top: percent(tick, scale) }}
          >
            <b>
              {Math.abs(tick)}
              {unit}
            </b>
          </span>
        ))}
        {races.map((race, index) => (
          <span
            key={race.slug}
            className={index % 4 ? `${styles.race} ${styles.between}` : styles.race}
            style={{ left: percent(index + 1, across) }}
          >
            {race.place}
          </span>
        ))}
        {marks.map(({ index, label }, order) => (
          <span key={label} className={`${styles.mark} ${styles[`step${order % 3}`]}`} style={{ left: percent(index + 1, across) }}>
            <b>{label}</b>
          </span>
        ))}
        {gaps.map((index) => (
          <span key={index} className={styles.hole} style={{ left: percent(index + 1, across) }} aria-hidden="true">
            ×
          </span>
        ))}
        {lines.flatMap(({ slot, name, values, open, trend, dots = true }) =>
          values.map((value, index) =>
            value === null || !dots ? null : (
              <span
                key={`${slot}${index}`}
                className={`${styles.dot} ${styles[slot]} ${open?.[index] ? styles.open : ""} ${trend ? styles.faint : ""}`}
                style={{ left: percent(index + 1, across), top: percent(value, scale) }}
                title={`${races[index]!.place}: ${name} ${dot(value)}`}
              />
            ),
          ),
        )}
        {ends.map(({ slot, name }, index) => (
          <span key={slot} className={`${styles.end} ${styles[slot]}`} style={{ top: `${labels[index]}%` }}>
            <b>{name}</b>
          </span>
        ))}
        <span className={styles.ahead}>{up}</span>
        <span className={styles.behind}>{down}</span>
        {at !== null && <Cursor left={percent(at, across)} low={low} reading={reading} wide />}
      </div>
      <div className={styles.slide}>
        <Slider label="Race" count={races.length} at={at} reading={reading} onPick={setAt} />
      </div>
      {at !== null && <Below reading={reading} />}
      <figcaption className={styles.key}>{children}</figcaption>
    </figure>
  );
}

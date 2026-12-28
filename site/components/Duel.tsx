"use client";

import type { ReactNode } from "react";
import { percent, ticks } from "../lib/chart.ts";
import { score } from "../lib/team.ts";
import type { Range } from "../lib/teams.ts";
import styles from "./Duel.module.css";
import { Cursor, Slider, useScrub, type Reading } from "./Scrub.tsx";

type Props = {
  title: string;
  unit: string;
  places: readonly string[];
  /** First minus second, in seconds: minus means the first was faster. */
  gaps: readonly (number | null)[];
  names: readonly [first: string, second: string];
  /** How far the scale reaches. Larger gaps sit on the edge with their value. */
  limit: number;
  middle: Range | null;
  missing: string;
  /** The race that is read out while the reader points at none, from 1. */
  race?: number;
};

const Label = ({ line, children }: { line: number; children: ReactNode }) => (
  <b className={line ? styles.inside : undefined} style={line > 1 ? { marginBlock: (line - 1) * 18 } : undefined}>
    {children}
  </b>
);

/** Two drivers, one dot per weekend in the colour of the faster one. */
export function Duel({ title, unit, places, gaps, names, limit, middle, missing, race }: Props) {
  // The strip beyond the limit holds the two "faster" labels, clear of every dot.
  const scale = { low: -limit * 1.27, high: limit * 1.27 };
  const top = (gap: number) => percent(Math.max(-limit, Math.min(limit, gap)), scale);
  const { at: pointed, setAt, pointer } = useScrub(places.length);
  const at = pointed ?? race ?? null;
  const across = { low: 1, high: Math.max(places.length, 2) };
  const [first, second] = score(Object.fromEntries(gaps.flatMap((gap, index) => (gap === null ? [] : [[index, gap]]))));
  const level = gaps.filter((gap) => gap === 0).length;
  const index = (at ?? places.length) - 1;
  const gap = gaps[index] ?? null;
  const slot = gap !== null && gap < 0 ? "first" : "second";
  // Values on the same edge within two races would overlap, so each later one moves a line further towards the middle.
  const lineOf = (value: number, index: number): number => {
    const back = [1, 2].find((step) => Math.abs(gaps[index - step] ?? 0) > limit && gaps[index - step]! * value > 0);
    return back ? 1 + lineOf(value, index - back) : 0;
  };
  const reading: Reading = {
    title: places[index] ?? "",
    rows:
      gap === null || gap === 0
        ? []
        : [
            {
              slot,
              name: names[slot === "first" ? 0 : 1],
              text: `${Math.abs(gap).toFixed(2)} s${unit} faster`,
              top: top(gap),
            },
          ],
    notes: gap === null ? [missing] : gap === 0 ? ["Level"] : [],
  };

  return (
    <figure className={styles.duel}>
      <h3>
        {title}: <span className={styles.first}>{names[0]} {first}</span>,{" "}
        <span className={styles.second}>{names[1]} {second}</span>
        {level > 0 && `, level ${level}`}
      </h3>
      <div className={styles.plot} {...pointer}>
        {middle && (
          <>
            <i className={styles.range} style={{ top: top(middle.low), bottom: `calc(100% - ${top(middle.high)})` }} />
            <i className={styles.middle} style={{ top: top(middle.median) }} />
          </>
        )}
        {ticks({ low: -limit, high: limit }, 5).map((tick) => (
          <span key={tick} className={tick ? styles.tick : styles.level} style={{ top: top(tick) }}>
            <b>{Math.abs(tick)} s</b>
          </span>
        ))}
        <span className={`${styles.side} ${styles.first}`}>{names[0]} faster</span>
        <span className={`${styles.side} ${styles.second} ${styles.under}`}>{names[1]} faster</span>
        {gaps.map((value, index) =>
          value === null ? null : (
            <i
              key={index}
              className={[styles.dot, value < 0 ? styles.first : styles.second, race && race !== index + 1 && styles.back].filter(Boolean).join(" ")}
              style={{ left: percent(index + 1, across), top: top(value) }}
            >
              {Math.abs(value) > limit && <Label line={lineOf(value, index)}>{Math.abs(value).toFixed(1)} s</Label>}
            </i>
          ),
        )}
        {at !== null && <Cursor left={percent(at, across)} low={gap !== null && gap < 0} reading={reading} />}
      </div>
      <div className={styles.slide}>
        <Slider label={`${title}, race by race`} count={places.length} at={at} reading={reading} onPick={setAt} />
        <p aria-hidden="true">
          <span>{places[0]}</span>
          <span>{places.at(-1)}</span>
        </p>
      </div>
    </figure>
  );
}

"use client";

import { percent } from "../lib/chart.ts";
import type { Middle } from "../lib/schema.ts";
import { score } from "../lib/team.ts";
import styles from "./Duel.module.css";
import { Cursor, Slider, useScrub, type Reading } from "./Scrub.tsx";

// The same for every team, so two pages can be compared. Larger gaps sit on the edge with their value.
const LIMIT = 1.5;
// The strip beyond the limit holds the two "faster" labels, clear of every dot.
const scale = { low: -LIMIT - 0.4, high: LIMIT + 0.4 };
const top = (gap: number) => percent(Math.max(-LIMIT, Math.min(LIMIT, gap)), scale);

type Props = {
  title: string;
  unit: string;
  places: readonly string[];
  /** First minus second, in seconds: minus means the first was faster. */
  gaps: readonly (number | null)[];
  names: readonly [first: string, second: string];
  middle: Middle | null;
  missing: string;
};

/** Two teammates, one dot per weekend in the colour of the faster one. */
export function Duel({ title, unit, places, gaps, names, middle, missing }: Props) {
  const { at, setAt, pointer } = useScrub(places.length);
  const across = { low: 1, high: Math.max(places.length, 2) };
  const [first, second] = score(Object.fromEntries(gaps.flatMap((gap, index) => (gap === null ? [] : [[index, gap]]))));
  const level = gaps.filter((gap) => gap === 0).length;
  const index = (at ?? places.length) - 1;
  const gap = gaps[index] ?? null;
  const slot = gap !== null && gap < 0 ? "first" : "second";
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
        {[-1, 0, 1].map((tick) => (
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
              className={`${styles.dot} ${value < 0 ? styles.first : styles.second}`}
              style={{ left: percent(index + 1, across), top: top(value) }}
            >
              {Math.abs(value) > LIMIT && <b>{Math.abs(value).toFixed(1)} s</b>}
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

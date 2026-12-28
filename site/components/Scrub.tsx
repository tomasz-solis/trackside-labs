"use client";

import { useState, type PointerEvent } from "react";
import styles from "./Scrub.module.css";

/** Which lap or race the reader points at, from 1 to `count`. Null until they do. */
export function useScrub(count: number) {
  const [at, setAt] = useState<number | null>(null);
  const follow = (event: PointerEvent<HTMLElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const step = Math.round(((event.clientX - box.left) / box.width) * (count - 1)) + 1;
    setAt(Math.min(count, Math.max(1, step)));
  };
  // A finger leaves the reading in place, a mouse takes it away.
  const leave = (event: PointerEvent<HTMLElement>) => event.pointerType === "mouse" && setAt(null);
  return { at, setAt, pointer: { onPointerMove: follow, onPointerDown: follow, onPointerLeave: leave } };
}

export type Reading = {
  title: string;
  notes?: string[];
  rows: { slot: "first" | "second"; name: string; text: string; top?: string }[];
};

function Words({ title, rows, notes }: Reading) {
  return (
    <>
      <b>{title}</b>
      {rows.map(({ slot, name, text }) => (
        <span key={slot} className={styles[slot]}>
          {name} <em>{text}</em>
        </span>
      ))}
      {notes?.map((note) => (
        <small key={note}>{note}</small>
      ))}
    </>
  );
}

/** The reading under the chart, on phones only, for a chart whose box would leave the screen. */
export function Below({ reading }: { reading: Reading }) {
  return (
    <div className={styles.below} aria-hidden="true">
      <Words {...reading} />
    </div>
  );
}

type CursorProps = { left: string; low: boolean; reading: Reading; /** Phones show `Below` instead of the box. */ wide?: boolean };

/** A line through the chart, a mark on each car's line and a box that says what they are. */
export function Cursor({ left, low, reading, wide }: CursorProps) {
  return (
    <div className={styles.cursor} style={{ left }} aria-hidden="true">
      {reading.rows.map(({ slot, top }) => top && <i key={slot} className={styles[slot]} style={{ top }} />)}
      <div className={`${styles.box} ${parseFloat(left) > 50 ? styles.before : ""} ${low ? styles.low : ""} ${wide ? styles.wide : ""}`}>
        <Words {...reading} />
      </div>
    </div>
  );
}

type SliderProps = { label: string; count: number; at: number | null; reading: Reading; onPick: (at: number) => void };

/** The same choice by finger or keyboard, read out loud by a screen reader. */
export function Slider({ label, count, at, reading, onPick }: SliderProps) {
  return (
    <input
      className={styles.slider}
      type="range"
      min={1}
      max={count}
      value={at ?? count}
      aria-label={label}
      aria-valuetext={[reading.title, ...reading.rows.map((row) => `${row.name} ${row.text}`), ...(reading.notes ?? [])].join(", ")}
      onChange={(event) => onPick(Number(event.target.value))}
    />
  );
}

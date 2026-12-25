"use client";

import { useCompare } from "./Compare.tsx";
import styles from "./Places.module.css";

const ROW = 25;

type Order = { title: string; rows: { driver: string; position: number }[] };
type Props = { from: Order; to: Order; names: Record<string, string> };

/** Two orders side by side, joined by a line per driver. A steep line is a big move. */
export function Places({ from, to, names }: Props) {
  const { picks } = useCompare();
  const layers = [undefined, picks?.benchmark, picks?.second, picks?.first];
  const style = (driver: string) =>
    driver === picks?.first
      ? styles.first
      : driver === picks?.second
        ? styles.second
        : driver === picks?.benchmark
          ? styles.benchmark
          : undefined;
  const place = new Map(to.rows.map((row, index) => [row.driver, index]));
  const centre = (index: number) => (index + 0.5) * ROW;
  const height = Math.max(from.rows.length, to.rows.length) * ROW;
  const lines = from.rows
    .map((row, index) => ({ driver: row.driver, start: index, end: place.get(row.driver) }))
    .filter((line) => line.end !== undefined)
    // The last line drawn lies on top: the picked drivers.
    .sort((a, b) => layers.indexOf(a.driver) - layers.indexOf(b.driver));
  const item = (row: { driver: string; position: number }) => (
    <li key={row.driver} className={style(row.driver)}>
      <span>{names[row.driver] ?? row.driver}</span>
      <span className={styles.position}>{row.position}</span>
    </li>
  );

  return (
    <div className={styles.chart}>
      <h3 className={styles.left}>{from.title}</h3>
      <h3 className={styles.right}>{to.title}</h3>
      <ol className={styles.left}>{from.rows.map(item)}</ol>
      <svg viewBox={`0 0 100 ${height}`} preserveAspectRatio="none" style={{ height }} aria-hidden="true">
        {lines.map((line) => (
          <line
            key={line.driver}
            className={style(line.driver)}
            x1={0}
            x2={100}
            y1={centre(line.start)}
            y2={centre(line.end!)}
          />
        ))}
      </svg>
      <ol className={styles.right}>{to.rows.map(item)}</ol>
    </div>
  );
}

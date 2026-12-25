"use client";

import { around, percent, running, signed } from "../lib/chart.ts";
import { finalGap, splitTo } from "../lib/compare.ts";
import { useCompare } from "./Compare.tsx";
import styles from "./GapSum.module.css";

/** How driver 1's gap adds up: each bar starts where the last one ended. */
export function GapSum() {
  const { race, first, benchmark } = useCompare();
  if (!first || !benchmark) return null;
  const heading = `How ${first.name}’s gap to ${benchmark.name} adds up`;
  const split = splitTo(first, benchmark, race.laps ?? 0);
  const gap = finalGap(first, benchmark, race.laps ?? 0);
  if (!split || gap === undefined) {
    return (
      <>
        <h2>{heading}</h2>
        <p className="note">No sum for this pair: both cars must finish on the lead lap with reliable lap times.</p>
      </>
    );
  }
  const { opening, stops, racing, added } = split;
  const parts = [
    { name: "Opening lap", value: opening },
    { name: "Stops and safety cars", value: stops },
    { name: "Racing laps", value: racing },
    ...(added === 0 ? [] : [{ name: "Added by the stewards", value: added }]),
  ];
  const steps = running(parts.map((part) => part.value));
  const scale = around([gap, ...steps.flat()], 0);
  const bar = (from: number, to: number) => ({
    left: percent(Math.min(from, to), scale),
    right: `calc(100% - ${percent(Math.max(from, to), scale)})`,
  });

  return (
    <>
      <h2>{heading}</h2>
      <dl className={styles.sum}>
        {parts.map((part, index) => (
          <div key={part.name}>
            <dt>{part.name}</dt>
            <dd className={styles.track} aria-hidden="true">
              <i style={bar(...steps[index]!)} />
            </dd>
            <dd className={styles.number}>{signed(part.value)}</dd>
          </div>
        ))}
        <div className={styles.total}>
          <dt>At the flag</dt>
          <dd className={styles.track} aria-hidden="true">
            <i style={bar(0, gap)} />
          </dd>
          <dd className={styles.number}>{signed(gap)}</dd>
        </div>
      </dl>
      <p className="note">Seconds to {benchmark.name}. Plus is time lost, minus is time gained. Each bar starts where the last one ended.</p>
    </>
  );
}

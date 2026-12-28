"use client";

import { useState } from "react";
import { around, percent, signed, type Bounds } from "../lib/chart.ts";
import { resultTo, splitTo } from "../lib/compare.ts";
import type { Car, Split } from "../lib/schema.ts";
import { useCompare } from "./Compare.tsx";
import styles from "./GapTable.module.css";
import { TyreStrip } from "./Tyres.tsx";

const FIRST = 8;

/** Where every second went: all cars against the benchmark, each gap split in three, and the tyres. */
export function GapTable() {
  const [all, setAll] = useState(false);
  const { race, picks, first, second, ...chosen } = useCompare();
  const benchmark = chosen.benchmark ?? race.cars[0]!;
  const laps = race.laps ?? 0;
  const rows = race.cars.map((car, index) => ({
    car,
    split: splitTo(car, benchmark, laps),
    shown: all || index < FIRST || (picks !== undefined && [benchmark, first, second].includes(car)),
  }));
  // Bars share the scale of the rows on screen, so a slow car nobody sees does not shrink them.
  const scale = around(rows.flatMap(({ split, shown }) => (split && shown ? [split.opening, split.stops, split.racing] : [])), 1);
  const value = Math.max(scale.high, -scale.low) < 100 ? "52px" : "62px";
  const parts = race.cars.some((car) => car.split);
  const added = race.cars.filter((car) => car.split && car.split.added !== 0);
  const withheld = race.cars.filter((car) => car.finish === "finished" && !car.split && car.position !== 1);
  const reasons = new Set(withheld.map((car) => car.why_not));
  const style = (car: Car) => {
    if (!picks) return undefined;
    if (car === benchmark) return `${styles.chosen} ${styles.benchmark}`;
    if (car === first) return `${styles.chosen} ${styles.first}`;
    return car === second ? `${styles.chosen} ${styles.second}` : undefined;
  };

  return (
    <>
      <table className={styles.table} style={{ "--zero": percent(0, scale), "--value": value } as React.CSSProperties}>
        <caption className="sr">{parts ? `Seconds each car lost to ${benchmark.name}, by part of the race` : "Start, first lap and tyres of each car"}</caption>
        <thead>
          <tr>
            <th scope="col" className={styles.position}>Pos</th>
            <th scope="col">Driver</th>
            <th scope="col" className={styles.place}>Start</th>
            <th scope="col" className={styles.place}>Lap 1</th>
            {parts && (
              <>
                <th scope="col" className={styles.part}>Opening lap, s</th>
                <th scope="col" className={styles.part}>Stops and safety cars, s</th>
                <th scope="col" className={styles.part}>Racing laps, s</th>
              </>
            )}
            <th scope="col" className={styles.gap}>Gap, s</th>
            <th scope="col" className={styles.tyres}>Tyres by lap</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ car, split, shown }) => (
            <tr key={car.driver} className={style(car)} hidden={!shown}>
              <td className={styles.position}>{car.position}</td>
              <th scope="row">
                {car.name} <span className={styles.team}>{car.team}</span>
              </th>
              <td className={styles.place}>{car.grid ?? (car.finish === "not_started" ? "" : "Pit")}</td>
              <td className={styles.place}>{car.after_lap_1}</td>
              {parts && (
                <>
                  <Part area="opening" label="Lap 1" split={split} scale={scale} />
                  <Part area="stops" label="Stops" split={split} scale={scale} />
                  <Part area="racing" label="Racing" split={split} scale={scale} />
                </>
              )}
              <td className={styles.gap}>{resultTo(car, benchmark, laps)}</td>
              <td className={styles.tyres}>
                <TyreStrip tyres={car.tyres} laps={laps} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {race.cars.length > FIRST && (
        <button type="button" className={styles.all} aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? `Show the first ${FIRST}` : `Show all ${race.cars.length} cars`}
        </button>
      )}
      <p className="note">
        {parts &&
          `Plus is time lost to ${benchmark.name}, minus is time gained. Racing laps mix car, driver, tyres and traffic. They show where time went, not whose car was better. Safety cars include virtual ones. Lapped and retired cars have no split.`}
        {added.length > 0 &&
          ` Time added by the stewards counts in the gap, not in the three parts: ${added.map(penalty).join(", ")}.`}
        {parts && withheld.length > 0 && ` No split for ${withheld.map((car) => car.name).join(", ")}: ${[...reasons].join(", ")}.`}
        {!parts && `Where the seconds went is not shown for this race: ${[...reasons].join(", ")}.`}
      </p>
    </>
  );
}

const penalty = (car: Car) => `${car.name} ${car.split!.added.toFixed(0)} s`;

type PartProps = { area: "opening" | "stops" | "racing"; label: string; split?: Split; scale: Bounds };

function Part({ area, label, split, scale }: PartProps) {
  if (!split) return <td className={`${styles.part} ${styles.empty}`} />;
  const from = percent(Math.min(0, split[area]), scale);
  const to = percent(Math.max(0, split[area]), scale);
  return (
    <td className={`${styles.part} ${styles[area]}`}>
      <small>{label}</small>
      <span className={styles.value}>{signed(split[area])}</span>
      <span className={styles.bar} aria-hidden="true">
        <i style={{ left: from, width: `calc(${to} - ${from})` }} />
      </span>
    </td>
  );
}

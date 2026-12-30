"use client";

import { useState, type PointerEvent } from "react";
import { gridFinding, gridOf, places, type Call } from "../lib/accuracy.ts";
import styles from "./Grid.module.css";

type Props = { calls: readonly Call[]; names: Record<string, string> };

const TONES = [
  ["right", "Within 1 place"],
  ["near", "2 or 3"],
  ["far", "4 to 6"],
  ["wrong", "7 or more"],
] as const;
const tone = (miss: number) => TONES[miss <= 1 ? 0 : miss <= 3 ? 1 : miss <= 6 ? 2 : 3]![0];

/** Every driver in every race: the lighter the cell, the closer the prediction. The easiest driver to predict is on top. */
export function Grid({ calls, names }: Props) {
  const [at, setAt] = useState<string | null>(null);
  const rows = gridOf(calls);
  const name = (driver: string) => names[driver] ?? driver;
  // One handler for the whole table: a cell carries its own words.
  const point = (event: PointerEvent<HTMLElement>) => setAt((event.target as HTMLElement).closest("td")?.dataset.said ?? null);
  const out = calls.some(({ rows }) => rows?.some((row) => row[3]));
  return (
    <>
      <p className="finding">{gridFinding(calls, names)}</p>
      <div>
        <table
          className={styles.grid}
          onPointerMove={point}
          onPointerDown={point}
          onPointerLeave={(event) => event.pointerType === "mouse" && setAt(null)}
        >
          <tbody>
            {rows.map(({ driver, cells, average }) => (
              <tr key={driver}>
                <th scope="row">{name(driver)}</th>
                {cells.map((cell, index) => {
                  const said = cell && `${calls[index]!.place}, ${name(driver)}: ${places(cell)}`;
                  return (
                    <td key={calls[index]!.place} data-said={said ?? undefined} className={cell ? (cell[3] ? styles.out : styles[tone(Math.abs(cell[1] - cell[2]!))]) : undefined}>
                      <span className="sr">{said ?? `${calls[index]!.place}: nothing to compare`}</span>
                    </td>
                  );
                })}
                <td className={styles.average}>{average?.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
          <tfoot aria-hidden="true">
            <tr>
              <th />
              {calls.map(({ place }) => (
                <th key={place}>
                  <span>{place}</span>
                </th>
              ))}
              <th />
            </tr>
          </tfoot>
        </table>
        <p className={styles.said} aria-hidden="true">
          {at ?? "Point at a square for the places."}
        </p>
      </div>
      <p className={styles.key}>
        {TONES.map(([key, words]) => (
          <span key={key}>
            <i className={styles[key]} /> {words}
          </span>
        ))}
        {out && (
          <span>
            <i className={styles.out} /> Out of the race
          </span>
        )}
        <span>
          <i /> Nothing to compare
        </span>
        <span>Number: average places off{out && ", without the races a car did not finish"}.</span>
      </p>
    </>
  );
}

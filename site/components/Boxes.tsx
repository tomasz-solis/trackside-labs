import type { ReactNode } from "react";
import styles from "./Compare.module.css";

type Option = readonly [value: string, label: string, group?: string];

/** One choice: its label, what is chosen, and what it can be. `slot` sets the colour under the box. */
export type Box = {
  slot: "first" | "second" | "benchmark" | "measure" | "race";
  label: string;
  value: string;
  options: readonly Option[];
  onPick: (value: string) => void;
};

const list = (options: readonly Option[]) =>
  options.map(([option, name]) => (
    <option key={option} value={option}>
      {name}
    </option>
  ));

/** `children` stand after the boxes: a switch that belongs to the same chart. */
export function Boxes({ legend, boxes, children }: { legend: string; boxes: readonly Box[]; children?: ReactNode }) {
  return (
    <fieldset className={styles.picker}>
      <legend className="sr">{legend}</legend>
      {boxes.map(({ slot, label, value, options, onPick }) => (
        <label key={slot} className={styles[slot]}>
          <span>{label}</span>
          <select value={value} onChange={(event) => onPick(event.target.value)} autoComplete="off">
            {[...new Set(options.map(([, , group]) => group))].map((group) => {
              const own = list(options.filter((option) => option[2] === group));
              return group ? (
                <optgroup key={group} label={group}>
                  {own}
                </optgroup>
              ) : (
                own
              );
            })}
          </select>
        </label>
      ))}
      {children}
    </fieldset>
  );
}

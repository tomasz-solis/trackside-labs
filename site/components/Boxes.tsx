import styles from "./Compare.module.css";

/** One choice: its label, what is chosen, and what it can be. `slot` sets the colour under the box. */
export type Box = {
  slot: "first" | "second" | "benchmark" | "measure";
  label: string;
  value: string;
  options: readonly (readonly [value: string, label: string])[];
  onPick: (value: string) => void;
};

export function Boxes({ legend, boxes }: { legend: string; boxes: readonly Box[] }) {
  return (
    <fieldset className={styles.picker}>
      <legend className="sr">{legend}</legend>
      {boxes.map(({ slot, label, value, options, onPick }) => (
        <label key={slot} className={styles[slot]}>
          <span>{label}</span>
          <select value={value} onChange={(event) => onPick(event.target.value)} autoComplete="off">
            {options.map(([option, name]) => (
              <option key={option} value={option}>
                {name}
              </option>
            ))}
          </select>
        </label>
      ))}
    </fieldset>
  );
}

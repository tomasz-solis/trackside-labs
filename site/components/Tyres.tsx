import type { TyreSet } from "../lib/schema.ts";
import styles from "./Tyres.module.css";

const letter = (set: TyreSet) => set.compound?.[0] ?? "?";
const colour = (set: TyreSet) => styles[set.compound ?? "unknown"];
const compound = (set: TyreSet) => set.compound?.toLowerCase() ?? "unrecorded";

/** Every set a car used, each as long as the laps it did. */
export function TyreStrip({ tyres, laps }: { tyres: TyreSet[]; laps: number }) {
  if (tyres.length === 0) return null;
  const left = laps - tyres.at(-1)!.to_lap;
  return (
    <>
      <span className={styles.strip} aria-hidden="true">
        {tyres.map((set) => (
          <i key={set.from_lap} className={colour(set)} style={{ flexGrow: set.to_lap - set.from_lap + 1 }}>
            {letter(set)}
          </i>
        ))}
        {left > 0 && <i style={{ flexGrow: left }} />}
      </span>
      <span className="sr">
        {tyres.map((set) => `${compound(set)} laps ${set.from_lap} to ${set.to_lap}`).join(", ")}
      </span>
    </>
  );
}

/** One stop on the gap chart, in the colour of the new tyre. */
export function TyreDot({ set, title, left, top }: { set: TyreSet; title: string; left: string; top: string }) {
  return (
    <span className={`${styles.dot} ${colour(set)}`} title={title} style={{ left, top }} aria-hidden="true">
      {letter(set)}
    </span>
  );
}

export function TyreKey() {
  return (
    <span>
      <i className={`${styles.sample} ${styles.MEDIUM}`} aria-hidden="true">
        M
      </i>
      Pit stop, in the colour of the new tyre
    </span>
  );
}

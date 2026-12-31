"use client";

import { useDeferredValue, useState, type ReactNode } from "react";
import { MOMENTS, type Moment } from "../lib/accuracy.ts";
import { Boxes } from "./Boxes.tsx";
import styles from "./Moments.module.css";

/** The one choice on the accuracy page: when the predictions were made. Everything below it follows. */
export function Moments({ views }: { views: Record<Moment, ReactNode> }) {
  const [moment, setMoment] = useState<Moment>("PRE");
  // The box shows the choice at once; the charts follow when they are ready.
  const shown = useDeferredValue(moment);
  const [models, setModels] = useState(false);
  return (
    <div className={styles.moments} data-models={models || undefined}>
      <Boxes
        legend="Predictions to check"
        boxes={[
          {
            slot: "first",
            label: "Predictions made",
            value: moment,
            options: MOMENTS.map(([key, name]) => [key, name] as const),
            onPick: (value) => setMoment(value as Moment),
          },
        ]}
      >
        <label className={styles.toggle}>
          <input type="checkbox" checked={models} onChange={(event) => setModels(event.target.checked)} autoComplete="off" />
          Model versions
        </label>
      </Boxes>
      {views[shown]}
    </div>
  );
}

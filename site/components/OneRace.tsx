"use client";

import { useState } from "react";
import { closeFinding, type Call } from "../lib/accuracy.ts";
import { Boxes } from "./Boxes.tsx";
import { Landed } from "./Landed.tsx";

type Side = { title: string; calls: readonly Call[] };

/** One race at a time: where every driver was predicted, and where they came. It starts with the last race. */
export function OneRace({ sides, names }: { sides: readonly Side[]; names: Record<string, string> }) {
  const [picked, setPicked] = useState<string | null>(null);
  const options = sides[0]!.calls.flatMap(({ place }, index) => (sides.some(({ calls }) => calls[index]!.rows) ? [place] : []));
  if (!options.length) return <p className="inside">No prediction to check yet.</p>;
  // A race picked at one moment may have no prediction at another.
  const place = picked && options.includes(picked) ? picked : options.at(-1)!;
  return (
    <>
      <Boxes
        legend="Race to check"
        boxes={[{ slot: "race", label: "Race", value: place, options: options.map((one) => [one, one] as const), onPick: setPicked }]}
      />
      <div className="inside pair">
        {sides.map(({ title, calls }) => {
          const rows = calls.find((call) => call.place === place)?.rows;
          return (
            <div key={title}>
              <h3>{title}</h3>
              {rows ? (
                <>
                  <p className="note">{closeFinding(rows)}</p>
                  <Landed rows={rows} names={names} />
                </>
              ) : (
                <p>No prediction was saved in time.</p>
              )}
            </div>
          );
        })}
      </div>
    </>
  );
}

"use client";

import { useState } from "react";
import { around } from "../lib/chart.ts";
import { swap, type Picks } from "../lib/compare.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { points } from "../lib/season.ts";
import { Boxes } from "./Boxes.tsx";
import { ROOM } from "./GapChart.tsx";
import { SeasonLines } from "./SeasonLines.tsx";

const SLOTS = [
  ["first", "Driver 1"],
  ["second", "Driver 2"],
  ["benchmark", "Measured against"],
] as const;
const gap = (behind: number | null) => (behind ? `${points(Math.abs(behind))} ${behind < 0 ? "ahead" : "behind"}` : "level");

/** Two drivers against a third, in points after every race. It starts with the first three of the championship. */
export function TitleRace({ races, names, driver_points: drivers }: Pick<SeasonPage, "races" | "names" | "driver_points">) {
  const [picks, setPicks] = useState<Picks>({ benchmark: drivers[0]!.name, first: drivers[1]!.name, second: drivers[2]!.name });
  const name = (code: string) => names[code] ?? code;
  const after = (code: string) => drivers.find((one) => one.name === code)!.points;
  const zero = after(picks.benchmark);
  const lines = (["second", "first"] as const).map((slot) => {
    const behind = races.map(({ round }) => zero[round]! - after(picks[slot])[round]!);
    return { slot, name: name(picks[slot]), values: behind, line: behind, dots: false };
  });
  const benchmark = name(picks.benchmark);
  const now = [...lines].reverse().map((line) => `${line.name}: ${gap(line.values.at(-1)!)}`);
  const summary = `Against ${benchmark} after ${races.at(-1)!.place}. ${now.join(". ")}.`;

  return (
    <div>
      <Boxes
        legend="Drivers to compare"
        boxes={SLOTS.map(([slot, label]) => ({
          slot,
          label,
          value: picks[slot],
          options: drivers.map((one) => [one.name, name(one.name)] as const),
          onPick: (value: string) => setPicks(swap(picks, slot, value)),
        }))}
      />
      <SeasonLines
        races={races}
        lines={lines}
        scale={around(lines.flatMap(({ values }) => values), 5, ROOM)}
        benchmark={benchmark}
        up={`Points ahead of ${benchmark}`}
        down={`Points behind ${benchmark}`}
        label={`Points to ${benchmark} after each race. ${summary}`}
        read={gap}
        dot={gap}
        notes={(index) => {
          const race = races[index]!;
          return [`${race.winner ? name(race.winner) : "Nobody"} won${race.sprint ? ". A sprint weekend: up to 33 points" : ""}.`];
        }}
      >
        <span>{summary}</span>
        <span>Point at a race for who won it.</span>
      </SeasonLines>
    </div>
  );
}

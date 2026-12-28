"use client";

import { useState } from "react";
import { around, signedPace } from "../lib/chart.ts";
import { swap, type Picks, type Slot } from "../lib/compare.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { pace, paceTo, qualifying, recent, record, rivals, teamOrder, type Measure } from "../lib/teams.ts";
import { Boxes } from "./Boxes.tsx";
import { ROOM } from "./GapChart.tsx";
import { ranked } from "./Ranked.tsx";
import { SeasonLines } from "./SeasonLines.tsx";

const MEASURES = [
  ["qualifying", "Qualifying pace"],
  ["by_round", "Race pace"],
] as const;
const MEANING = {
  by_round: "Race pace: laps without a stop or a (virtual) safety car. Fuel, tyres and traffic still differ.",
  qualifying: "Qualifying pace: the best lap of either car.",
};

/**
 * Two teams against a third, race by race. On a team's own page it starts as team 1. With `picks` the page has chosen the
 * teams, and only the measure is left to choose here.
 */
export function TeamLines({ season, about, picks: given, race: round }: { season: SeasonPage; about?: string; picks?: Picks; race?: string }) {
  const [measure, setMeasure] = useState<Measure>("by_round");
  const [chosen, setChosen] = useState<Picks>();
  const race = measure === "by_round";
  const teams = teamOrder(season, race ? pace : qualifying);
  const picks = given ?? chosen ?? rivals(teams, about);
  const enough = season.season_order_from_race;
  const { races } = season;
  const team = (slot: Slot) => teams.find((one) => one.team === picks[slot])!;
  const benchmark = team("benchmark");
  const lines = (["second", "first"] as const).map((slot) => {
    const gaps = paceTo(team(slot), benchmark, measure, races.map((race) => race.round));
    return { slot, name: picks[slot], values: gaps, line: recent(gaps, enough), record: record(gaps) };
  });
  const scale = around(lines.flatMap((line) => line.values.filter((gap) => gap !== null)), 0.1, ROOM);
  const options = ranked(season, race ? "pace" : "qualifying", picks.benchmark).rows.map(({ name }) => [name, name] as const);
  const sentences = [...lines].reverse().map(({ name, record: total }) => {
    if (!total) return `${name} and ${benchmark.team} have no race to compare.`;
    const middle = Math.abs(total.typical).toFixed(2);
    const typical = middle === "0.00" ? "level" : `${middle} s a lap ${total.typical < 0 ? "faster" : "slower"}`;
    return `${name} was faster than ${benchmark.team} in ${total.faster} of ${total.races} races${
      total.races >= enough ? `, and ${typical} in the median one` : ""
    }.`;
  });

  return (
    <div>
      <Boxes
        legend={given ? "What to show" : "Teams to compare"}
        boxes={[
          ...(given
            ? []
            : ([
                ["first", "Team 1"],
                ["second", "Team 2"],
                ["benchmark", "Measured against"],
              ] as const)
          ).map(([slot, label]) => ({
            slot,
            label,
            value: picks[slot],
            options,
            onPick: (value: string) => setChosen(swap(picks, slot, value)),
          })),
          {
            slot: "measure",
            label: "Pace in",
            value: measure,
            options: MEASURES,
            onPick: (value) => setMeasure(value as Measure),
          },
        ]}
      />
      <SeasonLines
        key={round}
        races={races}
        race={round ? races.findIndex((one) => String(one.round) === round) + 1 : undefined}
        lines={lines}
        scale={scale}
        unit=" s"
        benchmark={benchmark.team}
        up={`Faster than ${benchmark.team}`}
        down={`Slower than ${benchmark.team}`}
        label={`Seconds a lap to ${benchmark.team} in each race. ${sentences.join(" ")}`}
        read={(gap) => (gap === null ? "no time" : `${Math.abs(gap).toFixed(2)} s ${gap < 0 ? "faster" : "slower"}`)}
        dot={(gap) => `${signedPace(gap)} s a lap`}
      >
        <span>{sentences.join(" ")}</span>
        <span>
          Dot: one race.{" "}
          {races.length >= enough
            ? `Line: the median of the last ${enough} races.`
            : `A line starts at race ${enough}: a few races do not show an order.`}{" "}
          {MEANING[measure]}
        </span>
      </SeasonLines>
    </div>
  );
}

"use client";

import { useState } from "react";
import { lineups, mateOf, versus } from "../lib/drivers.ts";
import type { DriversPage, SeasonPage } from "../lib/schema.ts";
import { Boxes } from "./Boxes.tsx";
import { placeOf } from "./Ranked.tsx";
import { Versus } from "./Versus.tsx";

/** Any two drivers of the season. The second one is the teammate of the first until the reader picks another. */
export function Drivers({ season, page }: { season: SeasonPage; page: DriversPage }) {
  const teams = lineups(season, page);
  const [picks, setPicks] = useState(() => {
    const [first, second] = teams.find((team) => team.drivers.length > 1)?.drivers ?? [];
    return { first, second, picked: false };
  });
  const [chosen, setRace] = useState("");
  const { first, second, picked } = picks;
  if (!first || !second) return null;

  const options = teams.flatMap(({ team, drivers }) => drivers.map((code) => [code, season.names[code] ?? code, team] as const));
  const pickFirst = (code: string) => {
    const next = code === second ? first : second;
    setPicks({ first: code, second: picked ? next : (mateOf(page, code) ?? next), picked });
  };
  const two = versus(page, first, second);
  const races = two.left === 1 ? "race" : "races";
  // A race only one of them drove is no longer a choice.
  const race = two.rounds.includes(Number(chosen)) ? chosen : "";

  return (
    <div>
      <Boxes
        legend="Drivers to compare"
        boxes={[
          { slot: "first", label: "Driver 1", value: first, options, onPick: pickFirst },
          {
            slot: "second",
            label: "Driver 2",
            value: second,
            options,
            onPick: (code) => setPicks({ first: code === first ? second : first, second: code, picked: true }),
          },
          {
            slot: "race",
            label: "Race",
            value: race,
            options: [["", "All races"], ...two.rounds.map((round) => [String(round), placeOf(season, String(round))] as const)],
            onPick: setRace,
          },
        ]}
      />
      <Versus
        season={season}
        versus={two}
        place="only"
        race={race}
        onRace={setRace}
        left={two.left ? `Teammates are compared in the same car, so ${two.left} more ${races} in different cars are left out.` : undefined}
      />
    </div>
  );
}

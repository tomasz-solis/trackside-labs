"use client";

import { memo, useDeferredValue, useState } from "react";
import { swap, type Picks } from "../lib/compare.ts";
import { CORNERS, cornersOfRace } from "../lib/gaps.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { cornersFinding } from "../lib/team.ts";
import { rivals, teamOrder } from "../lib/teams.ts";
import type { TeamParts } from "../lib/track.ts";
import { Boxes } from "./Boxes.tsx";
import { capital, KINDS_NOTE, MARKS, marksIn, MEASURES, placeOf, ranked, Ranked, RankedRows } from "./Ranked.tsx";
import { TeamLines } from "./TeamLines.tsx";
import { Where } from "./Where.tsx";

const SLOTS = [
  ["first", "Team 1"],
  ["second", "Team 2"],
  ["benchmark", "Measured against"],
] as const;

/** All cars in every measure, one headed part each. One set of teams, and one race or all of them, steers all of it. */
export function Cars({ season, parts }: { season: SeasonPage; parts: TeamParts }) {
  const [picks, setPicks] = useState<Picks>(() => rivals(teamOrder(season)));
  const [race, setRace] = useState("");
  const options = ranked(season, "pace").rows.map(({ name }) => [name, name] as const);

  return (
    <div>
      <Boxes
        legend="Teams to compare"
        boxes={[
          ...SLOTS.map(([slot, label]) => ({
            slot,
            label,
            value: picks[slot],
            options,
            onPick: (value: string) => setPicks(swap(picks, slot, value)),
          })),
          {
            slot: "race",
            label: "Race",
            value: race,
            options: [["", "All races"], ...season.races.map((one) => [String(one.round), one.place] as const)],
            onPick: setRace,
          },
        ]}
      />
      {/* The boxes show the choice at once; the charts follow when they are ready. */}
      <Charts season={season} parts={parts} picks={useDeferredValue(picks)} race={useDeferredValue(race)} onRace={setRace} />
    </div>
  );
}

type Shown = { season: SeasonPage; parts: TeamParts; picks: Picks; race: string; onRace: (round: string) => void };

/** Every chart under the boxes. Drawn again only when what it shows changes. */
const Charts = memo(function Charts({ season, parts, picks, race, onRace }: Shown) {
  const place = placeOf(season, race);
  const shared = { season, picks, picked: picks.benchmark, race, onRace };
  return (
    <>
      <section className="only">
        <h2>Pace</h2>
        <div className="pair even">
          {(["qualifying", "pace"] as const).map((measure) => (
            <div key={measure}>
              <h3>{measure === "pace" ? "Race" : "Qualifying"}</h3>
              <Ranked {...shared} measure={measure} short />
            </div>
          ))}
        </div>
        <p className="note">
          In every team chart, further left is faster.{" "}
          {race
            ? `${marksIn(place)} The fastest team of ${place} is on top. Choose "All races" to see the whole season again.`
            : `One dot per race: point at it for its name, pick it to see that race alone. ${MARKS} The order is by the gap to the fastest team, whoever the others are measured against.`}
        </p>
      </section>
      <section>
        <h2>
          {picks.first} and {picks.second}, race by race
        </h2>
      </section>
      <TeamLines season={season} picks={picks} race={race} />
      <section className="part">
        <h2>Where the time goes in qualifying</h2>
        <Where season={season} parts={parts} picks={picks} race={race} onRace={onRace} />
      </section>
      <section className="part">
        <h2>Top speed</h2>
        <Ranked {...shared} measure="speed" short />
      </section>
      <section className="part">
        <h2>Corners</h2>
        <p className="finding">{race ? cornersOfRace(season, race, place) : cornersFinding(season)}</p>
        <div className="three">
          {CORNERS.map((kind) => (
            <div key={kind}>
              <h3>{capital(kind)}</h3>
              <RankedRows {...shared} measure={kind} />
            </div>
          ))}
        </div>
        <p className="note">
          {MEASURES.slow.note(picks.benchmark)} {KINDS_NOTE}
        </p>
      </section>
    </>
  );
});

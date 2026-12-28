"use client";

import { useState } from "react";
import { accuracyOf, hardest, madeEarly, missing, smooth, straight, tracks, trendFinding, versions, why, type Scored } from "../lib/accuracy.ts";
import { around } from "../lib/chart.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { Boxes } from "./Boxes.tsx";
import { ROOM } from "./GapChart.tsx";
import { SeasonLines } from "./SeasonLines.tsx";
import styles from "./Trend.module.css";

const SESSIONS = [
  ["qualifying", "Qualifying"],
  ["race", "Race"],
] as const;
const off = (value: number) => `${Math.abs(value).toFixed(1)} places off`;

/**
 * How far off two ways to predict were, race by race. It starts with the last prediction against the hardest simple
 * guess, in qualifying: more of those predictions were saved in time. Model versions stay hidden until asked for.
 */
export function Trend({ season }: { season: SeasonPage }) {
  const start = (session: Scored) => ({ session, first: "ours", second: hardest(season, session).key });
  const [picks, setPicks] = useState(() => start("qualifying"));
  const [shown, setShown] = useState(false);
  const all = tracks(season, picks.session);
  const [first, second] = [all.find((one) => one.key === picks.first)!, all.find((one) => one.key === picks.second)!];
  const { races } = season;
  const early = races.map((race) => picks.first === "ours" && madeEarly(season, picks.session, String(race.round)));
  // The chart puts its smallest value on top. A miss below zero turns that round: a falling line gets better.
  const lines = ([["second", second], ["first", first]] as const).map(([slot, { name, by_round }]) => {
    const values = races.map((race) => (String(race.round) in by_round ? -by_round[String(race.round)]! : null));
    // Two sets of dots and wiggles hide the direction, so the comparison is its trend alone.
    return slot === "first"
      ? { slot, name, values, line: smooth(values), trend: straight(values), open: early }
      : { slot, name, values, line: straight(values), dots: false };
  });
  // One scale for every pick in a session, so a new pick moves the line and not the axis.
  const scale = around(all.flatMap((one) => Object.values(one.by_round).map((value) => -value)), 0.3, ROOM);
  const options = (list: typeof all) => list.map(({ key, name }) => [key, name] as const);
  const guesses = ["qualifying_order", "last_practice", "last_five", "last_one"];
  const models = shown ? versions(season, picks.session) : [];
  const at = (round: string) => races.findIndex((race) => String(race.round) === round);
  const notes = (index: number) => {
    if (picks.first !== "ours") return [];
    const round = String(races[index]?.round);
    const version = shown && accuracyOf(season, picks.session).forecasts[round]?.model_version;
    return [...(version ? [`Model ${version}.`] : []), ...why(season, picks.session, round)];
  };

  return (
    <div>
      <Boxes
        legend="Predictions to compare"
        boxes={[
          {
            slot: "first",
            label: "Prediction",
            value: picks.first,
            options: options(all.filter(({ key }) => !guesses.includes(key))),
            // Picking the one already compared with swaps the two.
            onPick: (value) => setPicks((now) => ({ ...now, first: value, second: value === now.second ? now.first : now.second })),
          },
          {
            slot: "second",
            label: "Compared with",
            value: picks.second,
            options: options(all.filter(({ key }) => key !== picks.first)),
            onPick: (value) => setPicks((now) => ({ ...now, second: value })),
          },
          {
            slot: "measure",
            label: "Session",
            value: picks.session,
            options: SESSIONS,
            onPick: (value) => setPicks(start(value as Scored)),
          },
        ]}
      >
        <label className={styles.toggle}>
          <input type="checkbox" checked={shown} onChange={(event) => setShown(event.target.checked)} autoComplete="off" />
          Model versions
        </label>
      </Boxes>
      <SeasonLines
        races={races}
        lines={lines}
        scale={scale}
        up="Worse: further off"
        down="Better: closer to the result"
        marks={models.flatMap(({ version, round }) => (round ? [{ index: at(round), label: version }] : []))}
        gaps={races.flatMap((race, index) => (String(race.round) in first.by_round ? [] : [index]))}
        label={`Places off in each race. ${trendFinding(first, second)}`}
        read={(value) => (value === null ? "none saved in time" : off(value))}
        dot={off}
        notes={notes}
      >
        <span>{trendFinding(first, second)}</span>
        <span>
          Places off for the average driver: a falling line comes closer to the result. Thick line: the general trend. Thin line: the
          average of the last three races. Dot: one race.{" "}
          {early.some(Boolean) && "Open circle: an earlier prediction, because no later one was saved. "}
          Point at a race for what happened in it.
        </span>
        <span>{missing(season, picks.session) && `× ${missing(season, picks.session)}`}</span>
      </SeasonLines>
      {shown && (
        <section className={styles.versions}>
          <h2>What each model version changed</h2>
          <ol>
            {models.map(({ version, what, round }) => (
              <li key={version}>
                <b>{version}</b>
                <span>
                  {what} <em>{round ? `From ${races[at(round)]!.place}.` : "No race used it for its last prediction."}</em>
                </span>
              </li>
            ))}
          </ol>
        </section>
      )}
    </div>
  );
}

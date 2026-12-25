"use client";

import { useState } from "react";
import { around, percent, segments, signedPace, spread, ticks } from "../lib/chart.ts";
import { swap, type Picks, type Slot } from "../lib/compare.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { paceTo, recent, record, teamOrder, type Measure } from "../lib/teams.ts";
import { Boxes } from "./Boxes.tsx";
import { ROOM } from "./GapChart.tsx";
import styles from "./GapChart.module.css";
import { Cursor, Slider, useScrub, type Reading } from "./Scrub.tsx";

const MEASURES = [
  ["by_round", "Race pace"],
  ["qualifying", "Qualifying pace"],
] as const;
const MEANING = {
  by_round: "Race pace: laps without a stop or safety car. Fuel, tyres and traffic still differ.",
  qualifying: "Qualifying pace: the best lap of either car.",
};
const NAME = 4.6;

/** Two teams against a third, race by race. */
export function TeamLines({ season }: { season: SeasonPage }) {
  const teams = teamOrder(season);
  const [picks, setPicks] = useState<Picks>(() => ({
    benchmark: teams[0]!.team,
    first: teams[1]!.team,
    second: teams[2]!.team,
  }));
  const [measure, setMeasure] = useState<Measure>("by_round");
  const enough = season.season_order_from_race;
  const races = season.races.filter((race) => race.winner !== null);
  const team = (slot: Slot) => teams.find((one) => one.team === picks[slot])!;
  const benchmark = team("benchmark");
  const lines = (["second", "first"] as const).map((slot) => {
    const gaps = paceTo(team(slot), benchmark, measure, races.map((race) => race.round));
    return { slot, name: picks[slot], gaps, form: recent(gaps, enough), record: record(gaps) };
  });
  const scale = around(lines.flatMap((line) => line.gaps.filter((gap) => gap !== null)), 0.1, ROOM);
  const height = scale.high - scale.low;
  const last = Math.max(races.length, 2);
  const { at, setAt, pointer } = useScrub(races.length);
  const across = { low: 1, high: last };
  const ends = [
    { slot: "benchmark" as const, name: benchmark.team, end: 0 },
    ...lines.map(({ slot, name, gaps, form }) => ({
      slot,
      name,
      end: form.at(-1) ?? gaps.findLast((gap) => gap !== null) ?? 0,
    })),
  ].sort((a, b) => a.end - b.end);
  const labels = spread(ends.map(({ end }) => parseFloat(percent(end, scale))), NAME, 98);
  const options = teams.map((one) => [one.team, one.team] as const);
  const sentences = [...lines].reverse().map(({ name, record: total }) => {
    if (!total) return `${name} and ${benchmark.team} have no race to compare.`;
    const middle = Math.abs(total.typical).toFixed(2);
    const typical = middle === "0.00" ? "level" : `${middle} s a lap ${total.typical < 0 ? "faster" : "slower"}`;
    return `${name} was faster than ${benchmark.team} in ${total.faster} of ${total.races} races${
      total.races >= enough ? `, and ${typical} in the median one` : ""
    }.`;
  });

  const index = (at ?? races.length) - 1;
  const reading: Reading = {
    title: races[index]?.place ?? "",
    rows: [...lines].reverse().map(({ slot, name, gaps }) => {
      const gap = gaps[index] ?? null;
      return {
        slot,
        name,
        text: gap === null ? "no time" : `${Math.abs(gap).toFixed(2)} s ${gap < 0 ? "faster" : "slower"}`,
        top: gap === null ? undefined : percent(gap, scale),
      };
    }),
  };
  const tops = reading.rows.flatMap((row) => (row.top ? [parseFloat(row.top)] : []));
  const low = tops.length > 0 && tops.reduce((sum, top) => sum + top, 0) / tops.length < 50;

  return (
    <div>
      <Boxes
        legend="Teams to compare"
        boxes={[
          ...(
            [
              ["first", "Team 1"],
              ["second", "Team 2"],
              ["benchmark", "Measured against"],
            ] as const
          ).map(([slot, label]) => ({
            slot,
            label,
            value: picks[slot],
            options,
            onPick: (value: string) => setPicks((now) => swap(now, slot, value)),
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
      <figure className={styles.figure}>
        <div className={`${styles.plot} ${styles.season}`} {...pointer}>
          <svg
            viewBox={`1 ${scale.low} ${last - 1} ${height}`}
            preserveAspectRatio="none"
            role="img"
            aria-label={`Seconds a lap to ${benchmark.team} in each race. ${sentences.join(" ")}`}
          >
            <g>
              <polyline points={`1,0 ${last},0`} />
            </g>
            {lines.map(({ slot, form }) => (
              <g key={slot} className={styles[slot]}>
                {segments(form).map((part) => (
                  <polyline key={part[0]![0]} points={part.map((point) => point.join(",")).join(" ")} />
                ))}
              </g>
            ))}
          </svg>
          {ticks(scale).map((gap) => (
            <span
              key={gap}
              className={gap === 0 ? `${styles.gap} ${styles.zero}` : styles.gap}
              style={{ top: percent(gap, scale) }}
            >
              <b>{Math.abs(gap)} s</b>
            </span>
          ))}
          {races.map((race, index) => (
            <span
              key={race.slug}
              className={index % 4 ? `${styles.race} ${styles.between}` : styles.race}
              style={{ left: percent(index + 1, across) }}
            >
              {race.place}
            </span>
          ))}
          {lines.flatMap(({ slot, name, gaps }) =>
            gaps.map((gap, index) =>
              gap === null ? null : (
                <span
                  key={`${slot}${index}`}
                  className={`${styles.dot} ${styles[slot]}`}
                  style={{ left: percent(index + 1, across), top: percent(gap, scale) }}
                  title={`${races[index]!.place}: ${name} ${signedPace(gap)} s a lap`}
                />
              ),
            ),
          )}
          {ends.map(({ slot, name }, index) => (
            <span key={slot} className={`${styles.end} ${styles[slot]}`} style={{ top: `${labels[index]}%` }}>
              <b>{name}</b>
            </span>
          ))}
          <span className={styles.ahead}>Faster than {benchmark.team}</span>
          <span className={styles.behind}>Slower than {benchmark.team}</span>
          {at !== null && <Cursor left={percent(at, across)} low={low} reading={reading} />}
        </div>
        <div className={styles.slide}>
          <Slider label="Race" count={races.length} at={at} reading={reading} onPick={setAt} />
        </div>
        <figcaption className={styles.key}>
          <span>{sentences.join(" ")}</span>
          <span>
            Dot: one race.{" "}
            {races.length >= enough
              ? `Line: the median of the last ${enough} races.`
              : `A line starts at race ${enough}: a few races do not show an order.`}{" "}
            {MEANING[measure]}
          </span>
        </figcaption>
      </figure>
    </div>
  );
}

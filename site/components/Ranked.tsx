import { signed, signedPace, type Bounds } from "../lib/chart.ts";
import { corner, cornerGaps, CORNERS, gapFinding, raceFinding, speed, spreadFinding, type Kind } from "../lib/gaps.ts";
import type { Picks } from "../lib/compare.ts";
import type { SeasonPage, TeamPace } from "../lib/schema.ts";
import { against, drawn, lastRace, pace, pageOf, qualifying, teamOrder, unmeasured, type Gaps, type Read } from "../lib/teams.ts";
import { RaceRows } from "./RaceRows.tsx";

type Measure = {
  read: Read;
  unit: string;
  digits: 1 | 2;
  /** Room right of the slowest car. */
  air: number;
  say: (gap: number) => string;
  note: (than: string) => string;
};

const corners = (kind: Kind): Measure => ({
  read: corner(kind),
  unit: "%",
  digits: 1,
  air: 0.5,
  say: (gap) => `${gap.toFixed(1)}%`,
  note: (than) =>
    `Percent slower than ${than} at the slowest point of each corner, on every car's best qualifying lap: the mean of a team's two cars.`,
});
export const KINDS_NOTE = "Slow corners are under 140 km/h there, fast ones over 210, medium ones between.";
export const capital = (word: string) => word[0]!.toUpperCase() + word.slice(1);

/** What teams can be ranked in. */
export const MEASURES = {
  pace: {
    read: pace,
    unit: " s",
    digits: 2,
    air: 0.2,
    say: (gap) => `${gap.toFixed(2)} s a lap`,
    note: (than) => `Seconds a lap slower than ${than}, on laps without a stop or a (virtual) safety car.`,
  },
  qualifying: {
    read: qualifying,
    unit: " s",
    digits: 2,
    air: 0.2,
    say: (gap) => `${gap.toFixed(2)} s`,
    note: (than) => `Seconds slower than ${than} in qualifying: the best lap of either car.`,
  },
  speed: {
    read: speed,
    unit: "",
    digits: 1,
    air: 1,
    say: (gap) => `${gap.toFixed(1)} km/h`,
    note: (than) =>
      `Km/h slower than ${than} through the speed trap in qualifying: the best of each car, then the mean of the two. It is the speed a car reaches, not engine power: wings, battery and a tow count too.`,
  },
  slow: corners("slow"),
  medium: corners("medium"),
  fast: corners("fast"),
} satisfies Record<string, Measure>;
export type MeasureKey = keyof typeof MEASURES;

const isKind = (key: MeasureKey): key is Kind => (CORNERS as readonly string[]).includes(key);
/** The team everybody is measured from: the picked one, or the fastest in this measure. */
const zeroOf = (season: SeasonPage, read: Read, picked?: string) =>
  season.team_pace.find((team) => team.team === picked) ?? teamOrder(season, read)[0]!;

/** From the fastest to the slowest value. The three kinds of corner share one scale, so they can be compared. */
function scaleOf(season: SeasonPage, key: MeasureKey, picked?: string, race?: string): Bounds {
  const { air } = MEASURES[key];
  const values = (isKind(key) ? CORNERS.map(corner) : [MEASURES[key].read]).flatMap((read) => {
    const zero = zeroOf(season, read, picked);
    return season.team_pace.flatMap((team) => drawn(against(read(team), read(zero)), race));
  });
  return boundsOf(values, air);
}

export function boundsOf(values: readonly number[], air: number): Bounds {
  const low = Math.min(0, ...values);
  return { low: low && low - air, high: Math.max(0, ...values) + air };
}

const write = (value: number, { digits }: Measure) => (digits === 2 ? signedPace : signed)(value);

/** One row of the chart: its races, and the picked race, the typical gap, or the last race's before there is one. */
function rowOf(gaps: Gaps, settled: boolean, last: number | undefined, measure: Measure, race?: string) {
  const value = race ? gaps.by_round[race] : settled ? gaps.middle?.median : gaps.by_round[String(last)];
  const typical = gaps.middle && { at: gaps.middle.median, low: gaps.middle.low, high: gaps.middle.high };
  const number = value === undefined ? "–" : write(value, measure) + (measure.unit === "%" ? measure.unit : "");
  return { by_round: gaps.by_round, typical, value, number };
}

/** The place of a round, as the season names it. */
export const placeOf = (season: SeasonPage, round: string) => season.races.find((race) => String(race.round) === round)?.place ?? "";

/** What a dot says: the race and its value. */
const teller = (season: SeasonPage, measure: Measure) => (round: string, value: number) =>
  `${placeOf(season, round)}: ${write(value, measure)}${measure === MEASURES.speed ? " km/h" : measure.unit}`;

/** Every team in one measure, fastest first: over the season, or in the picked race. */
export function ranked(season: SeasonPage, key: MeasureKey, picked?: string, race?: string) {
  const { read } = MEASURES[key];
  const zero = zeroOf(season, read, picked);
  const all = teamOrder(season, read).map((team) => ({ name: team.team, gaps: against(read(team), read(zero)) }));
  const settled = all.some(({ gaps }) => gaps.middle);
  const last = lastRace(season, read);
  const rows = all.map(({ name, gaps }) => ({ name, href: pageOf(season.year, name), ...rowOf(gaps, settled, last?.round, MEASURES[key], race) }));
  if (race) rows.sort((a, b) => (a.value ?? 1e9) - (b.value ?? 1e9));
  return { zero, rows, settled, last };
}

const axis = ({ unit }: Measure, steps = 5) => ({ steps, unit: (tick: number) => `${signed(tick).replace(".0", "")}${unit}` });
export const MARKS = "White mark and number: the middle one of its races. White line: where that middle most likely sits.";
/** The same with one race picked. */
export const marksIn = (place: string) => `Dot and number: ${place}. Thin line: the middle one of its races.`;

type Props = {
  season: SeasonPage;
  measure: MeasureKey;
  picked?: string;
  about?: string;
  /** Two teams the reader follows, drawn in their colours. */
  picks?: Picks;
  /** The round the reader picked, and how a dot picks one. */
  race?: string;
  onRace?: (round: string) => void;
};

/** Every team in one measure, one row each. */
export function RankedRows({ season, measure, picked, about, picks, race, onRace }: Props) {
  return (
    <RaceRows
      about={about}
      scale={scaleOf(season, measure, picked, race)}
      {/* The kinds of corner stand side by side, so there is room for fewer labels. */
      ...axis(MEASURES[measure], isKind(measure) ? 3 : 5)}
      tell={teller(season, MEASURES[measure])}
      race={race}
      onRace={onRace}
      rows={ranked(season, measure, picked, race).rows.map((row) => ({
        ...row,
        slot: row.name === picks?.first ? "first" : row.name === picks?.second ? "second" : undefined,
      }))}
    />
  );
}

/** The ranking of every team in one measure, in words and as a chart. `short` where the page says once how to read them all. */
export function Ranked({ short, ...props }: Props & { short?: boolean }) {
  const { season, measure, picked, about, picks, race } = props;
  const one: Measure = MEASURES[measure];
  const { zero, settled, last } = ranked(season, measure, picked);
  const shown = race ?? (settled || !last ? "" : String(last.round));
  const spread = measure === "speed" && (!about || about === zero.team);
  return (
    <>
      <p className="finding">
        {race
          ? raceFinding(season, one.read, one.say, zero, race, placeOf(season, race), picks ? [picks.first, picks.second] : [])
          : spread
            ? spreadFinding(season, one.read, one.say)
            : gapFinding(season, one.read, one.say, zero, about)}
      </p>
      <RankedRows {...props} />
      <p className="note">
        {one.note(zero.team)} {!short && "Further left is faster. One dot per race. "}
        {settled ? !short && MARKS : `The number is ${last?.place} only: one race is not a season order.`}{" "}
        {unmeasured(season, one.read, shown ? { round: shown, place: placeOf(season, shown) } : undefined)}
      </p>
    </>
  );
}

/** One team in every kind of corner, each against the team that is the fastest there. */
export function CornerRows({ season, own }: { season: SeasonPage; own: TeamPace }) {
  const all = cornerGaps(season, own);
  const settled = all.some(({ middle }) => middle);
  const last = lastRace(season, corner("slow"));
  return (
    <>
      <RaceRows
        scale={boundsOf(all.flatMap(({ by_round }) => Object.values(by_round)), MEASURES.slow.air)}
        {...axis(MEASURES.slow)}
        tell={teller(season, MEASURES.slow)}
        rows={all.map(({ kind, ...gaps }) => ({ name: capital(kind), ...rowOf(gaps, settled, last?.round, MEASURES.slow) }))}
      />
      <p className="note">
        Percent slower than the fastest team in each kind: {all.map(({ kind, top }) => `${top.team} in ${kind} ones`).join(", ")}.{" "}
        {!settled && `The number is ${last?.place} only.`}
      </p>
    </>
  );
}

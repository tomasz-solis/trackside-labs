import type { DriversPage, LapSplit, SeasonPage, Track } from "./schema.ts";
import { PART, SHARES, WHERE, type Share } from "./drivers.ts";
import { listed } from "./findings.ts";
import { CORNERS } from "./gaps.ts";
import { ordinal } from "./story.ts";
import { against, isClear, middleOf, type Gaps } from "./teams.ts";

// What a track's lap is made of, beside where each team gained and lost time on it.

/** The four parts of the lap in seconds, and full throttle in percent of the lap. */
const PARTS = [...SHARES, "full_throttle"] as const;
type Part = (typeof PARTS)[number];

/** Each part by team and round, the mean of its cars with a clear speed trace. Seconds are behind the best of Q1. */
export type TeamParts = Readonly<Record<string, Readonly<Record<Part, Readonly<Record<string, number>>>>>>;

export function partsOf(page: DriversPage): TeamParts {
  const parts: Record<string, Record<Part, Record<string, number>>> = {};
  for (const [round, { Q1 = {} }] of Object.entries(page.qualifying)) {
    const cars = new Map<string, LapSplit[]>();
    for (const { driver, team, rounds } of page.seats) {
      const lap = Q1[driver];
      if (typeof lap?.straights === "number" && rounds.includes(Number(round))) cars.set(team, [...(cars.get(team) ?? []), lap]);
    }
    for (const [team, laps] of cars) {
      const own = (parts[team] ??= { slow: {}, medium: {}, fast: {}, straights: {}, full_throttle: {} });
      for (const part of PARTS) {
        const values = laps.flatMap((lap) => lap[part] ?? []);
        if (values.length) own[part][round] = values.reduce((sum, one) => sum + one, 0) / values.length;
      }
    }
  }
  return parts;
}

/** One team against another in each part of the lap; plus is slower. Four parts take a wider range, as for two drivers. */
export function partsTo(parts: TeamParts, team: string, zero: string): Record<Part, Gaps> {
  const read = (name: string, part: Part): Gaps => ({ by_round: parts[name]?.[part] ?? {}, middle: null });
  return Object.fromEntries(
    PARTS.map((part) => {
      const { by_round } = against(read(team, part), read(zero, part));
      const values = Object.values(by_round);
      return [part, { by_round, middle: values.length < PART.enough ? null : middleOf(values, PART.tail) }];
    }),
  ) as Record<Part, Gaps>;
}

/** Percent of the lap at full throttle, most first: in one race, or the average of the races all of them have. */
export function throttleOf(parts: TeamParts, teams: readonly string[], race?: string): { name: string; value: number | undefined }[] {
  const of = (name: string) => parts[name]?.full_throttle ?? {};
  const rounds = race ? [race] : Object.keys(of(teams[0]!)).filter((round) => teams.every((name) => round in of(name)));
  return teams
    .map((name) => {
      const values = rounds.flatMap((round) => of(name)[round] ?? []);
      return { name, value: values.length ? values.reduce((sum, one) => sum + one, 0) / values.length : undefined };
    })
    .sort((a, b) => (b.value ?? -1) - (a.value ?? -1));
}

/** Which teams are at full throttle for clearly more or less of the lap than `zero`, race for race. */
export function throttleFinding(parts: TeamParts, teams: readonly string[], zero: string): string {
  const known = teams.flatMap((name) => {
    const { middle } = partsTo(parts, name, zero).full_throttle;
    return middle ? [{ name, side: !isClear(middle) ? "close" : middle.median > 0 ? "more" : "less" }] : [];
  });
  if (!known.length) return `Too early to compare: that takes ${PART.enough} races.`;
  const said = [["more", `Clearly more than ${zero}`], ["less", `Clearly less than ${zero}`], ["close", `Too close to ${zero} to separate`]] as const;
  return said
    .flatMap(([side, words]) => {
      const names = known.filter((one) => one.side === side).map(({ name }) => name);
      return names.length ? [`${words}: ${listed(names)}.`] : [];
    })
    .join(" ");
}

/** From how far off its usual race a part of the lap is worth a word, in seconds. */
const WORTH = 0.1;

/** What a team lost or gained in one qualifying session, and in which part of the lap that was unlike its usual race. */
export function partsFinding(gaps: Record<Share, Gaps>, team: string, zero: string, round: string, place: string): string {
  const here = SHARES.flatMap((share) => {
    const gap = gaps[share].by_round[round];
    return gap === undefined ? [] : [{ share, gap, off: gaps[share].middle && gap - gaps[share].middle.median }];
  });
  if (!here.length) return `${place}: no clear speed trace of ${team} and ${zero}.`;
  const total = here.reduce((sum, { gap }) => sum + gap, 0);
  const size = Math.abs(total).toFixed(2);
  const lap = `${place}: in Q1 ${team} was ${size === "0.00" ? `level with ${zero}` : `${size}\u00a0s ${total < 0 ? "faster" : "slower"} than ${zero}`}.`;
  if (here.every(({ off }) => off === null)) return lap;
  const unlike = here
    .filter(({ off }) => off !== null && Math.abs(off) >= WORTH)
    .sort((a, b) => Math.abs(b.off!) - Math.abs(a.off!))
    .slice(0, 2);
  if (!unlike.length) return `${lap} Every part of the lap was within ${WORTH}\u00a0s of usual.`;
  const said = unlike.map(({ share, off }) => `${Math.abs(off!).toFixed(2)}\u00a0s ${off! < 0 ? "better" : "worse"} ${WHERE[share]}`);
  return `${lap} Compared with usual it was ${listed(said)}.`;
}

/** The rows of a track. The first four add up to the lap, the last two overlap with them. */
export const SHAPE = [
  ["slow", "Slow corners", "time in slow corners"],
  ["medium", "Medium corners", "time in medium corners"],
  ["fast", "Fast corners", "time in fast corners"],
  ["straights", "Straights", "time on straights"],
  ["braking", "Braking", "braking"],
  ["full_throttle", "Full throttle", "full throttle"],
] as const satisfies readonly (readonly [key: keyof Track, name: string, said: string])[];

/** Every measured track of the season, by round. */
export const tracksOf = (season: SeasonPage): Record<string, Track> =>
  Object.fromEntries(season.races.flatMap(({ round, track }) => (track ? [[String(round), track]] : [])));

/** "the most", "the second least"; nothing for a track outside the three at either end, or level with another. */
function rank(own: number, all: readonly number[]): { at: number; words: string } | undefined {
  const [above, below] = [all.filter((one) => one > own).length, all.filter((one) => one < own).length];
  const at = Math.min(above, below);
  if (at > 2 || above + below < all.length - 1) return undefined;
  return { at, words: `the ${at ? `${ordinal(at + 1)} ` : ""}${above < below ? "most" : "least"}` };
}

/** How many corners of which kind a track has, and what it has more or less of than the others. */
export function trackFinding(season: SeasonPage, round: string, place: string): string {
  const tracks = tracksOf(season);
  const own = tracks[round];
  if (!own) {
    const wet = season.races.some((one) => String(one.round) === round && one.wet_qualifying);
    return `${place}: ${wet ? "qualifying was wet, and a wet lap does not show what the track is made of" : "no corner map yet, and without one a corner taken flat out counts as straight"}.`;
  }
  const kinds = CORNERS.filter((kind) => own.corners[kind]).map((kind) => `${own.corners[kind]} ${kind}`);
  const count = CORNERS.reduce((sum, kind) => sum + (own.corners[kind] ?? 0), 0);
  const all = Object.values(tracks);
  const lap = `${place}: ${count} corners (${listed(kinds)}). Cars reach ${own.top_speed}\u00a0km/h.`;
  if (all.length < PART.enough) return lap;
  const unusual = SHAPE.flatMap(([key, , said]) => {
    const end = rank(own[key], all.map((one) => one[key]));
    return end ? [{ at: end.at, words: `${end.words} ${said}` }] : [];
  })
    .sort((a, b) => a.at - b.at)
    .slice(0, 2);
  return `${lap} ${unusual.length ? `Of ${all.length} tracks it has ${listed(unusual.map(({ words }) => words))}.` : "No part of the lap stands out among the others."}`;
}

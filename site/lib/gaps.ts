import type { SeasonPage, TeamPace } from "./schema.ts";
import { listed } from "./findings.ts";
import { against, COUNT, isClear, level, record, starts, teamOrder, type Range, type Read } from "./teams.ts";

// How much slower a car was than one team, race by race: the fastest team in that measure until the reader picks another.

export const CORNERS = ["slow", "medium", "fast"] as const;
export type Kind = (typeof CORNERS)[number];

export const speed: Read = (team) => ({ by_round: team.top_speed, middle: team.top_speed_middle });
export const corner =
  (kind: Kind): Read =>
  (team) =>
    team.corners[kind];

/** One sentence for a measure: who was the fastest, how the others compare with `zero`, or how one of them does. */
export function gapFinding(season: SeasonPage, read: Read, say: (gap: number) => string, zero: TeamPace, about?: string): string {
  const to = (team: TeamPace): Range | null => against(read(team), read(zero)).middle;
  const own = season.team_pace.find((team) => team.team === about);
  if (!to(own ?? zero)) {
    const short = own && !read(own).middle ? own : zero;
    return `Too early to compare: ${starts(season, read, short.team, Object.keys(read(short).by_round).length)}.`;
  }
  if (own && own !== zero) {
    const middle = to(own)!;
    if (!isClear(middle)) {
      const { faster, races } = record(Object.values(against(read(own), read(zero)).by_round))!;
      return `${own.team} was faster than ${zero.team} in ${faster} of ${races} races: too close to separate.`;
    }
    return `${own.team} was typically ${say(Math.abs(middle.median))} ${middle.median < 0 ? "faster" : "slower"} than ${zero.team}.`;
  }
  const order = teamOrder(season, read);
  const side = (fits: (middle: Range) => boolean) =>
    order.filter((team) => team !== zero && to(team) && fits(to(team)!)).map((team) => team.team);
  const faster = side((middle) => isClear(middle) && middle.median < 0);
  const close = side((middle) => !isClear(middle));
  const slower = side((middle) => isClear(middle) && middle.median > 0);
  return [
    faster.length ? `Clearly faster than ${zero.team}: ${listed(faster)}.` : zero === order[0] && `${zero.team} was the fastest.`,
    close.length && `Too close to ${zero.team} to separate: ${listed(close)}.`,
    slower.length && `${slower.length === 1 ? `${slower[0]} was` : `The other ${slower.length} were`} clearly slower.`,
  ]
    .filter(Boolean)
    .join(" ");
}

/**
 * How far apart the field is, for a measure in which most teams are level: calling some of them slower and others not would
 * read as an order that is not there. A last team more than twice as far off as the one before it is named.
 */
export function spreadFinding(season: SeasonPage, read: Read, say: (gap: number) => string): string {
  const [top, ...others] = teamOrder(season, read).flatMap((team, _, [first]) => {
    const { middle } = against(read(team), read(first!));
    return middle ? [{ team: team.team, gap: middle.median }] : [];
  });
  if (!top || !others.length) return "Too early to compare: that starts at race 6.";
  const [next, last] = [others.at(-2), others.at(-1)!];
  if (!next || last.gap <= 2 * next.gap) return `${top.team} was the fastest. All others were typically within ${say(last.gap)} of it.`;
  const rest = others.length - 1;
  return `${top.team} was the fastest. ${rest === 1 ? `${next.team} was` : `The next ${COUNT[rest] ?? rest} were`} typically within ${say(next.gap)} of it, ${last.team} ${say(last.gap)} slower.`;
}

/** The teams with the best value of one race. Two can share it. */
function best(season: SeasonPage, read: Read, round: string): string[] {
  const there = season.team_pace.flatMap((team) => (round in read(team).by_round ? [{ team: team.team, gap: read(team).by_round[round]! }] : []));
  const least = Math.min(...there.map(({ gap }) => gap));
  return there.filter(({ gap }) => gap === least).map(({ team }) => team);
}

/** One race in a measure: who was the fastest, and how each followed team did against `zero` and against its own usual race. */
export function raceFinding(
  season: SeasonPage,
  read: Read,
  say: (gap: number) => string,
  zero: TeamPace,
  round: string,
  place: string,
  followed: readonly string[],
): string {
  const top = best(season, read, round);
  if (!top.length) return `${place}: nothing fair to compare.`;
  const size = (gap: number) => say(Math.abs(gap));
  const teams = followed.map((name) => {
    const { by_round, middle } = against(read(season.team_pace.find((team) => team.team === name)!), read(zero));
    const gap = by_round[round];
    if (gap === undefined) return `${name} and ${zero.team} have nothing fair to compare.`;
    const off = middle && gap - middle.median;
    const usual = off === null ? "" : parseFloat(size(off)) ? `, ${size(off)} ${off < 0 ? "better" : "worse"} than usual` : ", as usual";
    return `${name} was ${parseFloat(size(gap)) ? `${size(gap)} ${gap < 0 ? "faster" : "slower"} than` : "level with"} ${zero.team}${usual}.`;
  });
  return `${place}: ${listed(top)} ${top.length > 1 ? "were" : "was"} the fastest. ${teams.join(" ")}`;
}

/** The fastest team of one race in each kind of corner, and the kinds the track has no value for. */
export function cornersOfRace(season: SeasonPage, round: string, place: string): string {
  const kinds = CORNERS.flatMap((kind) => {
    const top = best(season, corner(kind), round);
    return top.length ? [{ kind, top: listed(top), verb: top.length > 1 ? "were" : "was" }] : [];
  });
  if (!kinds.length) return `${place}: no clear speed trace.`;
  const tops = [...new Map(kinds.map(({ top, verb }) => [top, verb]))];
  const none = CORNERS.filter((kind) => !kinds.some((one) => one.kind === kind));
  return `${place}: ${listed(
    tops.map(([top, verb], index) => {
      const own = listed(kinds.filter((one) => one.top === top).map(({ kind }) => kind));
      return index ? `${top} in ${own} ones` : `${top} ${verb} the fastest in ${own} corners`;
    }),
  )}.${none.length ? ` No ${none.join(" or ")} corner was measured there.` : ""}`;
}

/** How much slower a team was than the fastest one in each kind of corner. */
export const cornerGaps = (season: SeasonPage, own: TeamPace) =>
  CORNERS.map((kind) => {
    const top = teamOrder(season, corner(kind))[0]!;
    return { kind, top, ...against(corner(kind)(own), corner(kind)(top)) };
  });

/** In which kinds of corner a team was the fastest or too close to it to separate, and how far off it was in the others. */
export function cornerFinding(season: SeasonPage, own: TeamPace): string {
  const known = cornerGaps(season, own).flatMap(({ kind, middle }) => {
    return middle ? [{ kind, middle, at: level(season, corner(kind)).indexOf(own) }] : [];
  });
  if (known.length === 0) return "Too early to compare: that starts at race 6.";
  type Known = (typeof known)[number];
  const parts: [words: string, fits: (one: Known) => boolean, write: (one: Known) => string][] = [
    ["the fastest", (one) => one.at === 0, (one) => one.kind],
    ["too close to the fastest to separate", (one) => one.at > 0, (one) => one.kind],
    ["off the fastest", (one) => one.at < 0, (one) => `${one.kind} (${one.middle.median.toFixed(1)}%)`],
  ];
  const said = parts
    .map(([words, fits, write]) => ({ words, kinds: known.filter(fits).map(write) }))
    .filter((part) => part.kinds.length > 0)
    .map(({ words, kinds }, index) => `${words} in ${listed(kinds)} ${index ? "ones" : "corners"}`);
  const early = CORNERS.filter((name) => !known.some((one) => one.kind === name));
  return `${own.team} was ${listed(said)}.${early.length ? ` Too early to say for ${listed(early)} ones.` : ""}`;
}

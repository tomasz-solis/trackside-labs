import type { DriversPage, SeasonPage } from "./schema.ts";
import { listed } from "./findings.ts";
import { CORNERS } from "./gaps.ts";
import { against, isClear, middleOf, pace, qualifying, teamOrder, type Gaps, type Range } from "./teams.ts";

// Any two drivers, race by race. Every gap is first minus second in seconds: minus means the first was faster.

/** Where a lap is won or lost: three kinds of corner, and all the rest. */
export const SHARES = [...CORNERS, "straights"] as const;
export type Share = (typeof SHARES)[number];

/** What a driver does with both feet, in percent of the lap. */
export const PEDALS = ["full_throttle", "braking"] as const;
export type Pedal = (typeof PEDALS)[number];

/** Races before a typical gap is given: the rule of `_middle` in src/pipeline/site_data.py. */
const ENOUGH = 6;
/** Four parts of a lap are four chances to be wrong, so each gets a quarter of the usual one. That takes eight races. */
export const PART = { enough: 8, tail: 0.025 / SHARES.length };
const PARTS = ["Q3", "Q2", "Q1"] as const;

export type Versus = {
  first: string;
  second: string;
  /** In their last race in different cars, if there is one. */
  teams: readonly [first: string, second: string];
  /** The races compared. */
  rounds: readonly number[];
  /** How many of those they drove for the same team, and how many races in different cars are left out. */
  together: number;
  left: number;
  qualifying: Gaps;
  race: Gaps;
  /** The qualifying gap in four parts, from the same two laps. */
  shares: Readonly<Record<Share, Gaps>>;
  /** From the same two laps. Minus: the first driver had more of it. `own` holds what each of them had. */
  pedals: Readonly<Record<Pedal, Gaps & { own: Readonly<Record<string, readonly [first: number, second: number]>> }>>;
};

const seatsOf = (page: DriversPage, driver: string) =>
  new Map(page.seats.filter((seat) => seat.driver === driver).flatMap(({ team, rounds }) => rounds.map((round) => [round, team] as const)));

function gapsIn(rounds: readonly number[], read: (round: string) => number | null | undefined, { enough, tail } = { enough: ENOUGH, tail: 0.025 }): Gaps {
  const by_round = Object.fromEntries(
    rounds.flatMap((round) => {
      const gap = read(String(round));
      return gap === null || gap === undefined ? [] : [[round, Number(gap.toFixed(3))]];
    }),
  );
  const values = Object.values(by_round);
  return { by_round, middle: values.length < enough ? null : middleOf(values, tail) };
}

const minus = (own?: number | null, other?: number | null) => (own == null || other == null ? null : own - other);

/**
 * Two drivers in the races both drove. If they mostly shared a car, only those races count. `team` keeps to the races both
 * drove for that team, for its own page.
 */
export function versus(page: DriversPage, first: string, second: string, team?: string): Versus {
  const [own, other] = [seatsOf(page, first), seatsOf(page, second)];
  const both = [...own.keys()].filter((round) => other.has(round)).sort((a, b) => a - b);
  const mates = both.filter((round) => own.get(round) === other.get(round) && (!team || own.get(round) === team));
  const rounds = team || mates.length * 2 >= both.length ? mates : both;
  /** Their laps in the last part of qualifying both drove. */
  const laps = (round: string) => {
    const parts = page.qualifying[round] ?? {};
    const part = PARTS.map((name) => parts[name]).find((laps) => laps?.[first] && laps[second]);
    return [part?.[first], part?.[second]] as const;
  };
  const share = (name: Share | "gap") =>
    gapsIn(rounds, (round) => minus(...(laps(round).map((lap) => lap?.[name]) as [number?, number?])), name === "gap" ? undefined : PART);
  const pedal = (name: Pedal) => {
    const own = Object.fromEntries(
      rounds.flatMap((round) => {
        const [one, two] = laps(String(round)).map((lap) => lap?.[name]);
        return one == null || two == null ? [] : [[round, [one, two] as const]];
      }),
    );
    return { own, ...gapsIn(rounds, (round) => own[round] && own[round][1] - own[round][0], PART) };
  };
  const last = rounds.findLast((round) => own.get(round) !== other.get(round)) ?? rounds.at(-1) ?? -1;
  return {
    first,
    second,
    teams: [own.get(last) ?? "", other.get(last) ?? ""],
    rounds,
    together: mates.length,
    left: both.length - rounds.length,
    qualifying: share("gap"),
    race: gapsIn(rounds, (round) => page.race[`${first}-${second}`]?.[round] ?? minus(0, page.race[`${second}-${first}`]?.[round])),
    shares: Object.fromEntries(SHARES.map((name) => [name, share(name)])) as Versus["shares"],
    pedals: Object.fromEntries(PEDALS.map((name) => [name, pedal(name)])) as Versus["pedals"],
  };
}

/** Every team with its drivers, from the fastest team. A driver stands with the team of their last race. */
export function lineups(season: SeasonPage, page: DriversPage): { team: string; drivers: string[] }[] {
  const races = new Map<string, number>();
  const home = new Map<string, { team: string; last: number }>();
  for (const { driver, team, rounds } of page.seats) {
    const last = Math.max(...rounds);
    races.set(driver, (races.get(driver) ?? 0) + rounds.length);
    if (last > (home.get(driver)?.last ?? 0)) home.set(driver, { team, last });
  }
  return teamOrder(season).map(({ team }) => ({
    team,
    drivers: [...races.keys()]
      .filter((driver) => home.get(driver)!.team === team)
      .sort((a, b) => races.get(b)! - races.get(a)! || a.localeCompare(b)),
  }));
}

/** Who a driver shared a car with most often. */
export function mateOf(page: DriversPage, driver: string): string | undefined {
  const own = seatsOf(page, driver);
  const shared = new Map<string, number>();
  for (const seat of page.seats) {
    if (seat.driver === driver) continue;
    const races = seat.rounds.filter((round) => own.get(round) === seat.team).length;
    if (races) shared.set(seat.driver, (shared.get(seat.driver) ?? 0) + races);
  }
  return [...shared].sort((a, b) => b[1] - a[1])[0]?.[0];
}

const seconds = (middle: Range) => `${Math.abs(middle.median).toFixed(2)}\u00a0s`;
/** The same parts inside a sentence. */
export const WHERE = { slow: "in slow corners", medium: "in medium corners", fast: "in fast corners", straights: "on the straights" };

/** Two names and the gap between them in each part of the lap. */
type Shared = Pick<Versus, "first" | "second" | "shares">;

/** Where each of the two gains, in the parts of the lap where that is clear. */
export function shareFinding({ first, second, shares }: Shared, names: Readonly<Record<string, string>>): string {
  const known = SHARES.flatMap((name) => (shares[name].middle ? [{ name, middle: shares[name].middle }] : []));
  if (known.length === 0) return `Too early to say: that takes ${PART.enough} weekends with a clear speed trace from both.`;
  const clear = known.filter(({ middle }) => isClear(middle)).sort((a, b) => Math.abs(b.middle.median) - Math.abs(a.middle.median));
  if (clear.length === 0) return "Too close to call in every part of the lap.";
  const winner = ({ middle }: (typeof clear)[number]) => (middle.median < 0 ? first : second);
  const sentences = [...new Set(clear.map(winner))].map((driver) => {
    const gains = clear.filter((one) => winner(one) === driver).map(({ name, middle }) => `${seconds(middle)} ${WHERE[name]}`);
    return `${names[driver] ?? driver} typically gained ${listed(gains)}.`;
  });
  const close = known.filter((one) => !clear.includes(one)).map(({ name }) => WHERE[name]);
  if (close.length) sentences.push(`Too close to call ${listed(close)}.`);
  return sentences.join(" ");
}

/** Where each of the two gained in one qualifying session. */
export function shareOfRace({ first, second, shares }: Shared, names: Readonly<Record<string, string>>, round: string, place: string): string {
  const here = SHARES.flatMap((name) => (round in shares[name].by_round ? [{ name, gap: shares[name].by_round[round]! }] : []));
  if (!here.length) return `${place}: no clear speed trace from both.`;
  const gains = [first, second].flatMap((driver) => {
    const own = here.filter(({ gap }) => Math.abs(gap) >= 0.005 && gap < 0 === (driver === first)).sort((a, b) => Math.abs(b.gap) - Math.abs(a.gap));
    return own.length ? [`${names[driver] ?? driver} gained ${listed(own.map(({ name, gap }) => `${Math.abs(gap).toFixed(2)}\u00a0s ${WHERE[name]}`))}`] : [];
  });
  return `${place}: ${gains.length ? gains.join("; ") : "level in every part of the lap"}.`;
}

/** Who typically has more full throttle and who brakes more, where that is clear. */
export function pedalFinding({ first, second, pedals }: Pick<Versus, "first" | "second" | "pedals">, names: Readonly<Record<string, string>>): string {
  const known = PEDALS.flatMap((name) => (pedals[name].middle ? [{ name, middle: pedals[name].middle }] : []));
  if (known.length === 0) return `Too early to say: that takes ${PART.enough} weekends with a clear signal from both.`;
  const said = known.filter(({ middle }) => isClear(middle)).map(({ name, middle }) => {
    const driver = middle.median < 0 ? first : second;
    const more = `for ${Math.abs(middle.median).toFixed(1)}% more of the lap`;
    return `${names[driver] ?? driver} ${name === "braking" ? "typically brakes" : "is typically at full throttle"} ${more}.`;
  });
  const close = known.filter(({ middle }) => !isClear(middle)).map(({ name }) => (name === "braking" ? "braking" : "full throttle"));
  if (close.length) said.push(`Too close to call: ${listed(close)}.`);
  return said.join(" ");
}

/** What both did with their feet on their best laps of one qualifying session. */
export function pedalsOfRace({ first, second, pedals }: Pick<Versus, "first" | "second" | "pedals">, names: Readonly<Record<string, string>>, round: string, place: string): string {
  const [full, brake] = PEDALS.map((name) => pedals[name].own[round]?.map((value) => `${value.toFixed(1)}%`));
  const [one, two] = [first, second].map((driver) => names[driver] ?? driver);
  if (!full && !brake) return `${place}: data not available.`;
  const throttle = full ? `${one} was at full throttle for ${full[0]} of the lap, ${two} for ${full[1]}.` : "Full throttle: data not available.";
  return `${place}: ${throttle} ${brake ? `${one} braked for ${brake[0]}, ${two} for ${brake[1]}.` : "Braking: data not available."}`;
}

/**
 * Which car was faster, for drivers who did not share one: their gap holds that too. No seconds here: a team's pace comes
 * from other laps than the gap of two drivers, so taking one from the other would not leave the driver.
 */
export function carsFinding(season: SeasonPage, { teams, rounds, together }: Versus): string | undefined {
  if (together === rounds.length) return undefined;
  const [own, other] = teams.map((name) => season.team_pace.find((team) => team.team === name));
  const days = new Map<string, string[]>();
  for (const [read, when] of [[qualifying, "in qualifying"], [pace, "in the race"]] as const) {
    const middle = own && other && against(read(own), read(other)).middle;
    if (!middle) continue;
    const what = isClear(middle) ? `The ${teams[middle.median < 0 ? 0 : 1]} was the faster car` : "The two cars were too close to separate";
    days.set(what, [...(days.get(what) ?? []), when]);
  }
  return [
    `Different cars${together ? ` in ${rounds.length - together} of ${rounds.length} races` : ""}, so the gap is car and driver together.`,
    ...[...days].map(([what, when]) => `${what} ${listed(when)}.`),
  ].join(" ");
}

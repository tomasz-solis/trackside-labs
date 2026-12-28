import { outcome, signed } from "./chart.ts";
import type { Car, RacePage, Split } from "./schema.ts";

/** What the race charts need from a page. Everything here is sent to the browser. */
export type Race = Pick<RacePage, "cars" | "laps" | "neutral_laps" | "place" | "year">;

/** Two drivers and the car both are measured against, by driver code. */
export type Picks = { benchmark: string; first: string; second: string };
export type Slot = keyof Picks;

export function raceOf({ cars, laps, neutral_laps, place, year }: RacePage): Race {
  return { cars, laps, neutral_laps, place, year };
}

/** Has a line to draw, which takes two laps. */
const ran = (car: Car) => car.position === 1 || (car.gaps ?? []).filter((gap) => gap !== null).length > 1;
/** Reached the flag, lapped or not. */
export const classified = (car: Car) => car.finish === "finished" || car.finish === "lapped";

/** Drivers a slot can hold. A benchmark must have reached the flag. */
export function choices(race: Race, slot: Slot): Car[] {
  return race.cars.filter((car) => ran(car) && (slot !== "benchmark" || classified(car)));
}

/** The first three home, or `about` and second place. Undefined when the timing cannot carry a comparison. */
export function firstPicks(race: Race, about?: string): Picks | undefined {
  const [benchmark, first, second] = choices(race, "benchmark").map((car) => car.driver);
  if (!benchmark || !first || !second) return undefined;
  const shown = about !== benchmark && choices(race, "first").some((car) => car.driver === about);
  return about && shown && about !== first ? { benchmark, first: about, second: first } : { benchmark, first, second };
}

/** Put a name in a slot. If it already holds another one, the two swap. */
export function swap(picks: Picks, slot: Slot, name: string): Picks {
  const holds = (Object.keys(picks) as Slot[]).find((other) => picks[other] === name);
  return { ...picks, ...(holds && { [holds]: picks[slot] }), [slot]: name };
}

/** Put a driver in a slot. If they already hold another one, the two swap; a retired car never becomes the benchmark. */
export function choose(race: Race, picks: Picks, slot: Slot, driver: string): Picks {
  const next = swap(picks, slot, driver);
  const allowed = choices(race, "benchmark").map((car) => car.driver);
  if (allowed.includes(next.benchmark)) return next;
  const free = allowed.find((code) => code !== next.first && code !== next.second);
  return free ? { ...next, benchmark: free } : picks;
}

/** Seconds behind the benchmark at the end of each lap; minus is ahead. */
export function gapsTo(car: Car, benchmark: Car, laps: number): (number | null)[] {
  const line = (one: Car) => (one.position === 1 ? Array<number>(laps).fill(0) : (one.gaps ?? []));
  const other = line(benchmark);
  return line(car).map((gap, index) => {
    const against = other[index] ?? null;
    return gap === null || against === null ? null : gap - against;
  });
}

/**
 * The gap to any benchmark in three parts, by the rule of `race_account.py`: laps next to a safety
 * car or with a stop by either car are "stops", the first lap is "opening", the rest is "racing".
 * Undefined unless both cars have a split against the winner.
 */
export function splitTo(car: Car, benchmark: Car, laps: number): Split | undefined {
  if (car === benchmark || ![car, benchmark].every((one) => one.position === 1 || one.split)) return undefined;
  if (benchmark.position === 1) return car.split ?? undefined;
  const slow = new Set(
    [car, benchmark].flatMap((one) => [
      ...one.neutral_laps.flatMap((lap) => [lap - 1, lap, lap + 1]),
      ...one.pit_laps.flatMap((lap) => [lap, lap + 1]),
    ]),
  );
  const split = { opening: 0, stops: 0, racing: 0, added: (car.split?.added ?? 0) - (benchmark.split?.added ?? 0) };
  let before = 0;
  gapsTo(car, benchmark, laps).forEach((gap, index) => {
    if (gap === null) return;
    const lap = index + 1;
    split[lap === 1 ? "opening" : slow.has(lap) ? "stops" : "racing"] += gap - before;
    before = gap;
  });
  return split;
}

/** "9.6 s ahead" of the benchmark on one lap. */
export function gapInWords(gap: number | null | undefined): string {
  if (gap === null || gap === undefined) return "no time";
  const size = Math.abs(gap).toFixed(1);
  return size === "0.0" ? "level" : `${size} s ${gap < 0 ? "ahead" : "behind"}`;
}

const official = (car: Car) => (car.position === 1 ? 0 : car.gap);

/** The final gap in seconds, from the official result, or from the line when both were lapped. */
export function finalGap(car: Car, benchmark: Car, laps: number): number | undefined {
  const [own, other] = [official(car), official(benchmark)];
  if (own !== null && other !== null) return own - other;
  const together = car.finish === "lapped" && benchmark.finish === "lapped";
  if (!together || car.laps_completed !== benchmark.laps_completed) return undefined;
  return gapsTo(car, benchmark, laps)[car.laps_completed - 1] ?? undefined;
}

/** The official gap is missing, or does not match the laps. */
export const NOT_SHOWN = "Not shown";

/** How a car ended against the benchmark: seconds, laps, or why there is neither. */
export function resultTo(car: Car, benchmark: Car, laps: number): string {
  if (car === benchmark) return car.position === 1 ? "Winner" : "Benchmark";
  if (!classified(car)) return outcome(car);
  const gap = finalGap(car, benchmark, laps);
  if (gap !== undefined) return signed(gap);
  const down = benchmark.laps_completed - car.laps_completed;
  if (down === 0) return NOT_SHOWN;
  return `${down > 0 ? "+" : "−"}${Math.abs(down)} ${Math.abs(down) === 1 ? "lap" : "laps"}`;
}

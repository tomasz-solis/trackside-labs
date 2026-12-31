import type { Car, TyreSet } from "./schema.ts";

export type Bounds = { low: number; high: number };

/** Where a value sits between two bounds, as a CSS percentage. */
export function percent(value: number, { low, high }: Bounds): string {
  return `${(((value - low) / (high - low)) * 100).toFixed(2)}%`;
}

export const seconds = (value: number): string => Math.abs(value).toFixed(1);

/** "+4.3" for time lost, "−5.4" for time gained. */
export const signed = (value: number): string => sign(value, 1);

/** The same for lap pace, where hundredths matter: "+0.24". */
export const signedPace = (value: number): string => sign(value, 2);

function sign(value: number, digits: number): string {
  const text = Math.abs(value).toFixed(digits);
  return Number(text) === 0 ? text : `${value < 0 ? "−" : "+"}${text}`;
}

/** Bounds around every value and zero, with air: at least `air`, and `share` of the range. */
export function around(values: readonly number[], air = 3, share = 0): Bounds {
  const [low, high] = [Math.min(0, ...values), Math.max(0, ...values)];
  const room = Math.max(air, (high - low) * share);
  return { low: low - room, high: high + room };
}

/** Round numbers inside the bounds, at most `steps` steps apart. */
export function ticks({ low, high }: Bounds, steps = 7): number[] {
  const step = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100].find((size) => (high - low) / size <= steps) ?? 200;
  const marks = [];
  // The tiny margin keeps 0.3 on an axis that ends at 0.3.
  for (let mark = Math.ceil(low / step - 1e-9); mark * step <= high + 1e-9; mark++) marks.push(Number((mark * step).toFixed(1)) || 0);
  return marks;
}

/** "Sunday 14 March" and "15:00" from a session's start, in UTC unless a place is named. */
export const dayOf = (start: string, timeZone = "UTC"): string =>
  new Date(start).toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long", timeZone }).replace(",", "");
export const timeOf = (start: string, timeZone = "UTC"): string =>
  new Date(start).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", timeZone });

/** Move labels apart, keeping their order, so none sits closer than `room`. */
export function spread(positions: readonly number[], room: number, end: number): number[] {
  const placed: number[] = [];
  for (const position of positions) {
    placed.push(Math.max(position, (placed.at(-1) ?? -Infinity) + room));
  }
  for (let index = placed.length - 1, limit = end; index >= 0; index--, limit -= room) {
    placed[index] = Math.min(placed[index]!, limit);
  }
  return placed;
}

/** Split a line at laps without a time. A gap in the data stays a gap in the chart. */
export function segments(gaps: readonly (number | null)[]): [lap: number, gap: number][][] {
  const parts: [number, number][][] = [[]];
  gaps.forEach((gap, index) => {
    if (gap === null) parts.push([]);
    else parts.at(-1)!.push([index + 1, gap]);
  });
  return parts.filter((part) => part.length > 0);
}

/** The set a car left the pits on after stopping on this lap. */
export function tyreAfter(car: Car, lap: number): TyreSet | undefined {
  return car.tyres.find((set) => set.from_lap === lap + 1);
}

/** Why a car has no finish, as the official result words it. */
export function outcome(car: Car): string {
  if (car.finish === "not_started") return "Did not start";
  if (car.finish === "disqualified") return "Disqualified";
  return `Out, ${car.laps_completed} ${car.laps_completed === 1 ? "lap" : "laps"}`;
}

/** Bars that each start where the last one ended. */
export function running(parts: readonly number[]): [from: number, to: number][] {
  let total = 0;
  return parts.map((part) => [total, (total += part)]);
}

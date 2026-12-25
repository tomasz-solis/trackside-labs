import { seconds } from "./chart.ts";
import { classified } from "./compare.ts";
import type { Car, RacePage } from "./schema.ts";

/** The words a race page opens with, and the driver they are about, who starts as driver 1. */
export type Story = { headline: string; lead: string; about?: string };

const ORDINALS = ["", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"];
export const ordinal = (place: number) => {
  const suffix = place % 100 > 10 && place % 100 < 14 ? "th" : (["th", "st", "nd", "rd"][place % 10] ?? "th");
  return ORDINALS[place] ?? `${place}${suffix}`;
};
const times = (count: number) => ["did not stop", "stopped once", "stopped twice"][count] ?? `stopped ${count} times`;

/** Stops, only when each one fitted new tyres: a red flag or a drive-through would make the count misleading. */
function stops(car: Car, winner: Car, page: RacePage): string {
  const clear = (one: Car) => one.pit_laps.length === one.tyres.length - 1;
  if (page.red_flag || !clear(car) || !clear(winner)) return "";
  const [own, other] = [car.pit_laps.length, winner.pit_laps.length];
  return own === other ? ` Both ${times(own)}.` : ` ${car.name} ${times(own)}, ${winner.name} ${times(other)}.`;
}

/**
 * One finding by fixed rule. A favourite off the podium is the story, since the forecast is ours to
 * answer for. Otherwise it is how the race was won, and what our favourite did.
 */
export function story(page: RacePage): Story {
  const winner = page.cars.find((car) => car.position === 1)!;
  const second = page.cars.find((car) => car.position === 2);
  const rows = page.forecasts.find((item) => item.session === "R" && item.after === "Q")?.rows ?? [];
  const favourite = page.cars.find((car) => car.driver === rows[0]?.driver);
  const margin = second?.gap ? `${seconds(second.gap)}\u00a0s` : "";

  if (favourite && (favourite.position > 3 || !classified(favourite))) {
    // The first of our order is not always the one with the best odds; then the odds would confuse.
    const odds = rows[0]!.win;
    const best = odds !== null && rows.every((row) => (row.win ?? 0) <= odds);
    return {
      headline: `The favourite ${classified(favourite) ? `finished ${ordinal(favourite.position)}` : "did not finish"}`,
      lead:
        (best
          ? `We gave ${favourite.name} a ${Math.round(odds)}% chance of winning in ${page.place}.`
          : `We had ${favourite.name} first in ${page.place}.`) +
        ` ${winner.name} won from ${winner.grid ? ordinal(winner.grid) : "the pit lane"}` +
        (second && margin ? `, ${margin} ahead of ${second.name}.` : "."),
      about: favourite.driver,
    };
  }
  const forecast =
    favourite === undefined
      ? ""
      : favourite === winner
        ? ` Our favourite, ${favourite.name}, won.`
        : ` Our favourite, ${favourite.name}, finished ${ordinal(favourite.position)}.`;
  return {
    headline: `${winner.name} won ${page.place}${margin && ` by ${margin}`}`,
    lead: `${second?.line ?? ""}${second ? stops(second, winner, page) : ""}${forecast}`.trim(),
  };
}

import { dayOf, seconds, timeOf } from "./chart.ts";
import { classified } from "./compare.ts";
import { listed } from "./findings.ts";
import type { Car, Forecast, RacePage, SeasonPage, SeasonRace } from "./schema.ts";

/** The words a race page opens with, and the driver they are about, who starts as driver 1. */
export type Story = { headline: string; lead: string; about?: string };

const ORDINALS = ["", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"];
export const ordinal = (place: number) => {
  const suffix = place % 100 > 10 && place % 100 < 14 ? "th" : (["th", "st", "nd", "rd"][place % 10] ?? "th");
  return ORDINALS[place] ?? `${place}${suffix}`;
};
/** A place inside a sentence: "in the Netherlands". */
export const within = (place: string) => (/^(Netherlands|United)/.test(place) ? `the ${place}` : place);
const from = (car: Car) => (car.grid === null ? "the pit lane" : car.grid === 1 ? "pole" : ordinal(car.grid));
const times = (count: number) => ["did not stop", "stopped once", "stopped twice"][count] ?? `stopped ${count} times`;

/** Stops, only when each one fitted new tyres: a red flag or a drive-through would make the count misleading. */
function stops(car: Car, winner: Car, page: RacePage): string {
  const clear = (one: Car) => one.pit_laps.length === one.tyres.length - 1;
  if (page.red_flag || !clear(car) || !clear(winner)) return "";
  const [own, other] = [car.pit_laps.length, winner.pit_laps.length];
  return own === other ? ` Both ${times(own)}.` : ` ${car.name} ${times(own)}, ${winner.name} ${times(other)}.`;
}

/** The last race prediction saved before the race. */
export const lastPrediction = (page: RacePage): Forecast | undefined =>
  page.forecasts.findLast((item) => item.session === "R");

const HOW = { not_started: "did not start", disqualified: "was disqualified", retired: "did not finish" };
const ended = (car: Car) =>
  car.finish === "finished" || car.finish === "lapped" ? `finished ${ordinal(car.position)}` : HOW[car.finish];

const LOST = { opening: "on the opening lap", stops: "on laps with a stop or a (virtual) safety car", racing: "over the racing laps" };
/** Where a car lost its time, when one part of the race stands out. */
const loss = ({ name, split, biggest_loss: part }: Car) =>
  split && part ? ` ${name} lost the most time ${LOST[part]}: ${seconds(split[part])}\u00a0s.` : "";

/** The words before there is a result: who is predicted to win, who comes next, and when it starts. */
function ahead(page: RacePage, names: Readonly<Record<string, string>>): Story {
  const [first, ...others] = (lastPrediction(page)?.rows ?? []).slice(0, 3).map(({ driver }) => names[driver] ?? driver);
  const start = page.sessions.R!;
  return {
    headline: first ? `${first} is the predicted winner in ${within(page.place)}` : `${page.place} is next`,
    lead: `${first ? `${listed(others)} are predicted second and third. ` : ""}The race starts on ${dayOf(start)} at ${timeOf(start)} UTC.`,
  };
}

/**
 * One finding by fixed rule. Before the race it is the predicted winner. After it, a favourite off the podium is the story, since a prediction has to answer
 * for its result. Otherwise it is how the race was won, and what the favourite did. `names` are for a race without cars yet.
 */
export function story(page: RacePage, names: Readonly<Record<string, string>> = {}): Story {
  if (!page.cars.length) return ahead(page, names);
  const winner = page.cars.find((car) => car.position === 1)!;
  const second = page.cars.find((car) => car.position === 2);
  const favourite = page.cars.find((car) => car.driver === lastPrediction(page)?.rows[0]?.driver);
  const margin = second?.gap ? `${seconds(second.gap)}\u00a0s` : "";

  if (favourite && (favourite.position > 3 || !classified(favourite))) {
    return {
      headline: `Favourite ${favourite.name} ${ended(favourite)}`,
      lead:
        `${favourite.name} was the predicted winner in ${within(page.place)}. ${winner.name} won from ${from(winner)}` +
        (second && margin ? `, ${margin} ahead of ${second.name}.` : ".") +
        loss(favourite),
      about: favourite.driver,
    };
  }
  const forecast =
    favourite === undefined
      ? ""
      : favourite === winner
        ? ` ${favourite.name} was the predicted winner.`
        : ` The predicted winner, ${favourite.name}, ${ended(favourite)}.`;
  return {
    headline: `${winner.name} won ${within(page.place)}${margin && ` by ${margin}`}`,
    lead: `${second?.line ?? ""}${second ? stops(second, winner, page) : ""}${forecast}`.trim(),
  };
}

const winners = ({ wins }: SeasonPage) => {
  const most = Math.max(0, ...Object.values(wins));
  return Object.keys(wins).filter((driver) => wins[driver] === most);
};

/** "Antonelli won 10 of 23 races", or everyone who shares the most wins. */
export function mostWins(season: SeasonPage): string {
  const { wins, names, races } = season;
  const tops = winners(season);
  if (!tops.length) return "";
  return `${listed(tops.map((driver) => names[driver] ?? driver))} won ${wins[tops[0]!]} of ${races.length} races${tops.length > 1 ? " each" : ""}`;
}

/** Who won the most races of a season, as a sentence. */
export function winsFinding(season: SeasonPage): string {
  const most = mostWins(season);
  const alone = winners(season).length === Object.keys(season.wins).length;
  return most && `${most}${alone ? "" : ", the most of any driver"}.`;
}

/** A finished race in one line: who won, and whether that was predicted. */
export function raceLine(race: SeasonRace, names: Readonly<Record<string, string>>): string {
  const called = (driver: string) => names[driver] ?? driver;
  const margin = race.margin ? ` by ${seconds(race.margin)}\u00a0s` : "";
  const won = race.winner && `${called(race.winner)} won${margin}${race.favourite_won ? ", as predicted" : ""}.`;
  const predicted = race.favourite ? !race.favourite_won && `Predicted winner: ${called(race.favourite)}.` : race.no_forecast_reason;
  return [won, predicted].filter(Boolean).join(" ");
}

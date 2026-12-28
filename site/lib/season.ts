import { seconds } from "./chart.ts";
import type { SeasonPage, Standing } from "./schema.ts";
import { mostWins, within } from "./story.ts";

export const points = (count: number) => `${count} ${count === 1 ? "point" : "points"}`;

/** Points after the last race. */
export const total = (one: Standing): number => Math.max(...Object.values(one.points));

function top([first, second]: readonly Standing[], called: (name: string) => string): string {
  if (!first || !second) return "";
  const lead = total(first) - total(second);
  return lead
    ? `${called(first.name)} has ${points(total(first))}, ${lead} more than ${called(second.name)}. `
    : `${called(first.name)} and ${called(second.name)} both have ${points(total(first))}. `;
}

/** The words the season review opens with: wins, points and predictions. */
export function seasonStory(season: SeasonPage): { headline: string; lead: string } {
  const { names, driver_points, team_points, favourites_won, favourites_named } = season;
  const predicted = favourites_named ? `The predicted winner won ${favourites_won} of ${favourites_named} races.` : "";
  return {
    headline: mostWins(season),
    lead: `${top(driver_points, (code) => names[code] ?? code)}${top(team_points, (team) => team)}${predicted}`.trim(),
  };
}

/** From which race on the leader led, and when the lead was largest. */
export function titleFinding({ races, names, driver_points }: SeasonPage): string {
  const [leader, ...others] = driver_points;
  if (!leader || !others.length) return "";
  const leads = races.map(({ round }) => leader.points[round]! - Math.max(...others.map((one) => one.points[round]!)));
  const from = leads.findLastIndex((lead) => lead <= 0) + 1;
  if (from === races.length) return "The first two are level on points.";
  const most = Math.max(...leads);
  const at = leads.lastIndexOf(most);
  const start = from ? within(races[from]!.place) : "the first race";
  const largest = at < races.length - 1 ? ` The lead was largest after ${within(races[at]!.place)}: ${points(most)}.` : "";
  return `${names[leader.name] ?? leader.name} led from ${start} on.${largest}`;
}

/** The smallest and the largest winning margin. */
export function marginFinding({ races, names }: SeasonPage): string {
  const measured = races.filter((race) => race.margin !== null).sort((a, b) => a.margin! - b.margin!);
  if (measured.length < 2) return "";
  const [least, most] = [measured[0]!, measured.at(-1)!].map(
    ({ place, winner, margin }) => `${place}, where ${names[winner!] ?? winner} won by ${seconds(margin!)}\u00a0s`,
  );
  return `The closest race was ${least}. The largest margin was in ${most}.`;
}

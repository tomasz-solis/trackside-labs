// One sentence above a chart: what it shows, for a reader who looks no further.

type Order = readonly { driver: string; position: number }[];

export const listed = (names: readonly string[]): string =>
  names.length < 2 ? (names[0] ?? "") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;

/** Pass only cars that reached the flag as the result. */
export function predictionFinding(predicted: Order, result: Order): string {
  const finished = new Map(result.map((row) => [row.driver, row.position]));
  const shared = predicted.filter((row) => finished.has(row.driver));
  const close = shared.filter((row) => Math.abs(row.position - finished.get(row.driver)!) <= 2);
  return `${close.length} of ${shared.length} finishers were within two places of the prediction.`;
}

/** Who gained the most places, or is `predicted` to. Pass only cars that reached the flag. */
export function gainFinding(from: Order, to: Order, names: Readonly<Record<string, string>>, predicted = false): string {
  const start = new Map(from.map((row) => [row.driver, row.position]));
  const gains = to.map((row) => ({ driver: row.driver, places: (start.get(row.driver) ?? row.position) - row.position }));
  const most = Math.max(0, ...gains.map((gain) => gain.places));
  if (predicted && most <= 1) return `Nobody is predicted to gain ${most ? "more than one" : "a"} place.`;
  if (most === 0) return "Nobody gained a place.";
  const best = gains.filter((gain) => gain.places === most).map((gain) => names[gain.driver] ?? gain.driver);
  return `${listed(best)} ${predicted ? `${best.length === 1 ? "is" : "are"} predicted to gain` : "gained"} the most: ${most} ${most === 1 ? "place" : "places"}.`;
}

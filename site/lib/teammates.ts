import { listed } from "./findings.ts";
import type { SeasonPage } from "./schema.ts";
import { isClear, teamOrder, type Range } from "./teams.ts";

/** One comparison of two teammates: in how many sessions each was faster, and the typical gap in words. */
export type Duel = { score: readonly [first: number, second: number]; gap: string };

function duel(gaps: Readonly<Record<string, number>>, middle: Range | null | undefined, names: readonly [string, string], unit: string): Duel {
  const values = Object.values(gaps);
  const score = [values.filter((gap) => gap < 0).length, values.filter((gap) => gap > 0).length] as const;
  if (!middle) return { score, gap: "Too early to say" };
  if (!isClear(middle)) return { score, gap: "Too close to call" };
  return { score, gap: `${names[middle.median < 0 ? 0 : 1]} by ${Math.abs(middle.median).toFixed(2)}\u00a0s${unit}` };
}

/** The two drivers of every team, from the fastest team. A team with more than two shows the pair with the most races. */
export function headToHead(season: SeasonPage) {
  const called = (code: string) => season.names[code] ?? code;
  return teamOrder(season).flatMap(({ team, pairs }) => {
    const pair = [...pairs].sort((a, b) => b.rounds.length - a.rounds.length)[0];
    if (!pair) return [];
    const names = [called(pair.first), called(pair.second)] as const;
    return [
      {
        team,
        names,
        qualifying: duel(pair.qualifying, pair.qualifying_middle, names, ""),
        race: duel(pair.race, pair.race_middle, names, " a lap"),
        left: pairs.filter((other) => other !== pair).map((other) => `${called(other.first)} and ${called(other.second)}`),
      },
    ];
  });
}

/** Who else shared a car, so that nobody looks forgotten. */
export function leftOut(rows: ReturnType<typeof headToHead>): string {
  const left = rows.flatMap((row) => row.left);
  return left.length ? ` Each team shows the pair with the most races together. Left out: ${listed(left)}.` : "";
}

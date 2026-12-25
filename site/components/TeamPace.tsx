import type { SeasonPage } from "../lib/schema.ts";
import { teamOrder } from "../lib/teams.ts";
import { TeamRows } from "./TeamRows.tsx";

/** Race pace of every team, one of them marked on its own page. */
export function TeamPace({ season, about }: { season: SeasonPage; about?: string }) {
  const last = season.races.findLast((race) => season.team_pace.some((team) => String(race.round) in team.by_round));
  const settled = season.team_pace.some((team) => team.median !== null);
  const teams = teamOrder(season);

  return (
    <>
      <TeamRows
        about={about}
        scale={{ low: 0, high: Math.max(...teams.flatMap((team) => Object.values(team.by_round))) + 0.2 }}
        unit={(tick) => `${tick} s`}
        rows={teams.map(({ team, by_round, median, low, high }) => ({
          team,
          values: Object.values(by_round),
          middle: median !== null && low !== null && high !== null ? { median, low, high } : null,
          number: (settled ? median : (by_round[String(last?.round)] ?? null))?.toFixed(2) ?? "–",
        }))}
      />
      <p className="note">
        Seconds a lap slower than the fastest team, on laps without a stop or safety car. Further left is faster. One
        dot per race.{" "}
        {settled
          ? "White mark and number: the middle one of its races. White line: where that middle most likely sits."
          : `The number is ${last?.place} only. One race is not a season order: that starts at race ${season.season_order_from_race}.`}
      </p>
    </>
  );
}

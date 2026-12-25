import { around, signed } from "../lib/chart.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { TeamRows } from "./TeamRows.tsx";

/** Qualifying top speed of every team against the middle car, fastest first. */
export function TopSpeed({ season, about }: { season: SeasonPage; about?: string }) {
  const settled = season.team_pace.some((team) => team.top_speed_middle !== null);
  const last = season.races.findLast((race) => season.team_pace.some((team) => String(race.round) in team.top_speed));
  const rows = season.team_pace.map(({ team, top_speed, top_speed_middle: middle }) => {
    const values = Object.values(top_speed);
    const value = settled ? middle?.median : top_speed[String(last?.round)];
    return { team, values, middle, value: value ?? -Infinity, number: value === undefined ? "–" : signed(value) };
  });

  return (
    <>
      <TeamRows
        about={about}
        scale={around(rows.flatMap((row) => row.values), 1)}
        unit={(tick) => signed(tick).replace(".0", "")}
        rows={rows.sort((a, b) => b.value - a.value)}
      />
      <p className="note">
        Km/h through the speed trap in qualifying, against the middle car of the field: the best of each car, then the
        mean of the two. Further right is faster. It is the speed a car reaches, not engine power: wings, battery and a tow count
        too. {settled ? "Marks as in the pace chart: a line that crosses zero is level with the field." : `The number is ${last?.place} only.`}
      </p>
    </>
  );
}

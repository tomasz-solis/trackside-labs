import { raced, reviewed } from "../lib/data.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { lastRace, pace } from "../lib/teams.ts";
import { Ranked } from "./Ranked.tsx";

/** Every team by race pace: over the season, or in the last race alone while a season is too young for an order. */
export function TeamOrder({ season }: { season: SeasonPage }) {
  const { races, team_pace, season_order_from_race, year } = season;
  const last = lastRace(season, pace);
  const before = raced().find((one) => one.year < year && reviewed(one));
  if (!last) {
    return (
      <div>
        <h2>Team pace</h2>
        <p className="finding">No race pace has been measured yet.</p>
      </div>
    );
  }
  if (team_pace.some((team) => team.median !== null)) {
    return (
      <div>
        <h2>Team pace after {races.length} races</h2>
        <Ranked season={season} measure="pace" />
        <p className="note">
          <a href={`/teams/${year}`}>Qualifying, top speed and corners</a>
        </p>
      </div>
    );
  }
  return (
    <div>
      <h2>Team pace in one race</h2>
      <Ranked season={season} measure="pace" race={String(last.round)} short />
      <p className="note">
        The order of the season starts at race {season_order_from_race}.{" "}
        {before && <a href={`/${before.year}`}>The {before.year} season</a>}
      </p>
    </div>
  );
}

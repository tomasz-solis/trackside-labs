import { oneScale, weekend, weekendFinding, type Scored } from "../lib/accuracy.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { RaceRows } from "./RaceRows.tsx";

/** One row per moment in the weekend, one dot per race: how far off the prediction made then was. */
export function Weekend({ season, session, picked }: { season: SeasonPage; session: Scored; picked: string }) {
  const { rounds, rows } = weekend(season, session);
  const last = season.races.find((race) => String(race.round) === rounds.at(-1));
  return (
    <>
      <p className="finding">{weekendFinding(season, session)}</p>
      {last && (
        <>
          <RaceRows about={picked} scale={oneScale((one) => weekend(season, one).rows)} unit={String} rows={rows} />
          <p className="note">
            Places off, so further left is better. Only the {rounds.length} weekends with a prediction saved at every
            step, so every row covers the same races. Sprint weekends have no FP2 or FP3 and are left out.{" "}
            {rows[0]!.typical ? "White mark and number: the average. White line: where that average most likely sits." : `The number is ${last.place} only.`}
          </p>
        </>
      )}
    </>
  );
}

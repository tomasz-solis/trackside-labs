import { accuracyFinding, accuracyOf, lastScored, madeEarly, oneScale, LAST, ways, type Scored } from "../lib/accuracy.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { RaceRows } from "./RaceRows.tsx";

const NOTE: Record<Scored, string> = {
  race: "The simple guesses: the qualifying order, the last race again, and the average of the last five. A sprint counts as a race.",
  qualifying: "The simple guesses: the order of the last practice, or of sprint qualifying where there is one, the last qualifying again, and the average of the last five.",
};

/** One row per way to predict a session, one dot per race: how many places off it was. */
export function Misses({ season, session }: { season: SeasonPage; session: Scored }) {
  const { ours } = accuracyOf(season, session);
  const races = Object.keys(ours).length;
  const early = Object.keys(ours).filter((round) => madeEarly(season, session, round)).length;
  return (
    <>
      <p className="finding">{accuracyFinding(season, session)}</p>
      {races > 0 && (
        <>
          <RaceRows about={LAST} scale={oneScale((one) => ways(season, one))} unit={String} rows={ways(season, session)} />
          <p className="note">
            Places off for the average driver, so further left is better. One dot per predicted race, {races} so far.{" "}
            {early > 0 && `${early} of them are earlier predictions, because no later one was saved. `}
            {NOTE[session]}{" "}
            {races >= 6
              ? "White mark and number: the average. White line: where that average most likely sits."
              : `The number is ${lastScored(season, session)!.place} only.`}
          </p>
        </>
      )}
    </>
  );
}

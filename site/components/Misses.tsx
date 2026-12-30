import { accuracyFinding, accuracyOf, lastScored, oneScale, OWN, ways, type Scored } from "../lib/accuracy.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { RaceRows } from "./RaceRows.tsx";

/** One row per way to predict a session, one dot per race: how many places off it was. */
export function Misses({ season, session }: { season: SeasonPage; session: Scored }) {
  const accuracy = accuracyOf(season, session);
  const races = Object.keys(accuracy.ours).length;
  const last = session === "race" ? "the last race" : "the last qualifying";
  const guesses = `${last} again, and the average of the last five`;
  return (
    <>
      <p className="finding">{accuracyFinding(season, session)}</p>
      {races > 0 && (
        <>
          <RaceRows about={OWN} scale={oneScale((one) => ways(season, one))} unit={String} rows={ways(season, session)} />
          <p className="note">
            Places off for the average driver, so further left is better. One dot per predicted race, {races} so far. The
            simple guesses: {Object.keys(accuracy.last_practice).length > 0 ? `the order of the last practice, ${guesses}` : guesses}.{" "}
            {session === "race" && "A sprint counts as a race. "}
            {races >= 6
              ? "White mark and number: the average. White line: where that average most likely sits."
              : `The number is ${lastScored(season, session)!.place} only.`}
          </p>
        </>
      )}
    </>
  );
}

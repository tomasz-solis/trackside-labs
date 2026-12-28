import { ForecastCheck } from "../components/ForecastCheck.tsx";
import { NextRace } from "../components/NextRace.tsx";
import { Opening } from "../components/Opening.tsx";
import { RaceAccount } from "../components/RaceAccount.tsx";
import { RacesBefore } from "../components/RacesBefore.tsx";
import { TeamOrder } from "../components/TeamOrder.tsx";
import { lastRace, season } from "../lib/data.ts";

/** The last race, then the season it belongs to. Until a new season has a finished race, that is the one before it. */
export default function Home() {
  const all = season();
  const page = lastRace(all);
  return (
    <>
      <NextRace />
      <Opening page={page} home />
      <RaceAccount
        page={page}
        after={
          <section className="pair part">
            <TeamOrder season={all} />
            <div className="tall">
              <ForecastCheck page={page} season={all} />
            </div>
            <RacesBefore season={all} />
          </section>
        }
      />
    </>
  );
}

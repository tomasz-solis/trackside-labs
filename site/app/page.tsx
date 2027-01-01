import { ForecastCheck } from "../components/ForecastCheck.tsx";
import { ForSearch } from "../components/ForSearch.tsx";
import { NextRace } from "../components/NextRace.tsx";
import line from "../components/NextRace.module.css";
import { Opening } from "../components/Opening.tsx";
import { RaceAccount } from "../components/RaceAccount.tsx";
import { RacesBefore } from "../components/RacesBefore.tsx";
import { TeamOrder } from "../components/TeamOrder.tsx";
import { lastRace, season } from "../lib/data.ts";
import { SITE } from "../lib/sharing.ts";

/** The last race, then the season it belongs to. Until a new season has a finished race, that is the one before it. */
export default function Home() {
  const all = season();
  const page = lastRace(all);
  return (
    <>
      <ForSearch about={{ "@type": "WebSite", name: "Trackside Labs", url: `${SITE}/` }} />
      <NextRace />
      <a className={line.bar} href="/season-predictions/2027/early">
        <span>Before the season</span>
        <strong>Early 2027 prediction</strong>, title chances and points for every driver and team.
      </a>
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

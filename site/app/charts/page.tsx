import type { Metadata } from "next";
import { Compare, Picker } from "../../components/Compare.tsx";
import { ForecastCheck } from "../../components/ForecastCheck.tsx";
import { GapChart } from "../../components/GapChart.tsx";
import { GapSum } from "../../components/GapSum.tsx";
import { GapTable } from "../../components/GapTable.tsx";
import { Opening } from "../../components/Opening.tsx";
import { Places } from "../../components/Places.tsx";
import { TeamLines } from "../../components/TeamLines.tsx";
import { TeamPace } from "../../components/TeamPace.tsx";
import { classified, raceOf } from "../../lib/compare.ts";
import { race, season } from "../../lib/data.ts";
import { gainFinding, paceFinding } from "../../lib/findings.ts";
import { story } from "../../lib/story.ts";

export const metadata: Metadata = { title: "Charts", robots: { index: false } };

/** Every chart on real races, to judge and test them in one place. Detail stays folded until asked for. */
export default function Charts() {
  const all = season();
  const page = race("2026-austria");
  const forecast = (session: "Q" | "R") =>
    page.forecasts.find((item) => item.session === session && item.after === "FP3")!;
  const { Q: qualifying = [], R: result = [] } = page.results;
  const finishers = page.cars.filter(classified);
  return (
    <>
      <Opening page={page} />
      <Compare race={raceOf(page)} about={story(page).about}>
        <Picker />
        <GapChart />
        <section>
          <h2>Where every second went</h2>
          <GapTable />
        </section>
        <details>
          <summary>How one gap adds up</summary>
          <div className="inside">
            <GapSum />
          </div>
        </details>
        <section className="pair">
          <div>
            <h2>From qualifying to the race</h2>
            <p className="finding">{gainFinding(qualifying, finishers, all.names)}</p>
            <Places
              from={{ title: "Qualifying", rows: qualifying }}
              to={{ title: "Race", rows: result }}
              names={all.names}
            />
          </div>
          <div>
            <ForecastCheck page={page} season={all} />
          </div>
        </section>
        <details>
          <summary>Before a race: predicted qualifying to predicted race</summary>
          <div className="inside">
            <Places
              from={{ title: "Predicted qualifying", rows: forecast("Q").rows }}
              to={{ title: "Predicted race", rows: forecast("R").rows }}
              names={all.names}
            />
          </div>
        </details>
      </Compare>
      <section>
        <h2>Team pace over the season</h2>
        <p className="finding">{paceFinding(all)}</p>
        <TeamPace season={all} />
      </section>
      <details>
        <summary>Compare two teams, race by race</summary>
        <TeamLines season={all} />
      </details>
      <details>
        <summary>A race where the timing cannot be trusted: Mexico City</summary>
        <Compare race={raceOf(race("2026-mexico-city"))}>
          <GapChart />
        </Compare>
      </details>
    </>
  );
}

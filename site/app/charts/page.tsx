import type { Metadata } from "next";
import { Compare, Picker } from "../../components/Compare.tsx";
import { ForecastCheck } from "../../components/ForecastCheck.tsx";
import { GapChart } from "../../components/GapChart.tsx";
import { GapSum } from "../../components/GapSum.tsx";
import { GapTable } from "../../components/GapTable.tsx";
import { Opening } from "../../components/Opening.tsx";
import { Places } from "../../components/Places.tsx";
import { TeamLines } from "../../components/TeamLines.tsx";
import { Ranked } from "../../components/Ranked.tsx";
import { classified, raceOf } from "../../lib/compare.ts";
import { lastRace, race, season } from "../../lib/data.ts";
import { gainFinding } from "../../lib/findings.ts";
import type { RacePage } from "../../lib/schema.ts";
import { story } from "../../lib/story.ts";

export const metadata: Metadata = { title: "Charts", robots: { index: false } };

const early = (page: RacePage, session: "Q" | "R") =>
  page.forecasts.find((item) => item.session === session && item.after === "FP3")?.rows;

/** Every chart on real races, to judge and test them in one place. Detail stays folded until asked for. */
export default function Charts() {
  const all = season();
  const races = all.races.map(({ slug }) => race(slug));
  // The race that shows the most, and one with nothing to draw, when the season has them.
  const page = races.findLast((one) => early(one, "Q") && early(one, "R") && one.cars.some((car) => car.split)) ?? lastRace(all);
  const [before, after] = [early(page, "Q"), early(page, "R")];
  const broken = races.find((one) => !one.cars.some((car) => car.gaps));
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
        {before && after && (
          <details>
            <summary>Before a race: predicted qualifying to predicted race</summary>
            <div className="inside">
              <Places
                from={{ title: "Predicted qualifying", rows: before }}
                to={{ title: "Predicted race", rows: after }}
                names={all.names}
              />
            </div>
          </details>
        )}
      </Compare>
      <section>
        <h2>Team pace over the season</h2>
        <Ranked season={all} measure="pace" />
      </section>
      <details>
        <summary>Compare two teams, race by race</summary>
        <TeamLines season={all} />
      </details>
      {broken && (
        <details>
          <summary>A race where the timing cannot be trusted: {broken.place}</summary>
          <Compare race={raceOf(broken)}>
            <GapChart />
          </Compare>
        </details>
      )}
    </>
  );
}

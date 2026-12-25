import { Compare, Picker } from "../components/Compare.tsx";
import { ForecastCheck } from "../components/ForecastCheck.tsx";
import { GapChart } from "../components/GapChart.tsx";
import { GapTable } from "../components/GapTable.tsx";
import { Opening } from "../components/Opening.tsx";
import { TeamPace } from "../components/TeamPace.tsx";
import { raceOf } from "../lib/compare.ts";
import { lastRace, season } from "../lib/data.ts";
import { paceFinding } from "../lib/findings.ts";
import { story } from "../lib/story.ts";

// The stages of a season, the next race and the race list are plan row HM.
export default function Home() {
  const all = season();
  const page = lastRace(all);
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
        <section className="pair">
          <div>
            <ForecastCheck page={page} season={all} />
          </div>
          <div>
            <h2>Team pace over the season</h2>
            <p className="finding">{paceFinding(all)}</p>
            <TeamPace season={all} />
          </div>
        </section>
      </Compare>
    </>
  );
}

import type { Metadata } from "next";
import { ForecastCheck } from "../../../components/ForecastCheck.tsx";
import { ForSearch } from "../../../components/ForSearch.tsx";
import { Opening } from "../../../components/Opening.tsx";
import { Places } from "../../../components/Places.tsx";
import { RaceAccount } from "../../../components/RaceAccount.tsx";
import { RaceAhead } from "../../../components/RaceAhead.tsx";
import { RacePicker } from "../../../components/RacePicker.tsx";
import { classified } from "../../../lib/compare.ts";
import { names, race, reviewed, seasons } from "../../../lib/data.ts";
import { gainFinding } from "../../../lib/findings.ts";
import { shared, SITE, trail } from "../../../lib/sharing.ts";
import { story } from "../../../lib/story.ts";

type Props = { params: Promise<{ race: string }> };

export const dynamicParams = false;

export function generateStaticParams() {
  return seasons().flatMap(({ races, upcoming }) => [...races, ...upcoming].map(({ slug }) => ({ race: slug })));
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const page = race((await params).race);
  const name = `${page.race} ${page.year}`;
  const { headline } = story(page, names());
  const openGraph = shared(page.slug, `${name}: ${headline}`, `${name}: ${headline}`);
  if (page.cars.length) {
    return {
      openGraph,
      title: `${name}: F1 result and race analysis`,
      description: `${headline}. ${name}: where every second was won and lost, who gained places, and the prediction against the result.`,
    };
  }
  if (!page.forecasts.length) {
    return { openGraph, title: `${name}: F1 session times`, description: `${name}: when practice, qualifying and the race start.` };
  }
  return {
    openGraph,
    title: `${name} predictions: F1 qualifying and race`,
    description: `${headline}. ${name}: the predicted order in qualifying and the race, and when each session starts.`,
  };
}

export default async function Race({ params }: Props) {
  const page = race((await params).race);
  const all = seasons().find(({ year }) => year === page.year)!;
  const { Q: qualifying = [], R: result = [] } = page.results;
  const picker = (
    <>
      <ForSearch
        about={{
          "@type": "SportsEvent",
          name: `${page.race} ${page.year}`,
          sport: "Formula 1",
          startDate: page.sessions.R,
          location: { "@type": "Place", name: page.place, address: page.place },
          url: `${SITE}/races/${page.slug}`,
        }}
      />
      {reviewed(all) && <ForSearch about={trail([[`F1 ${all.year} season`, `/${all.year}`], [`${page.race} ${page.year}`, `/races/${page.slug}`]])} />}
      <RacePicker season={all} slug={page.slug} />
    </>
  );
  if (!page.cars.length) {
    return (
      <>
        {picker}
        <RaceAhead page={page} names={names()} />
      </>
    );
  }
  return (
    <>
      {picker}
      <Opening page={page} />
      <RaceAccount page={page}>
        <section className="pair">
          <div>
            <h2>From qualifying to the race</h2>
            <p className="finding">{gainFinding(qualifying, page.cars.filter(classified), all.names)}</p>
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
      </RaceAccount>
    </>
  );
}

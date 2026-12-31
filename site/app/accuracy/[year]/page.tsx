import type { Metadata } from "next";
import type { ReactNode } from "react";
import { Checked } from "../../../components/Checked.tsx";
import { Covered } from "../../../components/Covered.tsx";
import { Favourites } from "../../../components/Favourites.tsx";
import { Grid } from "../../../components/Grid.tsx";
import { Misses } from "../../../components/Misses.tsx";
import { Moments } from "../../../components/Moments.tsx";
import { Off } from "../../../components/Off.tsx";
import { OneRace } from "../../../components/OneRace.tsx";
import { Trend } from "../../../components/Trend.tsx";
import { Versions } from "../../../components/Versions.tsx";
import { Weekend } from "../../../components/Weekend.tsx";
import { Worst } from "../../../components/Worst.tsx";
import {
  accuracyOf, accuracyStory, calls, favouriteFinding, madeAt, MOMENTS, named, racesAt, trend, trendFinding, type Moment,
} from "../../../lib/accuracy.ts";
import { race, season, years } from "../../../lib/data.ts";
import type { RacePage, SeasonPage } from "../../../lib/schema.ts";

type Props = { params: Promise<{ year: string }> };

export const dynamicParams = false;
export const generateStaticParams = years;

const find = async ({ params }: Props) => season(Number((await params).year));

export async function generateMetadata(props: Props): Promise<Metadata> {
  const { year } = await find(props);
  return {
    title: `F1 prediction accuracy ${year}`,
    description: `How far off the ${year} Formula 1 qualifying and race predictions were, race by race, beside simple guesses anyone could make.`,
  };
}

/** Qualifying stands left of the race everywhere, as in a weekend. */
const SESSIONS = [
  ["qualifying", "Qualifying"],
  ["race", "Race"],
] as const;

/** Everything about the predictions made at one moment. `all` is the season with every moment in it. */
function View({ all, season, pages, moment, name, high }: { all: SeasonPage; season: SeasonPage; pages: RacePage[]; moment: Moment; name: string; high: number }) {
  const races = racesAt(season, moment);
  const sides = SESSIONS.map(([session, title]) => ({ session, title, calls: calls(races, pages, session, moment) }));
  return (
    <>
      <section className="pair only">
        {SESSIONS.map(([session]) => (
          <Off key={session} season={season} session={session} races={races} high={high} />
        ))}
      </section>
      {races.length > 0 && (
        <section className="pair even">
          {SESSIONS.map(([session, name]) => {
            const [line, title] = [trend(season, session, races), `${name}: the trend`];
            return (
              <div key={session}>
                <h2>{title}</h2>
                <p className="finding">{trendFinding(line)}</p>
                <Trend trend={line} high={high} title={title} />
              </div>
            );
          })}
        </section>
      )}
      <Versions season={season} />
      {races.length > 0 && (
        <section className="pair even">
          {sides.map(({ session, title, calls }) => (
            <div key={session}>
              <h2>{title}: every driver in every race</h2>
              <Grid calls={calls} names={season.names} />
            </div>
          ))}
        </section>
      )}
      <details>
        <summary>One race: predicted against the real result</summary>
        <OneRace sides={sides} names={season.names} />
      </details>
      <section className="pair">
        <Worst season={season} session="qualifying" />
        <Worst season={season} session="race" />
      </section>
      <section className="pair">
        <div>
          <h2>Did the predicted winner win?</h2>
          <p className="finding">{favouriteFinding(season)}</p>
        </div>
        <Favourites races={named(season)} />
      </section>
      <section className="pair">
        {SESSIONS.map(([session, title]) => (
          <div key={session}>
            <h2>{title} predictions as practice goes on</h2>
            <Weekend season={all} session={session} picked={name} />
          </div>
        ))}
      </section>
      <details>
        <summary>Against simple guesses</summary>
        <div className="inside pair">
          {SESSIONS.map(([session, title]) => (
            <div key={session}>
              <h3>{title}</h3>
              <Misses season={season} session={session} />
            </div>
          ))}
        </div>
      </details>
      <details>
        <summary>Every race in numbers</summary>
        <div className="inside">
          <Checked season={season} />
        </div>
      </details>
    </>
  );
}

export default async function AccuracyPage(props: Props) {
  const all = await find(props);
  const pages = all.races.map(({ slug }) => race(slug));
  const at = MOMENTS.map(([key, name]) => ({ key, name, season: madeAt(all, pages, key) }));
  const { headline, lead } = accuracyStory(at[0]!.season);
  // One scale for every moment and both sessions, so a new pick moves the bars and not the axis.
  const values = at.flatMap(({ season }) => SESSIONS.flatMap(([session]) => Object.values(accuracyOf(season, session).ours)));
  const high = Math.ceil(Math.max(1, ...values));
  const views = Object.fromEntries(at.map(({ key, name, season }) => [key, <View key="view" all={all} season={season} pages={pages} moment={key} name={name} high={high} />]));
  return (
    <>
      <div className="opening">
        <h1>{headline}</h1>
        <div>
          <p className="lead">{lead}</p>
          <Covered season={all} page={(year) => `/accuracy/${year}`} />
        </div>
      </div>
      <Moments views={views as Record<Moment, ReactNode>} />
    </>
  );
}

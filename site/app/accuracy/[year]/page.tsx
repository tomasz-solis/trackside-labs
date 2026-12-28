import type { Metadata } from "next";
import { Checked } from "../../../components/Checked.tsx";
import { Covered } from "../../../components/Covered.tsx";
import { Favourites } from "../../../components/Favourites.tsx";
import { Misses } from "../../../components/Misses.tsx";
import { Trend } from "../../../components/Trend.tsx";
import { Weekend } from "../../../components/Weekend.tsx";
import { Worst } from "../../../components/Worst.tsx";
import { accuracyStory, change, favouriteFinding, named } from "../../../lib/accuracy.ts";
import { season, years } from "../../../lib/data.ts";

type Props = { params: Promise<{ year: string }> };

export const dynamicParams = false;
export const generateStaticParams = years;

const find = async ({ params }: Props) => season(Number((await params).year));

export async function generateMetadata(props: Props): Promise<Metadata> {
  const { year } = await find(props);
  return {
    title: `Accuracy ${year}`,
    description: `How far off the ${year} qualifying and race predictions were, race by race, beside simple guesses anyone could make.`,
  };
}

/** Qualifying stands left of the race everywhere, as in a weekend. */
const SESSIONS = [
  ["qualifying", "Qualifying"],
  ["race", "Race"],
] as const;

export default async function AccuracyPage(props: Props) {
  const all = await find(props);
  const { headline, lead } = accuracyStory(all);
  return (
    <>
      <div className="opening">
        <h1>{headline}</h1>
        <div>
          <p className="lead">{lead}</p>
          <Covered season={all} page={(year) => `/accuracy/${year}`} />
        </div>
      </div>
      <section className="pair">
        {SESSIONS.map(([session]) => {
          const { title, text } = change(all, session);
          return (
            <div key={session}>
              <h2>{title}</h2>
              <p className="finding">{text}</p>
            </div>
          );
        })}
      </section>
      <Trend season={all} />
      <section className="pair">
        <Worst season={all} session="qualifying" />
        <Worst season={all} session="race" />
      </section>
      <section className="pair">
        {SESSIONS.map(([session, name]) => (
          <div key={session}>
            <h2>{name} against simple guesses</h2>
            <Misses season={all} session={session} />
          </div>
        ))}
      </section>
      <section className="pair">
        {SESSIONS.map(([session, name]) => (
          <div key={session}>
            <h2>{name} prediction progression over the weekend</h2>
            <Weekend season={all} session={session} />
          </div>
        ))}
      </section>
      <section className="pair">
        <div>
          <h2>Did the predicted winner win?</h2>
          <p className="finding">{favouriteFinding(all)}</p>
        </div>
        <Favourites races={named(all)} />
      </section>
      <details>
        <summary>Every race in numbers</summary>
        <div className="inside">
          <Checked season={all} />
        </div>
      </details>
    </>
  );
}

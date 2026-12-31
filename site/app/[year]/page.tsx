import type { Metadata } from "next";
import { Covered } from "../../components/Covered.tsx";
import { SeasonRaces } from "../../components/SeasonRaces.tsx";
import { Standings } from "../../components/Standings.tsx";
import { TeamOrder } from "../../components/TeamOrder.tsx";
import { TitleRace } from "../../components/TitleRace.tsx";
import { raced, reviewed, season } from "../../lib/data.ts";
import { marginFinding, seasonStory, titleFinding } from "../../lib/season.ts";

type Props = { params: Promise<{ year: string }> };

export const dynamicParams = false;
export const generateStaticParams = () => raced().filter(reviewed).map(({ year }) => ({ year: String(year) }));

const find = async ({ params }: Props) => season(Number((await params).year));

export async function generateMetadata(props: Props): Promise<Metadata> {
  const { year } = await find(props);
  return {
    title: `F1 ${year} season: title race, points and results`,
    description: `The ${year} Formula 1 title race, the points of every driver and team, and every race: who won, by how much, and who was predicted to.`,
  };
}

/** A season so far, or all of it: the title race, the points, then every race. */
export default async function SeasonReview(props: Props) {
  const all = await find(props);
  const { races, names, driver_points, team_points } = all;
  const { headline, lead } = seasonStory(all);
  return (
    <>
      <div className="opening">
        <h1>{headline}</h1>
        <div>
          <p className="lead">{lead}</p>
          <Covered season={all} page={(year) => `/${year}`} has={reviewed} />
        </div>
      </div>
      <section className="part">
        <h2>The title race</h2>
        <p className="finding">{titleFinding(all)}</p>
      </section>
      <TitleRace races={races} names={names} driver_points={driver_points} />
      <section className="pair part">
        <div className="tall">
          <h2>Driver points</h2>
          <Standings who="Driver" rows={driver_points} called={(code) => names[code] ?? code} />
        </div>
        <div>
          <h2>Team points</h2>
          <Standings who="Team" rows={team_points} />
        </div>
        <TeamOrder season={all} />
      </section>
      <section className="part">
        <h2>How close every race was</h2>
        <p className="finding">{marginFinding(all)}</p>
        <SeasonRaces season={all} />
      </section>
    </>
  );
}

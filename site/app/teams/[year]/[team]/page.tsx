import type { Metadata } from "next";
import { Covered } from "../../../../components/Covered.tsx";
import { CornerRows, Ranked } from "../../../../components/Ranked.tsx";
import { ForSearch } from "../../../../components/ForSearch.tsx";
import { TeamLines } from "../../../../components/TeamLines.tsx";
import { TeamRaces } from "../../../../components/TeamRaces.tsx";
import { Versus } from "../../../../components/Versus.tsx";
import { drivers, raced, season } from "../../../../lib/data.ts";
import { versus } from "../../../../lib/drivers.ts";
import { cornerFinding } from "../../../../lib/gaps.ts";
import { trail } from "../../../../lib/sharing.ts";
import { teamStory } from "../../../../lib/team.ts";
import { pageOf, slugOf } from "../../../../lib/teams.ts";

type Props = { params: Promise<{ year: string; team: string }> };

export const dynamicParams = false;

export function generateStaticParams() {
  return raced().flatMap((one) => one.team_pace.map(({ team }) => ({ year: String(one.year), team: slugOf(team) })));
}

const find = async ({ params }: Props) => {
  const { year, team: slug } = await params;
  const all = season(Number(year));
  return { all, team: all.team_pace.find((one) => slugOf(one.team) === slug)! };
};

export async function generateMetadata(props: Props): Promise<Metadata> {
  const { all, team } = await find(props);
  const [pair] = team.pairs;
  return {
    title: `${team.team} F1 ${all.year}: ${pair ? `${all.names[pair.first]} vs ${all.names[pair.second]}, ` : ""}race pace`,
    description:
      `${team.team} in Formula 1 ${all.year}: race pace, qualifying pace, top speed and corners` +
      (pair ? `, and ${all.names[pair.first]} against ${all.names[pair.second]}, race by race.` : ", race by race."),
  };
}

export default async function Team(props: Props) {
  const { all, team } = await find(props);
  const { headline, lead } = teamStory(all, team.team);
  const [pair, ...others] = team.pairs;
  const left = others.map(({ first, second, rounds }) => {
    const races = `${rounds.length} more ${rounds.length === 1 ? "race" : "races"}`;
    return `${all.names[first]} and ${all.names[second]} were teammates in ${races}, left out here.`;
  });
  return (
    <>
      <ForSearch about={trail([[`F1 team pace ${all.year}`, `/teams/${all.year}`], [`${team.team} ${all.year}`, pageOf(all.year, team.team)]])} />
      <div className="opening">
        <h1>{headline}</h1>
        <div>
          <p className="lead">{lead}</p>
          <Covered
            season={all}
            page={(year) => pageOf(year, team.team)}
            has={(one) => one.team_pace.some((other) => other.team === team.team)}
          />
        </div>
      </div>
      <section className="part">
        <h2>Race pace</h2>
        <Ranked season={all} measure="pace" about={team.team} />
      </section>
      <details>
        <summary>{team.team} against other teams, race by race</summary>
        <TeamLines season={all} about={team.team} />
      </details>
      <section>
        <h2>Top speed</h2>
        <Ranked season={all} measure="speed" about={team.team} />
      </section>
      <section className="part">
        <h2>Corners</h2>
        <p className="finding">{cornerFinding(all, team)}</p>
        <CornerRows season={all} own={team} />
      </section>
      {pair && <Versus season={all} versus={versus(drivers(all.year), pair.first, pair.second, team.team)} place="part" left={left.join(" ")} />}
      <details>
        <summary>{team.team} in numbers, every race</summary>
        <div className="inside">
          <TeamRaces season={all} team={team} />
        </div>
      </details>
    </>
  );
}

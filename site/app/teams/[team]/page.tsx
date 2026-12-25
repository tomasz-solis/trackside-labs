import type { Metadata } from "next";
import { Teammates } from "../../../components/Teammates.tsx";
import { TeamLines } from "../../../components/TeamLines.tsx";
import { TeamPace } from "../../../components/TeamPace.tsx";
import { TeamRaces } from "../../../components/TeamRaces.tsx";
import { TopSpeed } from "../../../components/TopSpeed.tsx";
import { season } from "../../../lib/data.ts";
import { paceFinding, speedFinding } from "../../../lib/findings.ts";
import { teamStory } from "../../../lib/team.ts";
import { raced, slugOf } from "../../../lib/teams.ts";

type Props = { params: Promise<{ team: string }> };

export const dynamicParams = false;

export function generateStaticParams() {
  return season().team_pace.map(({ team }) => ({ team: slugOf(team) }));
}

const find = async ({ params }: Props) => {
  const slug = (await params).team;
  const all = season();
  return { all, team: all.team_pace.find((one) => slugOf(one.team) === slug)! };
};

export async function generateMetadata(props: Props): Promise<Metadata> {
  const { all, team } = await find(props);
  const [pair] = team.pairs;
  return {
    title: `${team.team} ${all.year}`,
    description:
      `${team.team} in ${all.year}: race pace, qualifying pace and top speed` +
      (pair ? `, and ${all.names[pair.first]} against ${all.names[pair.second]}, race by race.` : ", race by race."),
  };
}

export default async function Team(props: Props) {
  const { all, team } = await find(props);
  const { headline, lead } = teamStory(all, team.team);
  return (
    <>
      <div className="opening">
        <h1>{headline}</h1>
        <div>
          <p className="lead">{lead}</p>
          <p className="state">{raced(all)}</p>
        </div>
      </div>
      <section className="pair">
        <div>
          <h2>Race pace</h2>
          <p className="finding">{paceFinding(all)}</p>
          <TeamPace season={all} about={team.team} />
        </div>
        <div>
          <h2>Top speed</h2>
          <p className="finding">{speedFinding(all, team.team)}</p>
          <TopSpeed season={all} about={team.team} />
        </div>
      </section>
      <Teammates season={all} team={team} />
      <details>
        <summary>{team.team} against other teams, race by race</summary>
        <TeamLines season={all} about={team.team} />
      </details>
      <details>
        <summary>Every race in numbers</summary>
        <div className="inside">
          <TeamRaces season={all} team={team} />
        </div>
      </details>
    </>
  );
}

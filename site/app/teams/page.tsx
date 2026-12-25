import type { Metadata } from "next";
import { TeamLines } from "../../components/TeamLines.tsx";
import { TeamPace } from "../../components/TeamPace.tsx";
import { TopSpeed } from "../../components/TopSpeed.tsx";
import { season } from "../../lib/data.ts";
import { listed, paceFinding, speedFinding } from "../../lib/findings.ts";
import { teamStory } from "../../lib/team.ts";
import { fastest, raced, teamOrder } from "../../lib/teams.ts";

export const metadata: Metadata = {
  title: "Teams",
  description: "Which car is the fastest over a race and through the speed trap, race by race, for every team.",
};

export default function Teams() {
  const all = season();
  const level = fastest(all);
  return (
    <>
      <div className="opening">
        <h1>
          {level.length > 1
            ? `${listed(level.map((team) => team.team))} were the fastest`
            : teamStory(all, teamOrder(all)[0]!.team).headline}
        </h1>
        <div>
          <p className="lead">Pick a team to see its pace, its top speed and which of its drivers was faster.</p>
          <p className="state">{raced(all)}</p>
        </div>
      </div>
      <section className="pair">
        <div>
          <h2>Race pace</h2>
          <p className="finding">{paceFinding(all)}</p>
          <TeamPace season={all} />
        </div>
        <div>
          <h2>Top speed</h2>
          <p className="finding">{speedFinding(all)}</p>
          <TopSpeed season={all} />
        </div>
      </section>
      <details>
        <summary>Compare two teams, race by race</summary>
        <TeamLines season={all} />
      </details>
    </>
  );
}

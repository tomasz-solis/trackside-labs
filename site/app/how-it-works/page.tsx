import type { Metadata } from "next";
import { accuracyOf, accuracyStory, average, madeAt, trend } from "../../lib/accuracy.ts";
import { race, season } from "../../lib/data.ts";

export const metadata: Metadata = {
  title: "How the F1 predictions work",
  description: "What the Formula 1 qualifying and race predictions are based on, when they are made, how accurate they are, and their known limits.",
};

/** How far off the season's pre-weekend predictions were. The second sentence needs two separate runs of five races, the later one closer. */
function accuracySoFar() {
  const all = season();
  const at = madeAt(all, all.races.map(({ slug }) => race(slug)), "PRE");
  const [qualifying, result] = (["qualifying", "race"] as const).map((session) => average(Object.values(accuracyOf(at, session).ours)));
  if (!qualifying || !result) return `${accuracyStory(at).headline}.`;
  const known = trend(at, "race", at.races).line.filter((value) => value !== null);
  const [first, last] = [known[0]!.toFixed(1), known.at(-1)!.toFixed(1)];
  return (
    `In ${all.year} the pre-weekend predictions were ${qualifying.at.toFixed(1)} places off in qualifying and ${result.at.toFixed(1)} in the race.` +
    (known.length > 5 && Number(last) < Number(first)
      ? ` The race predictions improved over the season, from ${first} places off in the first five races to ${last} in the last five.`
      : "")
  );
}

/** The method in plain words. Every claim here comes from the repository's README.md and LIMITATIONS.md. */
export default function HowItWorks() {
  const { year } = season();
  return (
    <>
      <div className="opening">
        <h1>How the predictions work</h1>
        <p className="lead">Qualifying and race predictions for every Formula 1 weekend, each one checked against the result.</p>
      </div>
      <section className="pair">
        <div>
          <h2>What they are based on</h2>
          <p>
            The pace of each team and driver this season, the pace in practice, and how well each car suits the circuit. Early in the
            season, the previous year carries more weight.
          </p>
        </div>
        <div>
          <h2>How a race is predicted</h2>
          <p>
            Each race is simulated hundreds of times, lap by lap, with tyre wear, fuel, pit stops, traffic, safety cars and retirements.
            The predicted order combines all the simulations.
          </p>
        </div>
      </section>
      <section className="pair">
        <div>
          <h2>When they are made</h2>
          <p>
            Before the weekend, with updates after practice and qualifying. Each version is saved with its time and locked once the next
            session starts.
          </p>
        </div>
        <div>
          <h2>How accurate they are</h2>
          <p>
            {accuracySoFar()} <a href={`/accuracy/${year}`}>See every race of {year}</a>.
          </p>
        </div>
      </section>
      <section className="pair">
        <div>
          <h2>Known limits</h2>
          <p>
            Crashes and mechanical failures can only be estimated, not foreseen. Testing times say little about true pace. Rookies have
            no Formula 1 record, so their first predictions rely mostly on the team.
          </p>
        </div>
        <div>
          <h2>Where the time went</h2>
          <p>
            After each race, the gap between two cars is split into the opening lap, stops and safety cars, and racing laps. This shows
            where time was lost. The reasons are only given when a source confirms them.
          </p>
        </div>
      </section>
      <section>
        <h2>Where the data comes from</h2>
        <p>
          Timing data comes from <a href="https://openf1.org">OpenF1</a> and <a href="https://github.com/theOehrly/Fast-F1">FastF1</a>.
        </p>
      </section>
    </>
  );
}

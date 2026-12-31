import type { Metadata } from "next";
import { accuracyStory, madeAt } from "../../lib/accuracy.ts";
import { race, season } from "../../lib/data.ts";

export const metadata: Metadata = {
  title: "How the F1 predictions work",
  description: "What the Formula 1 qualifying and race predictions are made from, when they are made, how they are checked, and what they get wrong.",
};

/** The method in plain words. Every claim here comes from the repository's README.md and LIMITATIONS.md. */
export default function HowItWorks() {
  const all = season();
  const { headline } = accuracyStory(madeAt(all, all.races.map(({ slug }) => race(slug)), "PRE"));
  return (
    <>
      <div className="opening">
        <h1>How the predictions work</h1>
        <p className="lead">
          Trackside Labs predicts every Formula 1 qualifying and race, then shows where the time was won and lost. It is independent
          and free.
        </p>
      </div>
      <section className="pair">
        <div>
          <h2>What goes in</h2>
          <p>
            How fast each team and driver was in the races so far, the pace in practice, and how well each car suits the track. Early in
            a season there is little to go on, so the year before counts for more.
          </p>
        </div>
        <div>
          <h2>How a race is predicted</h2>
          <p>
            A computer runs the race hundreds of times, lap by lap, with tyre wear, fuel, stops, traffic, safety cars and retirements.
            The predicted order comes from all those runs together.
          </p>
        </div>
      </section>
      <section className="pair">
        <div>
          <h2>When they are made</h2>
          <p>
            Before the weekend, then again as practice and qualifying finish. Each one is saved with its time. After the next session
            starts, it is no longer changed.
          </p>
        </div>
        <div>
          <h2>How they are checked</h2>
          <p>
            Against the real result, race by race, with the misses left in. {headline}.{" "}
            <a href={`/accuracy/${all.year}`}>See every race of {all.year}</a>.
          </p>
        </div>
      </section>
      <section className="pair">
        <div>
          <h2>What they get wrong</h2>
          <p>
            Nobody knows before the start who will crash or stop with a broken car. Teams hide their pace in winter testing. A driver new
            to Formula 1 has no record, so the first predictions lean on the team.
          </p>
        </div>
        <div>
          <h2>Where the time went</h2>
          <p>
            After a race, the gap between two cars is split into the opening lap, stops and safety cars, and racing laps. That shows where
            time was lost. It does not say why, unless a source shows it.
          </p>
        </div>
      </section>
      <section>
        <h2>Who writes the pages</h2>
        <p>
          The pages update themselves. The numbers and the sentences around them come from the timing data by fixed rules. The data comes
          from <a href="https://openf1.org">OpenF1</a> and <a href="https://github.com/theOehrly/Fast-F1">FastF1</a>.
        </p>
      </section>
    </>
  );
}

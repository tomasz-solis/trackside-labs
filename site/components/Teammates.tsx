import type { SeasonPage, TeamPace } from "../lib/schema.ts";
import { pairFinding } from "../lib/team.ts";
import { Duel } from "./Duel.tsx";

/** The two drivers with the most races together, in qualifying and in the race. */
export function Teammates({ season, team }: { season: SeasonPage; team: TeamPace }) {
  const [pair, ...others] = team.pairs;
  if (!pair) return null;
  const { names } = season;
  const [first, second] = [names[pair.first] ?? pair.first, names[pair.second] ?? pair.second];
  const races = season.races.filter((race) => pair.rounds.includes(race.round));
  const gaps = (values: Record<string, number>) => races.map((race) => values[String(race.round)] ?? null);
  const shared = { places: races.map((race) => race.place), names: [first, second] as const };
  const left = others.map(
    (one) =>
      `${names[one.first]} and ${names[one.second]} were teammates in ${one.rounds.length} more ${
        one.rounds.length === 1 ? "race" : "races"
      }, left out here.`,
  );

  return (
    <section>
      <h2>
        {first} against {second}
      </h2>
      <p className="finding">{pairFinding(pair, names)}</p>
      <div className="pair">
        <Duel
          {...shared}
          title="Qualifying"
          unit=""
          gaps={gaps(pair.qualifying)}
          middle={pair.qualifying_middle}
          missing="No part with a real lap from both"
        />
        <Duel
          {...shared}
          title="Race"
          unit=" a lap"
          gaps={gaps(pair.race)}
          middle={pair.race_middle}
          missing="Too few laps driven alike"
        />
      </div>
      <p className="note">
        One dot per weekend, in the colour of the faster driver. Qualifying compares their best laps in the last part
        both drove. The race compares laps they drove on the same lap of the race, on the same tyre at a similar age, so
        fuel and tyres are equal but traffic still counts; it needs eight such laps, which{" "}
        {Object.keys(pair.race).length} of {pair.rounds.length} races had.{" "}
        {(pair.qualifying_middle || pair.race_middle) &&
          "White line: the middle weekend. Lighter band: where that middle most likely sits. A band that touches zero is too close to call. "}
        {left.join(" ")}
      </p>
    </section>
  );
}

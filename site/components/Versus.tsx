import { signedPace } from "../lib/chart.ts";
import { carsFinding, pedalFinding, PEDALS, pedalsOfRace, shareFinding, shareOfRace, SHARES, type Versus as Two } from "../lib/drivers.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { pairFinding, reachOf } from "../lib/team.ts";
import { drawn, isClear, type Gaps } from "../lib/teams.ts";
import { Duel } from "./Duel.tsx";
import duel from "./Duel.module.css";
import { RaceName } from "./RaceName.tsx";
import { KINDS_NOTE, placeOf } from "./Ranked.tsx";
import { RaceRows } from "./RaceRows.tsx";
import styles from "./TeamRaces.module.css";

const ROWS = { slow: "Slow corners", medium: "Medium corners", fast: "Fast corners", straights: "Straights" };

const FEET = { full_throttle: "Full throttle", braking: "Braking" };

type Props = {
  season: SeasonPage;
  versus: Two;
  /** Right under the choice of drivers, or one part of a longer page. */
  place: "only" | "part";
  /** Races that are left out, in words. */
  left?: string;
  /** The round the reader picked, and how a dot picks one. */
  race?: string;
  onRace?: (round: string) => void;
};

/** Two drivers: who was faster on both days, where on the lap, and every number behind it. */
export function Versus({ season, versus, place, left, race: round, onRace }: Props) {
  const { rounds, qualifying, race, shares, pedals } = versus;
  const [first, second] = [versus.first, versus.second].map((code) => season.names[code] ?? code) as [string, string];
  const races = rounds.map((round) => season.races.find((one) => one.round === round)!);
  const places = races.map((one) => one.place);
  const row = (gaps: Gaps) => rounds.map((round) => gaps.by_round[String(round)] ?? null);
  const all = (gaps: readonly Gaps[]) => gaps.flatMap((one) => Object.values(one.by_round));
  const index = round ? rounds.indexOf(Number(round)) + 1 : undefined;
  const shared = { places, names: [first, second] as const, limit: reachOf(all([qualifying, race])), race: index };
  const reach = reachOf(Object.values(shares).flatMap((share) => drawn(share, round)));
  const most = reachOf(PEDALS.flatMap((pedal) => drawn(pedals[pedal], round)), [1, 2, 3, 4, 5, 6, 8, 10, 15]);
  const cars = carsFinding(season, versus);
  const split = Object.keys(shares.straights.by_round).length;

  if (!rounds.length) {
    return (
      <section className={place}>
        <p className="finding">{pairFinding(versus, season.names)}</p>
      </section>
    );
  }
  return (
    <>
      <section className={place}>
        <h2>
          <span className={duel.first}>{first}</span> against <span className={duel.second}>{second}</span>
        </h2>
        <p className="finding">{pairFinding(versus, season.names)}</p>
        {cars && <p className="finding">{cars}</p>}
        <div className="pair">
          <Duel
            key={`qualifying ${round}`}
            {...shared}
            title="Qualifying"
            unit=""
            gaps={row(qualifying)}
            middle={qualifying.middle}
            missing="No part with a real lap from both"
          />
          <Duel key={`race ${round}`} {...shared} title="Race" unit=" a lap" gaps={row(race)} middle={race.middle} missing="Too few laps driven alike" />
        </div>
        <p className="note">
          One dot per weekend, in the colour of the faster driver; a number on the edge is a larger gap. The race counts
          laps driven alike, which {Object.keys(race.by_round).length} of {rounds.length} races had enough of.{" "}
          {(qualifying.middle || race.middle) &&
            "White line: the middle weekend. Lighter band: where that middle most likely sits; if it touches zero, it is too close to call. "}
          {left}
        </p>
      </section>
      <section className="part pair even">
        <div>
          <h2>Where the time goes in qualifying</h2>
          <p className="finding">{round ? shareOfRace(versus, season.names, round, placeOf(season, round)) : shareFinding(versus, season.names)}</p>
          <RaceRows
            scale={{ low: -reach, high: reach }}
            steps={5}
            unit={(tick) => `${Math.abs(tick)} s`}
            sides={[first, second]}
            tell={(round, value) => `${placeOf(season, round)}: ${Math.abs(value).toFixed(2)} s`}
            race={round}
            onRace={onRace}
            rows={SHARES.map((name) => {
              const { by_round, middle } = shares[name];
              // One race needs no range: it is what happened on those two laps.
              const value = round ? by_round[round] : middle?.median;
              return {
                name: ROWS[name],
                by_round,
                typical: middle && { at: middle.median, low: middle.low, high: middle.high },
                number: value === undefined ? "–" : `${Math.abs(value).toFixed(2)} s`,
                slot: value && (round || isClear(middle!)) ? (value < 0 ? "first" : "second") : undefined,
              };
            })}
          />
          <p className="note">
            The qualifying gap from above, split over the lap.{" "}
            {round
              ? `Dot and number: ${placeOf(season, round)}.${shares.straights.middle ? " Thin line: the middle weekend." : ""}`
              : `One dot per weekend; ${split} of ${rounds.length} had a clear speed trace from both. An open dot on the edge is a larger gap.${
                  shares.straights.middle
                    ? " White mark and number: the middle weekend, in colour when it is clear who gained. White line: where that middle most likely sits, drawn wider than above because four parts are four chances to be wrong."
                    : ""
                }`}
          </p>
        </div>
        <div>
          <h2>Full throttle and braking in qualifying</h2>
          <p className="finding">{round ? pedalsOfRace(versus, season.names, round, placeOf(season, round)) : pedalFinding(versus, season.names)}</p>
          <RaceRows
            scale={{ low: -most, high: most }}
            steps={5}
            unit={(tick) => `${Math.abs(tick)}%`}
            sides={[first, second]}
            what="more"
            tell={(round, value) => `${placeOf(season, round)}: ${Math.abs(value).toFixed(1)}% of the lap`}
            race={round}
            onRace={onRace}
            rows={PEDALS.map((name) => {
              const { by_round, middle } = pedals[name];
              const value = round ? by_round[round] : middle?.median;
              return {
                name: FEET[name],
                by_round,
                typical: middle && { at: middle.median, low: middle.low, high: middle.high },
                number: value === undefined ? "–" : `${Math.abs(value).toFixed(1)}%`,
                slot: value && (round || isClear(middle!)) ? (value < 0 ? "first" : "second") : undefined,
              };
            })}
          />
          <p className="note">
            Who spent more of the lap on each pedal, in percent of the lap, on the same two laps.{" "}
            {round
              ? `Dot and number: ${placeOf(season, round)}.${pedals.full_throttle.middle ? " Thin line: the middle weekend." : ""} `
              : `One dot per weekend; ${Object.keys(pedals.full_throttle.by_round).length} of ${rounds.length} had data from both. `}
            More is not faster: of two teammates, the quicker one has more full throttle only about half of the time.
            {cars && " In different cars, part of the difference is the car."}
          </p>
        </div>
      </section>
      <details>
        <summary>
          {first} against {second} in numbers, and how it is measured
        </summary>
        <div className="inside">
          <table className={styles.table}>
            <thead>
              <tr>
                <th scope="col" rowSpan={2}>
                  Race
                </th>
                <th scope="col" rowSpan={2}>
                  <abbr title="Qualifying">Quali</abbr>
                </th>
                <th scope="colgroup" colSpan={3}>
                  Corners
                </th>
                <th scope="col" rowSpan={2}>
                  Straights
                </th>
                <th scope="col" rowSpan={2}>
                  Race
                </th>
              </tr>
              <tr>
                <th scope="col">Slow</th>
                <th scope="col">Medium</th>
                <th scope="col">Fast</th>
              </tr>
            </thead>
            <tbody>
              {rounds.map((round, index) => (
                <tr key={round}>
                  <th scope="row">
                    <RaceName race={races[index]!} />
                  </th>
                  {[qualifying, ...SHARES.map((name) => shares[name]), race].map((gaps, column) => {
                    const gap = gaps.by_round[String(round)];
                    return <td key={column}>{gap === undefined ? "–" : signedPace(gap)}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">
            Seconds, for the race seconds a lap. Minus: {first} was faster. Corners and straights add up to the qualifying
            gap. A dash means there was nothing fair to compare.
          </p>
          <table className={styles.table}>
            <thead>
              <tr>
                <th scope="col" rowSpan={2}>
                  Race
                </th>
                {PEDALS.map((name) => (
                  <th key={name} scope="colgroup" colSpan={2}>
                    {FEET[name]}
                  </th>
                ))}
              </tr>
              <tr>
                {PEDALS.flatMap((name) => [first, second].map((driver) => (
                  <th key={`${name} ${driver}`} scope="col">
                    {driver}
                  </th>
                )))}
              </tr>
            </thead>
            <tbody>
              {rounds.map((round, index) => (
                <tr key={round}>
                  <th scope="row">
                    <RaceName race={races[index]!} />
                  </th>
                  {PEDALS.flatMap((name) =>
                    [0, 1].map((side) => <td key={`${name} ${side}`}>{pedals[name].own[String(round)]?.[side]?.toFixed(1) ?? "–"}</td>),
                  )}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">
            Percent of the lap at full throttle and on the brake, from the car&apos;s own signals. A dash means the feed
            had no data for part of that lap.
          </p>
          <p className="note">
            Qualifying compares their best laps in the last part both drove. A corner runs from 100 m before its slowest
            point to 100 m after it, the straights are all the rest. {KINDS_NOTE}
          </p>
          <p className="note">
            The race compares laps both drove on the same lap of the race and the same kind of tyre, at most five laps apart
            in age. So fuel is equal and tyres are similar, but traffic still counts. It takes at least eight such laps.
          </p>
        </div>
      </details>
    </>
  );
}

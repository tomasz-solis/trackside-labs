import { signedPace } from "../lib/chart.ts";
import type { Picks } from "../lib/compare.ts";
import { shareFinding, SHARES } from "../lib/drivers.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { drawn, middleOf } from "../lib/teams.ts";
import { partsFinding, partsTo, SHAPE, throttleFinding, throttleOf, trackFinding, tracksOf, type TeamParts } from "../lib/track.ts";
import { boundsOf, placeOf } from "./Ranked.tsx";
import { RaceRows } from "./RaceRows.tsx";
import styles from "./Rows.module.css";

type Props = {
  season: SeasonPage;
  parts: TeamParts;
  picks: Picks;
  /** The round the reader picked, and how a dot picks one. */
  race?: string;
  onRace: (round: string) => void;
};

/** Where a team typically gained on the other one, with both named also where nothing is clear. */
function usual(name: string, zero: string, gaps: ReturnType<typeof partsTo>): string {
  const said = shareFinding({ first: name, second: zero, shares: gaps }, {});
  return said.startsWith("Too") ? `${name} and ${zero}: ${said[0]!.toLowerCase()}${said.slice(1)}` : said;
}

/** What a lap of the track is made of, beside where the three chosen teams gained and lost time on it. */
export function Where({ season, parts, picks, race, onRace }: Props) {
  const tracks = tracksOf(season);
  const place = race ? placeOf(season, race) : "";
  const zero = picks.benchmark;
  const teams = (["first", "second", "benchmark"] as const).map((slot) => ({
    name: picks[slot],
    slot: slot === "benchmark" ? undefined : slot,
    gaps: partsTo(parts, picks[slot], zero),
  }));
  const [one, two] = teams as [(typeof teams)[number], (typeof teams)[number]];
  // One scale for all four parts, so that a wide gap in one of them looks wide.
  const scale = boundsOf(teams.flatMap(({ gaps }) => SHARES.flatMap((share) => drawn(gaps[share], race))), 0.05);
  const shape = SHAPE.map(([key, name]) => {
    const by_round = Object.fromEntries(Object.entries(tracks).map(([round, track]) => [round, track[key]]));
    const middle = middleOf(Object.values(by_round))?.median;
    const value = race ? by_round[race] : middle;
    return {
      key,
      name,
      by_round,
      typical: middle === undefined ? null : { at: middle, low: middle, high: middle },
      value,
      number: value === undefined ? "–" : `${Math.round(value)}%`,
    };
  });
  const throttle = throttleOf(parts, teams.map(({ name }) => name), race);
  const read = throttle.flatMap(({ value }) => value ?? []);
  const shared = { race, onRace };

  return (
    <>
      <div className="beside even">
        <div>
          <h3>The track</h3>
          <p className="finding">
            {race ? trackFinding(season, race, place) : "Pick a race to see what its lap is made of, and where each car gained or lost there."}
          </p>
          <RaceRows
            {...shared}
            steps={4}
            scale={{ low: 0, high: Math.max(10, ...shape.flatMap(({ by_round }) => Object.values(by_round))) + 2 }}
            unit={(tick) => `${tick}%`}
            tell={(round, value) => `${placeOf(season, round)}: ${Math.round(value)}%`}
            rows={shape}
          />
        </div>
        <div>
          <h3>
            <span className={styles.first}>{one.name}</span> and <span className={styles.second}>{two.name}</span> against {zero}
          </h3>
          <div>
            {[one, two].map(({ name, gaps }) => (
              <p key={name} className="finding">
                {race ? partsFinding(gaps, name, zero, race, place) : usual(name, zero, gaps)}
              </p>
            ))}
          </div>
          <div className="pair">
            {SHARES.map((share) => {
              const { name: part, value: size } = shape.find(({ key }) => key === share)!;
              return (
                <div key={share}>
                  <h4 className={styles.head}>
                    {part}
                    {size !== undefined && <small>{Math.round(size)}% of the lap</small>}
                  </h4>
                  <RaceRows
                    {...shared}
                    scale={scale}
                    steps={4}
                    unit={(tick) => `${signedPace(tick).replace(/0$/, "")} s`}
                    tell={(round, value) => `${placeOf(season, round)}: ${signedPace(value)} s`}
                    rows={teams
                      .map(({ name, slot, gaps }) => {
                        const { by_round, middle } = gaps[share];
                        const value = race ? by_round[race] : middle?.median;
                        return {
                          name,
                          slot,
                          by_round,
                          typical: middle && { at: middle.median, low: middle.low, high: middle.high },
                          value,
                          number: value === undefined ? "–" : signedPace(value),
                        };
                      })
                      .sort((a, b) => (a.value ?? 1e9) - (b.value ?? 1e9))}
                  />
                </div>
              );
            })}
            <div>
              <h4 className={styles.head}>
                Full throttle<small>{race ? "percent of the lap" : "average percent of the lap"}</small>
              </h4>
              {read.length ? (
                <RaceRows
                  race="shown"
                  scale={{ low: Math.min(...read) - 1.5, high: Math.max(...read) + 1.5 }}
                  steps={5}
                  unit={(tick) => `${tick}%`}
                  tell={(_, value) => `${race ? place : "Average"}: ${value.toFixed(1)}%`}
                  rows={throttle.map(({ name, value }) => ({
                    name,
                    slot: teams.find((team) => team.name === name)!.slot,
                    by_round: Object.fromEntries(value === undefined ? [] : [["shown", value]]),
                    typical: null,
                    number: value === undefined ? "–" : `${Math.round(value)}%`,
                  }))}
                />
              ) : (
                <p className="note">{place ? `${place}: no clear signal.` : "No clear signal yet."}</p>
              )}
              {!race && <p className="note">{throttleFinding(parts, [one.name, two.name], zero)}</p>}
            </div>
            <div>
              <h4 className={styles.head}>Braking</h4>
              <p className="note">
                Shown for the track only. In one qualifying session, two cars of the same team differ in braking as much as cars
                of two teams do, so a number for a team would not show the car. Drivers can be compared on the drivers page.
              </p>
            </div>
          </div>
        </div>
      </div>
      <p className="note">
        The track: percent of a qualifying lap{race ? `, with a thin line for the middle track` : ", one dot per track"}. The first
        four add up to the lap; braking and full throttle overlap with them. The cars: seconds slower than {zero} in the same
        four parts of the lap, the mean of a team&apos;s cars in Q1, the only part every car drives. Those are other laps than in
        the chart of qualifying pace above, so the numbers differ.
        {race &&
          " One weekend is one lap for each car, so a driver's mistake shows here too, and a difference of 1 or 2% at full throttle can be two drivers in the same car."}
      </p>
    </>
  );
}

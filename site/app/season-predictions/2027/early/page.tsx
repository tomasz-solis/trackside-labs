import type { Metadata } from "next";
import { Chances } from "../../../../components/Chances.tsx";
import { RaceRows } from "../../../../components/RaceRows.tsx";
import styles from "../../../../components/Season.module.css";
import forecast from "../../../../forecasts/2027-01-01.json" with { type: "json" };
import { names } from "../../../../lib/data.ts";

export const metadata: Metadata = {
  title: "F1 2027 early season prediction: title chances and points",
  description: "Who wins the 2027 Formula 1 titles: the chance of every driver and team, and the points each can expect.",
};

type Line = (typeof forecast.drivers)[number];
/** Bars and ranges say more side by side, so drivers and teams each keep one scale. */
const top = (rows: readonly Line[], step: number) => ({ low: 0, high: Math.ceil(Math.max(...rows.map(({ high }) => high)) / step) * step });

function Points({ rows, scale }: { rows: readonly Line[]; scale: { low: number; high: number } }) {
  return (
    <RaceRows
      scale={scale}
      steps={5}
      unit={String}
      rows={rows.map(({ name, points, low, high }) => ({ name, by_round: {}, typical: { at: points, low, high }, number: String(points) }))}
    />
  );
}

function Numbers({ who, rows }: { who: string; rows: readonly Line[] }) {
  return (
    <table className={styles.table}>
      <thead>
        <tr>
          <th scope="col">{who}</th>
          <th scope="col" className={styles.number}>
            Title
          </th>
          <th scope="col" className={styles.number}>
            Points
          </th>
          <th scope="col" className={styles.number}>
            8 in 10
          </th>
        </tr>
      </thead>
      <tbody>
        {rows.map(({ name, title, points, low, high }) => (
          <tr key={name}>
            <th scope="row">{name}</th>
            <td className={styles.number}>{(100 * title).toFixed(1)}%</td>
            <td className={styles.number}>{points}</td>
            <td className={styles.number}>
              {low} to {high}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

const made = new Date(forecast.made).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });

/** 24 races and 10 sprints. */
const RACES = 34;

/** The season before its first race: title chances, then points. */
export default function SeasonPrediction() {
  const called = names();
  const drivers = forecast.drivers.map((row) => ({ ...row, name: called[row.name] ?? row.name }));
  const { teams } = forecast;
  const most = Math.max(...[...drivers, ...teams].map(({ title }) => title));
  return (
    <>
      <div className="opening">
        <div>
          <p className="event">Early 2027 season prediction</p>
          <h1>Verstappen and Antonelli start level</h1>
        </div>
        <div>
          <p className="lead">
            Each wins the title in one of four simulated seasons, ahead of Russell. Mercedes is the favourite team, but
            another team wins in 54 of 100.
          </p>
          <p className="state">Made on {made}, before any 2027 car has run. A second prediction follows after testing.</p>
        </div>
      </div>
      <section className="pair">
        <div>
          <h2>Drivers’ title</h2>
          <Chances who="Driver" rows={drivers} most={most} />
        </div>
        <div>
          <h2>Teams’ title</h2>
          <Chances who="Team" rows={teams} most={most} />
        </div>
      </section>
      <section className="part">
        <h2>How many points to expect</h2>
        <p className="finding">
          Antonelli averages more points than Verstappen, yet their title chances are equal. A very fast Mercedes puts
          Russell in contention too, and with fewer retirements and better race pace Russell can take the title.
        </p>
        <div className="pair">
          <div>
            <h3>Drivers</h3>
            <Points rows={drivers} scale={top(drivers, 100)} />
          </div>
          <div>
            <h3>Teams</h3>
            <Points rows={teams} scale={top(teams, 100)} />
          </div>
        </div>
        <p className="note">
          White mark and number: average points over the season, sprints included. White line: the points in 8 of 10 simulated
          seasons.
        </p>
      </section>
      <details>
        <summary>Every driver and team in numbers</summary>
        <div className="inside pair">
          <div>
            <Numbers who="Driver" rows={drivers} />
          </div>
          <div>
            <Numbers who="Team" rows={teams} />
          </div>
        </div>
      </details>
      <section className="part">
        <h2>How it is made, and how far to trust it</h2>
        <p>
          {(forecast.seasons * RACES) / 1e6} million simulated races: the 24 races and 10 sprints of 2027, run{" "}
          {forecast.seasons.toLocaleString("en-GB")} times and based on official qualifying and race results since 2010. Sprints
          give points to the top eight. Every car can retire, with the same 13% chance in each Grand Prix. Every team gets a
          different winter each time, as large as winters have been in the past. Drivers are rated against their teammates.
          Recent form counts most and a rookie season counts half, which is a judgement call.
        </p>
        <p style={{ marginTop: 12 }}>
          Tested on the last 11 seasons, each predicted only from the years before it, the champion was one of the top two
          names in 10 of them. The one it missed was Antonelli in 2026. The first name won 6 times. Of all drivers,
          81% ended the season with points inside the range predicted for them.
        </p>
      </section>
    </>
  );
}

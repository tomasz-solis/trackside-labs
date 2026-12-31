import { dayOf, timeOf } from "../lib/chart.ts";
import { raceOf } from "../lib/compare.ts";
import { gainFinding } from "../lib/findings.ts";
import type { RacePage } from "../lib/schema.ts";
import { Compare } from "./Compare.tsx";
import { Opening } from "./Opening.tsx";
import { Places } from "./Places.tsx";
import styles from "./TeamRaces.module.css";

const SESSIONS = { FP1: "Practice 1", FP2: "Practice 2", FP3: "Practice 3", SQ: "Sprint qualifying", SPRINT: "Sprint", Q: "Qualifying", R: "Race" };

/** A race without a result: who is predicted to win, the predicted order in qualifying, the race and any sprint, and when each session starts. */
export function RaceAhead({ page, names }: { page: RacePage; names: Record<string, string> }) {
  const predicted = (session: "SQ" | "SPRINT" | "Q" | "R") => page.forecasts.findLast((item) => item.session === session)?.rows;
  const [qualifying, result, sprintQualifying, sprint] = [predicted("Q"), predicted("R"), predicted("SQ"), predicted("SPRINT")];
  const sessions = Object.entries(SESSIONS)
    .flatMap(([code, name]) => (page.sessions[code] ? [{ name, start: page.sessions[code] }] : []))
    .sort((a, b) => a.start.localeCompare(b.start));
  return (
    <>
      <Opening page={page} names={names} />
      <section className="pair">
        {qualifying && result && (
          <div>
            <h2>From predicted qualifying to predicted race</h2>
            <p className="finding">{gainFinding(qualifying, result, names, true)}</p>
            <Compare race={raceOf(page)}>
              <Places from={{ title: "Qualifying", rows: qualifying }} to={{ title: "Race", rows: result }} names={names} />
            </Compare>
          </div>
        )}
        {sprintQualifying && sprint && (
          <div>
            <h2>From predicted sprint qualifying to predicted sprint</h2>
            <p className="finding">{gainFinding(sprintQualifying, sprint, names, true)}</p>
            <Compare race={raceOf(page)}>
              <Places from={{ title: "Sprint qualifying", rows: sprintQualifying }} to={{ title: "Sprint", rows: sprint }} names={names} />
            </Compare>
          </div>
        )}
        <div>
          <h2>When to watch</h2>
          <table className={styles.table}>
            <thead>
              <tr>
                <th scope="col">Session</th>
                <th scope="col">Day</th>
                <th scope="col">Start, UTC</th>
              </tr>
            </thead>
            <tbody>
              {sessions.map(({ name, start }) => (
                <tr key={name}>
                  <th scope="row">{name}</th>
                  <td>{dayOf(start)}</td>
                  <td>
                    <time dateTime={start}>{timeOf(start)}</time>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}

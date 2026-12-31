"use client";

import { useSyncExternalStore } from "react";
import { dayOf, timeOf } from "../lib/chart.ts";
import styles from "./TeamRaces.module.css";

const never = () => () => {};

/** When each session starts: in UTC on the finished page, then in the reader's own time. */
export function Schedule({ sessions }: { sessions: { name: string; start: string }[] }) {
  const place = useSyncExternalStore(never, () => Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC", () => "UTC");
  return (
    <table className={styles.table}>
      <thead>
        <tr>
          <th scope="col">Session</th>
          <th scope="col">Day</th>
          <th scope="col">Start, {place === "UTC" ? "UTC" : "your time"}</th>
        </tr>
      </thead>
      <tbody>
        {sessions.map(({ name, start }) => (
          <tr key={name}>
            <th scope="row">{name}</th>
            <td>{dayOf(start, place)}</td>
            <td>
              <time dateTime={start}>{timeOf(start, place)}</time>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

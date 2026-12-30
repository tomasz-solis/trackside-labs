"use client";

import { classified } from "../lib/compare.ts";
import type { Forecast, ResultRow } from "../lib/schema.ts";
import { useCompare } from "./Compare.tsx";
import { Landed } from "./Landed.tsx";

type Props = { forecast: Forecast; result: ResultRow[]; names: Record<string, string> };

/** The prediction against the finish, with the two drivers the reader compares in their colours. */
export function Predicted({ forecast, result, names }: Props) {
  const { race, picks } = useCompare();
  const finished = new Map(result.map((row) => [row.driver, row.position]));
  const out = new Set(race.cars.filter((car) => !classified(car)).map((car) => car.driver));
  return (
    <Landed
      rows={forecast.rows.map(({ driver, position }) => [driver, position, finished.get(driver) ?? null, out.has(driver)])}
      names={names}
      slot={(driver) => (driver === picks?.first ? "first" : driver === picks?.second ? "second" : undefined)}
    />
  );
}

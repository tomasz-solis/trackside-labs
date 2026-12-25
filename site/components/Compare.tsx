"use client";

import { createContext, useContext, useState, type ReactNode } from "react";
import { choices, choose, firstPicks, type Picks, type Race, type Slot } from "../lib/compare.ts";
import type { Car } from "../lib/schema.ts";
import { Boxes } from "./Boxes.tsx";

type Comparison = { race: Race; picks?: Picks; pick: (slot: Slot, driver: string) => void };

const Context = createContext<Comparison | null>(null);

/** Holds who is compared. Every chart inside follows the same choice. `about` starts as driver 1. */
export function Compare({ race, about, children }: { race: Race; about?: string; children: ReactNode }) {
  const [picks, setPicks] = useState(() => firstPicks(race, about));
  const pick = (slot: Slot, driver: string) => setPicks((now) => now && choose(race, now, slot, driver));
  return (
    <Context value={{ race, picks, pick }}>
      {/* The picker sticks to the top only as long as this box is on screen. */}
      <div>{children}</div>
    </Context>
  );
}

export function useCompare() {
  const comparison = useContext(Context);
  if (!comparison) throw new Error("this chart must sit inside <Compare>");
  const { race, picks } = comparison;
  const car = (slot: Slot): Car | undefined => race.cars.find((one) => one.driver === picks?.[slot]);
  return { ...comparison, benchmark: car("benchmark"), first: car("first"), second: car("second") };
}

const SLOTS: [slot: Slot, label: string][] = [
  ["first", "Driver 1"],
  ["second", "Driver 2"],
  ["benchmark", "Measured against"],
];

export function Picker() {
  const { race, picks, pick } = useCompare();
  if (!picks) return null;
  return (
    <Boxes
      legend="Drivers to compare"
      boxes={SLOTS.map(([slot, label]) => ({
        slot,
        label,
        value: picks[slot],
        options: choices(race, slot).map((car) => [car.driver, car.name] as const),
        onPick: (driver) => pick(slot, driver),
      }))}
    />
  );
}

import type { ReactNode } from "react";
import { raceOf } from "../lib/compare.ts";
import type { RacePage } from "../lib/schema.ts";
import { story } from "../lib/story.ts";
import { Compare, Picker } from "./Compare.tsx";
import { GapChart } from "./GapChart.tsx";
import { GapTable } from "./GapTable.tsx";

type Props = {
  page: RacePage;
  /** The last charts of the race, with the driver boxes still in view. */
  children?: ReactNode;
  /** What comes after them, where the boxes would seem to steer more than they do. */
  after?: ReactNode;
};

/** The charts of a finished race, which all follow one choice of drivers. */
export function RaceAccount({ page, children, after }: Props) {
  return (
    <Compare race={raceOf(page)} about={story(page).about}>
      {/* The boxes stay in view only as long as this part does. */}
      <div>
        <Picker />
        <GapChart />
        <section>
          <h2>{page.cars.some((car) => car.split) ? "Where every second went" : "Start, first lap and tyres"}</h2>
          <GapTable />
        </section>
        {children}
      </div>
      {after}
    </Compare>
  );
}

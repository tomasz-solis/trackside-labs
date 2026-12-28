import { Fragment } from "react";
import { raced } from "../lib/data.ts";
import type { SeasonPage } from "../lib/schema.ts";
import { covered } from "../lib/teams.ts";

type Props = { season: SeasonPage; page: (year: number) => string; has?: (season: SeasonPage) => boolean };

/** How much of the season a page covers, and the same page of every other season that `has` it. */
export function Covered({ season, page, has = () => true }: Props) {
  const others = raced().filter((one) => one.year !== season.year && has(one));
  return (
    <p className="state">
      {covered(season)} {others.length > 0 && "Also: "}
      {others.map(({ year }) => (
        <Fragment key={year}>
          <a href={page(year)}>{year}</a>{" "}
        </Fragment>
      ))}
    </p>
  );
}

import { classified } from "../lib/compare.ts";
import { predictionFinding } from "../lib/findings.ts";
import type { RacePage, SeasonPage } from "../lib/schema.ts";
import { Predicted } from "./Predicted.tsx";

/** What we predicted after qualifying, against the result. */
export function ForecastCheck({ page, season }: { page: RacePage; season: SeasonPage }) {
  const forecast = page.forecasts.find((item) => item.session === "R" && item.after === "Q");
  return (
    <>
      <h2>What we predicted, and what happened</h2>
      {forecast ? (
        <>
          <p className="finding">
            {predictionFinding(forecast.rows, page.cars.filter(classified))} Over the season, our favourite won{" "}
            {season.favourites_won} of {season.favourites_named} races.
          </p>
          <Predicted forecast={forecast} result={page.results.R ?? []} names={season.names} />
        </>
      ) : (
        <p className="finding">{page.no_forecast_reason ?? "No forecast was saved between qualifying and the race."}</p>
      )}
    </>
  );
}

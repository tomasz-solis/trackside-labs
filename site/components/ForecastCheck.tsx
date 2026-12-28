import { classified } from "../lib/compare.ts";
import { predictionFinding } from "../lib/findings.ts";
import type { RacePage, SeasonPage } from "../lib/schema.ts";
import { lastPrediction } from "../lib/story.ts";
import { Predicted } from "./Predicted.tsx";

/** The last prediction before the race, against the result. */
export function ForecastCheck({ page, season }: { page: RacePage; season: SeasonPage }) {
  const forecast = lastPrediction(page);
  return (
    <>
      <h2>Prediction against result</h2>
      {forecast ? (
        <>
          <p className="finding">
            {predictionFinding(forecast.rows, page.cars.filter(classified))} Over the season, the predicted winner won{" "}
            {season.favourites_won} of {season.favourites_named} races. <a href={`/accuracy/${season.year}`}>Every prediction this season</a>
          </p>
          <Predicted forecast={forecast} result={page.results.R ?? []} names={season.names} />
        </>
      ) : (
        <p className="finding">{page.no_forecast_reason}</p>
      )}
    </>
  );
}

/**
 * What each model version changed, in plain words, oldest first. Taken from docs/MODEL_LEDGER.md and, before 3.0, from
 * the commits that raised the number. A new version in config/default.yaml needs a line here; a test checks it.
 */
export const VERSIONS: readonly (readonly [version: string, what: string])[] = [
  ["2.0", "The first version with a number."],
  ["2.1", "Team gaps in seconds. The race leans a little less on the grid."],
  ["2.2", "Qualifying follows each driver's form this season."],
  ["2.3", "Practice moves the prediction less. Recent races count more."],
  ["2.4", "Fixes, among them car pace that counted twice in qualifying."],
  ["3.0", "Measured race pace for each team. A place is gained only by a completed pass."],
  ["3.1", "The middle of a driver's simulated finishes sets the race order, not the average."],
  ["3.2", "Qualifying knows which cars suit which track."],
  ["3.3", "Braking left out: the data was not reliable."],
  ["3.4", "On sprint weekends, sprint qualifying counts for most of qualifying."],
  ["3.5", "Wider ranges around each predicted finish."],
  ["3.6", "No more corrections for past misses of a driver."],
  ["3.7", "The races so far set how much the grid counts."],
  ["3.8", "A model learned from this season's races sets the qualifying order."],
  ["3.9", "No more extra places for drivers who barely move from the grid."],
  ["3.10", "Before practice, the qualifying model no longer fills in practice pace."],
  ["3.11", "In the first four races of a season, half of the predicted qualifying order comes from the last practice."],
];

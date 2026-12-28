import { dayOf } from "../lib/chart.ts";
import { begun, names, upcoming } from "../lib/data.ts";
import styles from "./NextRace.module.css";

/** The way from home to every race without a result: the next one, or one just run that is still being measured. */
export function NextRace() {
  const called = names();
  return upcoming().map(({ slug, place, date, favourite }) => (
    <a key={slug} className={styles.bar} href={`/races/${slug}`}>
      <span>{begun(slug) ? "Result to come" : "Next race"}</span>
      <strong>{place}</strong>, {dayOf(date)}.{favourite && ` Predicted winner: ${called[favourite] ?? favourite}.`}
    </a>
  ));
}

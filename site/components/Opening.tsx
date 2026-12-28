import type { RacePage } from "../lib/schema.ts";
import { story } from "../lib/story.ts";

/** The finding of a race page, in words. On `home` it also leads to that page and says what the site is. */
export function Opening({ page, names, home }: { page: RacePage; names?: Record<string, string>; home?: boolean }) {
  const { headline, lead } = story(page, names);
  return (
    <div className="opening">
      <h1>{headline}</h1>
      <div>
        <p className="lead">{lead}</p>
        <p className="state">
          {page.place}, round {page.round} of {page.year}. {page.state_reason}{" "}
          {home && <a href={`/races/${page.slug}`}>The whole race</a>}
        </p>
        {home && <p className="state">Trackside Labs shows where every race was won and lost, in seconds, beside what was predicted.</p>}
      </div>
    </div>
  );
}

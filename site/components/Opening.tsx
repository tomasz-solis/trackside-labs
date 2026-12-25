import type { RacePage } from "../lib/schema.ts";
import { story } from "../lib/story.ts";

/** The finding of a race page, in words. */
export function Opening({ page }: { page: RacePage }) {
  const { headline, lead } = story(page);
  return (
    <div className="opening">
      <h1>{headline}</h1>
      <div>
        <p className="lead">{lead}</p>
        <p className="state">
          {page.place}, round {page.round} of {page.year}. {page.state_reason}
        </p>
      </div>
    </div>
  );
}

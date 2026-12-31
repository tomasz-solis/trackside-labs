import { ImageResponse } from "next/og";
import type { ReactNode } from "react";
import { percent, around, running, signed } from "../../../lib/chart.ts";
import { classified, finalGap, splitTo } from "../../../lib/compare.ts";
import { names, race, seasons } from "../../../lib/data.ts";
import type { RacePage } from "../../../lib/schema.ts";
import { SIZE } from "../../../lib/sharing.ts";
import { lastPrediction, story } from "../../../lib/story.ts";

// The pictures link previews show: one per race and one for every other page. Drawn at build time.
export const dynamic = "force-static";
export const dynamicParams = false;

export function generateStaticParams() {
  const races = seasons().flatMap(({ races, upcoming }) => [...races, ...upcoming]);
  return ["site", ...races.map(({ slug }) => slug)].map((name) => ({ file: `${name}.png` }));
}

const [PETROL, CHALK, MUTED, PINK, HAIRLINE] = ["#0c2b31", "#e4eeea", "#9dbab6", "#ff7ab0", "#2c565d"];

/** The site's fonts as TrueType, which the drawing library needs. next/font only gives WOFF2. */
async function font(name: string, weight: 600 | 800) {
  const read = async (url: string) => {
    const answer = await fetch(url);
    if (!answer.ok) throw new Error(`${url} answered ${answer.status}`);
    return answer;
  };
  const css = await (await read(`https://fonts.googleapis.com/css2?family=${name.replaceAll(" ", "+")}:wght@${weight}`)).text();
  const [, url] = css.match(/url\((https:\/\/fonts\.gstatic\.com\/[^)]+\.ttf)\)/) ?? [];
  if (!url) throw new Error(`No TrueType file for ${name}`);
  return { name, weight, style: "normal" as const, data: await (await read(url)).arrayBuffer() };
}
let fonts: Promise<Awaited<ReturnType<typeof font>>[]> | undefined;

/** How the gap of the second car to the winner adds up. */
function Split({ page }: { page: RacePage }) {
  const [winner, second] = page.cars.filter(classified);
  const split = winner && second && splitTo(second, winner, page.laps ?? 0);
  const gap = winner && second && finalGap(second, winner, page.laps ?? 0);
  if (!split || gap === undefined) return null;
  const parts = [["Opening lap", split.opening], ["Stops and safety cars", split.stops], ["Racing laps", split.racing]] as const;
  const steps = running(parts.map(([, value]) => value));
  const scale = around([gap, ...steps.flat()], 0);
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div style={{ display: "flex", color: MUTED }}>{`How ${second.name}’s gap to ${winner.name} adds up, in seconds`}</div>
      {parts.map(([name, value], index) => {
        const [from, to] = steps[index]!;
        const [left, right] = [Math.min(from, to), Math.max(from, to)].map((at) => Number.parseFloat(percent(at, scale)));
        return (
          <div key={name} style={{ display: "flex", alignItems: "center" }}>
            <div style={{ display: "flex", width: 290 }}>{name}</div>
            <div style={{ display: "flex", width: 640, height: 26, borderBottom: `1px solid ${HAIRLINE}` }}>
              <div style={{ marginLeft: 6.4 * left!, width: Math.max(3, 6.4 * (right! - left!)), height: 22, background: PINK }} />
            </div>
            <div style={{ display: "flex", width: 150, justifyContent: "flex-end" }}>{signed(value)}</div>
          </div>
        );
      })}
    </div>
  );
}

function Predicted({ page }: { page: RacePage }) {
  const rows = lastPrediction(page)?.rows.slice(0, 5);
  if (!rows?.length) return null;
  const called = names();
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div style={{ display: "flex", color: MUTED }}>Predicted race order</div>
      <div style={{ display: "flex", gap: 36, fontSize: 32 }}>
        {rows.map(({ driver, position }) => (
          <div key={driver} style={{ display: "flex", gap: 10 }}>
            <span style={{ color: MUTED }}>{position}</span>
            <span>{called[driver] ?? driver}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

const Helmet = () => (
  <svg width="64" height="64" viewBox="0 0 64 64" fill="none">
    <path fill={CHALK} d="M32 2C53 2 62 17 62 34c0 17-8 28-20 28H22C10 62 2 51 2 34 2 17 11 2 32 2z" />
    <path fill={PINK} stroke={PETROL} strokeWidth="5" strokeLinejoin="round" d="M9 23Q32 15.500 55 23q2 11-2.500 22.500-20.500 5.500-41 0Q7 34 9 23z" />
    <path stroke={PETROL} strokeWidth="5" strokeLinecap="round" strokeLinejoin="round" d="M18 37.500l6-9 6 9h4l6.500-11 6 11" />
  </svg>
);

export async function GET(_request: Request, { params }: { params: Promise<{ file: string }> }) {
  const slug = (await params).file.replace(/\.png$/, "");
  const page = slug === "site" ? undefined : race(slug);
  const about = page ? `${page.race} ${page.year}` : "";
  const headline = page ? story(page, names()).headline : "Where every F1 race was won and lost";
  // One line when that stays large enough to read, else two even ones.
  const fits = Math.min(116, Math.floor(1080 / (headline.length * 0.43)));
  const size = fits < 70 ? 96 : fits;
  const detail: ReactNode = page ? page.cars.length ? <Split page={page} /> : <Predicted page={page} /> : (
    <div style={{ display: "flex", fontSize: 36 }}>In seconds, beside what was predicted.</div>
  );
  fonts ??= Promise.all([font("Sofia Sans", 600), font("Sofia Sans Extra Condensed", 800)]);
  return new ImageResponse(
    (
      <div
        style={{
          display: "flex", flexDirection: "column", justifyContent: "space-between", width: "100%", height: "100%",
          padding: "44px 60px 36px", background: PETROL, color: CHALK, fontFamily: "Sofia Sans", fontSize: 28,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 18 }}>
          <Helmet />
          <span style={{ fontFamily: "Sofia Sans Extra Condensed", fontSize: 44 }}>Trackside Labs</span>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <div style={{ display: "flex", color: MUTED, fontSize: 34 }}>{about}</div>
          <div style={{ display: "flex", fontFamily: "Sofia Sans Extra Condensed", fontSize: size, lineHeight: 0.95, textWrap: "balance" }}>{headline}</div>
        </div>
        {detail}
        <div style={{ display: "flex", justifyContent: "space-between", color: MUTED, fontSize: 22 }}>
          <span>tracksidelabs.com</span>
          <span>Timing data: OpenF1 (CC BY-NC-SA 4.0) and FastF1</span>
        </div>
      </div>
    ),
    { ...SIZE, fonts: await fonts },
  );
}

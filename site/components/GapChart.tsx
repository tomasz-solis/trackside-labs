"use client";

import { around, percent, segments, spread, ticks, tyreAfter } from "../lib/chart.ts";
import { finalGap, gapInWords, gapsTo, NOT_SHOWN, resultTo } from "../lib/compare.ts";
import { useCompare } from "./Compare.tsx";
import styles from "./GapChart.module.css";
import { Cursor, Slider, useScrub, type Reading } from "./Scrub.tsx";
import { TyreDot, TyreKey } from "./Tyres.tsx";

/** Room for one name at a line end, in percent of the chart's height. */
const NAME = 4.6;
/** Share of the range left free above and below the lines, for the "ahead" and "behind" labels. */
export const ROOM = 0.09;

/** Seconds to the benchmark on every lap, for the two chosen drivers. */
export function GapChart() {
  const { race, benchmark, first, second } = useCompare();
  const { laps } = race;
  const { at, setAt, pointer } = useScrub(laps ?? 1);
  if (!laps || !benchmark || !first || !second) {
    const reason = race.cars.find((car) => car.why_not)?.why_not ?? "the lap times are not in yet";
    return <p className={styles.missing}>No gap chart for this race: {reason}.</p>;
  }
  const lines = [
    { car: benchmark, style: styles.benchmark, gaps: gapsTo(benchmark, benchmark, laps) },
    { car: second, style: styles.second, gaps: gapsTo(second, benchmark, laps) },
    { car: first, style: styles.first, gaps: gapsTo(first, benchmark, laps) },
  ];
  const scale = around(lines.flatMap((line) => line.gaps.filter((gap) => gap !== null)), 3, ROOM);
  const height = scale.high - scale.low;
  const across = { low: 1, high: laps };
  const ends = lines
    .map((line) => ({
      ...line,
      result: resultTo(line.car, benchmark, laps),
      end: finalGap(line.car, benchmark, laps) ?? line.gaps.findLast((gap) => gap !== null) ?? 0,
    }))
    .sort((a, b) => a.end - b.end);
  const labels = spread(ends.map(({ end }) => parseFloat(percent(end, scale))), NAME, 98);
  const known = ends.filter(({ car, result }) => car !== benchmark && result !== NOT_SHOWN);
  const summary = known.map(({ car, result }) => `${car.name} ${result}`);

  const lap = at ?? laps;
  const reading: Reading = {
    title: `Lap ${lap}`,
    rows: [lines[2]!, lines[1]!].map(({ car, gaps }, index) => {
      const gap = gaps[lap - 1];
      return {
        slot: index ? "second" : "first",
        name: car.name,
        text: gapInWords(gap),
        top: typeof gap === "number" ? percent(gap, scale) : undefined,
      };
    }),
    notes: [
      ...lines.filter(({ car }) => car.pit_laps.includes(lap)).map(({ car }) => `${car.name} stops`),
      ...(race.neutral_laps.includes(lap) ? ["Safety car, virtual safety car or red flag"] : []),
    ],
  };
  const tops = reading.rows.flatMap((row) => (row.top ? [parseFloat(row.top)] : []));
  const low = tops.length > 0 && tops.reduce((sum, top) => sum + top, 0) / tops.length < 50;

  return (
    <figure className={styles.figure}>
      <div className={styles.plot} {...pointer}>
        <svg
          viewBox={`1 ${scale.low} ${laps - 1} ${height}`}
          preserveAspectRatio="none"
          role="img"
          aria-label={`Seconds to ${benchmark.name} on every lap.${summary.length ? ` At the end: ${summary.join(", ")}.` : ""}`}
        >
          {race.neutral_laps.map((lap) => (
            <rect key={lap} x={lap - 1} y={scale.low} width={1.03} height={height} />
          ))}
          {lines.map(({ car, style, gaps }) => (
            <g key={style} className={style}>
              {segments(gaps).map((part) => (
                <polyline key={`${car.driver}${part[0]![0]}`} points={part.map((point) => point.join(",")).join(" ")} />
              ))}
            </g>
          ))}
        </svg>
        {ticks(scale).map((gap) => (
          <span
            key={gap}
            className={gap === 0 ? `${styles.gap} ${styles.zero}` : styles.gap}
            style={{ top: percent(gap, scale) }}
          >
            <b>{Math.abs(gap)} s</b>
          </span>
        ))}
        {Array.from({ length: Math.ceil(laps / 10) - 1 }, (_, index) => (index + 1) * 10).map((lap) => (
          <span key={lap} className={lap % 20 ? styles.oddLap : styles.lap} style={{ left: percent(lap, across) }}>
            Lap {lap}
          </span>
        ))}
        {lines.flatMap(({ car, gaps }) =>
          car.pit_laps.map((lap) => {
            const set = tyreAfter(car, lap);
            const gap = gaps[lap - 1];
            if (!set || gap === null || gap === undefined) return null;
            const title = `${car.name}, lap ${lap}: ${set.compound?.toLowerCase() ?? "unrecorded"} tyres`;
            return (
              <TyreDot
                key={`${car.driver}${lap}`}
                set={set}
                title={title}
                left={percent(lap, across)}
                top={percent(gap, scale)}
              />
            );
          }),
        )}
        {ends.map(({ car, style, result }, index) => (
          <span key={style} className={`${styles.end} ${style}`} style={{ top: `${labels[index]}%` }}>
            <b>{car.name}</b>
            {/* "Out, 29 laps" is only "Out" here: there is no room, and the table has the laps. */}
            {summary.includes(`${car.name} ${result}`) && ` ${result.split(",")[0]}`}
          </span>
        ))}
        <span className={styles.ahead}>Ahead of {benchmark.name}</span>
        <span className={styles.behind}>Behind {benchmark.name}</span>
        {at !== null && <Cursor left={percent(at, across)} low={low} reading={reading} />}
      </div>
      <div className={styles.slide}>
        <Slider label="Lap" count={laps} at={at} reading={reading} onPick={setAt} />
      </div>
      <figcaption className={styles.key}>
        <span>Seconds to {benchmark.name} on every lap. Point at the chart or drag the handle to read any lap.</span>
        <TyreKey />
        {race.neutral_laps.length > 0 && (
          <span>
            <i className={styles.swatch} aria-hidden="true" />
            Safety car, virtual safety car or red flag
          </span>
        )}
      </figcaption>
    </figure>
  );
}

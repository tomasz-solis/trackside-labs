const SHELL = "M9 43C2 26 8 6 33 5c15-.500 24 8 27 20l3 15c1 9-4 14-12 15l-25 2C16 58 12 51 9 43z";
/** Left edge, top and bottom of each bar: rear wing, body, front wing. */
const BARS = [
  [2, 9, 26],
  [10, 12, 26],
  [35.5, 21, 48],
  [43.5, 33, 48],
  [51.5, 33, 48],
  [59.5, 32, 48],
  [67.5, 35.5, 48],
  [101, 39, 49.5],
] as const;

/** A race car made of chart bars, with our driver in it. It shows no data, so it never sits among the charts. */
export function DataCar() {
  return (
    <svg viewBox="0 0 109 56" fill="none" aria-hidden="true">
      {BARS.map(([x, top, bottom]) => (
        <rect key={x} x={x} y={top} width="6" height={bottom - top} rx="1.200" fill="var(--chalk)" />
      ))}
      <g transform="translate(37.500 3) scale(.47)" strokeLinejoin="round">
        <path d={SHELL} fill="var(--petrol)" stroke="var(--petrol)" strokeWidth="13" />
        <path d={SHELL} fill="var(--chalk)" />
        <path d="M12 27C15 15 26 9.500 43 10.500" stroke="var(--pink)" strokeWidth="5" strokeLinecap="round" />
        <path
          d="M62 24L33 17.500C22 16 18 37 30 39l35 3.500z"
          fill="var(--pink)"
          stroke="var(--petrol)"
          strokeWidth="4.500"
        />
        <path d="M30 32l6-6 5 5 6-8 5 8 5-3" stroke="var(--petrol)" strokeWidth="4.200" strokeLinecap="round" />
      </g>
      <circle cx="19" cy="41" r="8.500" stroke="var(--chalk)" strokeWidth="7" />
      <circle cx="87.500" cy="42.500" r="7" stroke="var(--chalk)" strokeWidth="6.500" />
      <path d="M0 54.500h109" stroke="var(--hairline)" />
    </svg>
  );
}

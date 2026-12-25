import next from "eslint-config-next/core-web-vitals";
import typescript from "eslint-config-next/typescript";

const config = [
  { ignores: [".next/", "out/", "next-env.d.ts", "lib/schema.ts"] },
  ...next,
  ...typescript,
  // Plain links: pages are static files, and page swaps by script come up blank in Windows builds.
  { rules: { "@next/next/no-html-link-for-pages": "off" } },
];

export default config;

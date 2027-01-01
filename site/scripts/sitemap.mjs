// Runs after `next build`. Sends a short address someone may type, such as /teams, to the page the main
// menu opens, and lists every finished page that search engines may show, by the address the
// page itself gives as its own, with the day its data last changed. A page that asks not to be indexed
// stays out. The sample races have no such day.
import { globSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const folder = process.env.SITE_DATA;
const files = folder ? JSON.parse(readFileSync(join(folder, "manifest.json"), "utf8")).files : {};

/** The data a page is made of: a race, two drivers, a season, or a dated forecast. Home shows every season. */
function changed(address) {
  const [section, name, view] = new URL(address).pathname.split("/").slice(1);
  if (folder && section === "season-predictions") return `<lastmod>${globSync("forecasts/*.json").sort().at(-1).slice(-15, -5)}</lastmod>`;
  const from = section === "races" ? `races/${name}` : view === "drivers" ? `drivers/${name}` : `seasons/${name ?? section}`;
  const times = Object.entries(files)
    .filter(([key]) => key === from || (!section && key.startsWith("seasons/")))
    .map(([, { path }]) => statSync(join(folder, path)).mtimeMs);
  const last = Math.max(0, ...times);
  return last ? `<lastmod>${new Date(last).toISOString().slice(0, 10)}</lastmod>` : "";
}

const addresses = globSync("out/**/*.html")
  .map((file) => readFileSync(file, "utf8"))
  .filter((html) => !/<meta name="robots" content="noindex/.test(html))
  .map((html) => html.match(/<link rel="canonical" href="([^"]+)"/)[1])
  .sort();

writeFileSync(
  "out/sitemap.xml",
  `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${addresses.map((address) => `<url><loc>${address}</loc>${changed(address)}</url>`).join("\n")}
</urlset>
`,
);

const [menu] = readFileSync("out/index.html", "utf8").match(/<nav aria-label="Main">.*?<\/nav>/s);
const short = [...menu.matchAll(/href="((\/[a-z-]+)\/[^"]+)"/g)].flatMap(([, page, section]) => [`${section} ${page} 302`, `${section}/ ${page} 302`]);
// The season alone leads to its newest prediction. The last one is where the early page stood on 1 January 2027.
const [season] = menu.match(/\/season-predictions\/\d+\/[^"]+/);
for (const from of [season.replace(/\/[^/]+$/, ""), "/predictions/2027"]) short.push(`${from} ${season} 302`, `${from}/ ${season} 302`);
writeFileSync("out/_redirects", `${short.join("\n")}\n`);

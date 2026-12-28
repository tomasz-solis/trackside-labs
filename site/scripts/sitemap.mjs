// Runs after `next build`. Lists every finished page that search engines may show, by the address the
// page itself gives as its own. A page that asks not to be indexed stays out.
import { globSync, readFileSync, writeFileSync } from "node:fs";

const addresses = globSync("out/**/*.html")
  .map((file) => readFileSync(file, "utf8"))
  .filter((html) => !/<meta name="robots" content="noindex/.test(html))
  .map((html) => html.match(/<link rel="canonical" href="([^"]+)"/)[1])
  .sort();

writeFileSync(
  "out/sitemap.xml",
  `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${addresses.map((address) => `<url><loc>${address}</loc></url>`).join("\n")}
</urlset>
`,
);

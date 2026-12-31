/** What a page is about, in the words search engines read (schema.org). Readers do not see it. */
export function ForSearch({ about }: { about: { "@type": string } & Record<string, unknown> }) {
  // "<" is escaped, so no value can end the script.
  const code = JSON.stringify({ "@context": "https://schema.org", ...about }).replaceAll("<", "\\u003c");
  return <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: code }} />;
}

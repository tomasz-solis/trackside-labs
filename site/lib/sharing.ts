import type { Metadata } from "next";

export const SITE = "https://www.tracksidelabs.com";
/** The size link previews ask for. */
export const SIZE = { width: 1200, height: 630 };

/** What a shared link shows: a title and one of the pictures of app/share. "./" is the page itself. */
export const shared = (picture: string, alt: string, title?: string): NonNullable<Metadata["openGraph"]> => ({
  siteName: "Trackside Labs",
  type: "website",
  url: "./",
  ...(title && { title }),
  images: [{ url: `/share/${picture}.png`, alt, ...SIZE }],
});

/** The way to a page, for search engines. The last step is the page itself. */
export const trail = (steps: readonly (readonly [name: string, path: string])[]) => ({
  "@type": "BreadcrumbList",
  itemListElement: steps.map(([name, path], index) => ({ "@type": "ListItem", position: index + 1, name, item: SITE + path })),
});

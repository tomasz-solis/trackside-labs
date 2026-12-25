import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

test("the site uses exactly the colours in DESIGN.md", () => {
  const design = readFileSync("../DESIGN.md", "utf8").match(/^colors:\r?\n((?: {2}.+\r?\n)+)/m)![1]!;
  const css = readFileSync("app/globals.css", "utf8");
  const wanted = [...design.matchAll(/([\w-]+): "(#\w+)"/g)].map(([, name, hex]) => [name, hex]);
  const used = [...css.matchAll(/--([\w-]+): (#\w+);/g)].map(([, name, hex]) => [name, hex]);
  assert.ok(wanted.length > 10);
  assert.deepEqual(used.sort(), wanted.sort());
});

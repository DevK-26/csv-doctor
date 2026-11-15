// Fails (exit 1) when a benchmark number in the root README.md disagrees with the
// generated report it cites under services/engine/benchmarks/results/.
//
//   node scripts/check-readme-benchmarks.mjs [README path]     (npm run check-readme)
//
// Scope: the README's "## Benchmarks" section, one "### ..." subsection at a time,
// against the report(s) that subsection links to.
//   1. Tables: every table must be a cell-for-cell copy of some columns and rows of
//      one table in the report (columns matched by header, rows by their first cell).
//   2. Everything else: every number in the subsection's heading, text and commands
//      must occur, written the same way, somewhere in the report.
// Values are compared as text and never rounded: "1.000" does not match "1.0000".
// The reports are the source of truth (CLAUDE.md rule 3); this script only reads.
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(here, "../../..");
const README = resolve(process.argv[2] ?? resolve(ROOT, "README.md"));
const SECTION = "## Benchmarks";
const REPORT_LINK = /\]\((?:\.\/)?(services\/engine\/benchmarks\/results\/[\w.-]+\.md)\)/g;
// A number as written: digits, optional thousands commas, decimals, exponent. The
// lookbehind skips digits glued to a word or a dot: the 1 in "F1", hashes, "v2".
const NUMBER = /(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?/g;

const stripMd = (s) => s.replace(/\*\*/g, "").replace(/`/g, "").trim();
const cells = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map(stripMd);
const numbers = (text) => text.match(NUMBER) ?? [];
const isFence = (line) => line.trimStart().startsWith("```");

/** Something the check cannot work with at all (missing section, unreadable report). */
function fail(message) {
  console.error(`check-readme: ${message}`);
  process.exit(1);
}

/** Split markdown into its tables ({headers, rows}, outside code fences) and the remaining text. */
function parse(text, where) {
  const tables = [], rest = [];
  let fenced = false, block = [];
  const flush = () => {
    if (block.length === 0) return;
    if (block.length < 3 || !/^[\s|:-]+$/.test(block[1])) {
      fail(`malformed table in ${where}: ${block[0].trim()}`);
    }
    tables.push({ headers: cells(block[0]), rows: block.slice(2).map(cells) });
    block = [];
  };
  for (const line of text.split("\n")) {
    if (isFence(line)) fenced = !fenced;
    if (!fenced && line.trimStart().startsWith("|")) {
      block.push(line);
    } else {
      flush();
      rest.push(line);
    }
  }
  flush();
  return { tables, rest: rest.join("\n") };
}

/** The README's Benchmarks section as [{title, text}], split at "### " headings. */
function subsections(readme) {
  const lines = readme.split("\n");
  const start = lines.findIndex((l) => l.trim() === SECTION);
  if (start < 0) fail(`${README} has no "${SECTION}" section`);
  const subs = [{ title: "(text before the first ### heading)", lines: [] }];
  let fenced = false;
  for (const line of lines.slice(start + 1)) {
    if (isFence(line)) fenced = !fenced;
    if (!fenced && line.startsWith("## ")) break;
    if (!fenced && line.startsWith("### ")) subs.push({ title: line.slice(4).trim(), lines: [] });
    subs.at(-1).lines.push(line);
  }
  return subs.map((s) => ({ title: s.title, text: s.lines.join("\n") }));
}

const reports = new Map();
function report(path) {
  if (!reports.has(path)) {
    let text;
    try {
      text = readFileSync(resolve(ROOT, path), "utf8");
    } catch {
      fail(`the README links to ${path}, which cannot be read`);
    }
    reports.set(path, { name: path.split("/").pop(), tables: parse(text, path).tables, numbers: new Set(numbers(text)) });
  }
  return reports.get(path);
}

const problems = [];
let cellsChecked = 0, numbersChecked = 0;

for (const sub of subsections(readFileSync(README, "utf8"))) {
  const say = (message) => problems.push(`"${sub.title}": ${message}`);
  const cited = [...new Set([...sub.text.matchAll(REPORT_LINK)].map((m) => m[1]))].map(report);
  const names = cited.map((r) => r.name).join(", ");
  const { tables, rest } = parse(sub.text, `README subsection "${sub.title}"`);
  const loose = numbers(rest);

  if (cited.length === 0) {
    if (tables.length || loose.length) {
      say("contains numbers but links to no report under services/engine/benchmarks/results/");
    }
    continue;
  }
  for (const table of tables) {
    const source = cited.flatMap((r) => r.tables)
      .find((t) => table.headers.every((h) => t.headers.includes(h)));
    if (!source) {
      say(`no table in ${names} has the columns ${table.headers.join(" | ")}`);
      continue;
    }
    for (const row of table.rows) {
      const measured = source.rows.find((r) => r[0] === row[0]);
      if (!measured) {
        say(`table row "${row[0]}" is not in ${names}`);
        continue;
      }
      table.headers.forEach((header, i) => {
        const expected = measured[source.headers.indexOf(header)];
        if (row[i] === expected) cellsChecked++;
        else say(`row "${row[0]}", column "${header}": README has "${row[i]}", ${names} has "${expected}"`);
      });
    }
  }
  for (const n of loose) {
    if (cited.some((r) => r.numbers.has(n))) numbersChecked++;
    else say(`the number ${n} does not appear in ${names}`);
  }
}

// A renamed heading or a table moved out of the section must not turn into a silent pass.
if (cellsChecked === 0) problems.push(`no benchmark table was found under "${SECTION}"`);

if (problems.length) {
  console.error(`README benchmark numbers disagree with the benchmark reports (${problems.length} problem(s)):`);
  for (const p of problems) console.error(`  - ${p}`);
  console.error("The reports are the source of truth: fix README.md, do not edit the reports by hand.");
  process.exit(1);
}
console.log(
  `README benchmark numbers match the reports: ${cellsChecked} table cells and ${numbersChecked} other numbers ` +
  `checked against ${[...reports.values()].map((r) => r.name).sort().join(", ")}.`,
);

import type { Analysis } from "../../lib/engine";
import { int } from "../../lib/format";

/**
 * Plain-English summary written directly from the engine's facts_pack. No language model is
 * involved: each sentence is a template filled with values the engine computed.
 */
export function summaryLines(a: Analysis): string[] {
  const f = a.facts_pack;
  const lines: string[] = [];

  lines.push(
    `The file has ${int(f.rows)} rows and ${f.cols} columns, and scores ${f.health_score}/100. ` +
      (f.score_reasons.length ? `Points were deducted for: ${f.score_reasons.join("; ")}.` : "Nothing was deducted."),
  );

  const gappy = f.columns.filter((c) => c.missing_pct > 0).sort((x, y) => y.missing_pct - x.missing_pct);
  lines.push(
    gappy.length
      ? `${f.missing_pct}% of all cells are missing; the emptiest columns are ` +
          gappy.slice(0, 3).map((c) => `${c.name} (${c.missing_pct}%)`).join(", ") + "."
      : "No cells are missing.",
  );

  const an = f.anomalies;
  if (an.skipped) {
    lines.push(`Anomaly detection was skipped: ${an.reason}.`);
  } else if (!an.flagged_count) {
    lines.push(`No unusual rows were flagged among the ${int(an.rows_scored ?? 0)} rows scored.`);
  } else {
    const top = an.rows?.[0];
    lines.push(
      `${an.flagged_count} of ${int(an.rows_scored ?? 0)} rows (${an.flagged_pct}%) look unusual. ` +
        (top ? `The strongest is file line ${top.line_number}: ${top.reasons[0]}.` : ""),
    );
  }

  const dr = f.drift;
  if (dr.skipped) {
    lines.push(`Drift detection was skipped: ${dr.reason}.`);
  } else {
    const drifted = (dr.columns ?? []).filter((c) => c.drifted).map((c) => c.column);
    lines.push(
      (drifted.length
        ? `Between the first and second half of the file (by ${dr.time_column}), ${drifted.join(", ")} changed.`
        : `No column changed between the first and second half of the file (by ${dr.time_column}).`) +
        (dr.change_points?.length ? ` ${dr.change_points[0].reason}.` : ""),
    );
  }

  const rel = f.relations;
  lines.push(
    rel.duplicate_groups
      ? `${rel.duplicate_groups} group(s) of duplicate rows were found, with ${int(rel.duplicate_rows)} surplus row(s) beyond the first of each group ` +
          `(${rel.exact_groups} exact, ${rel.near_groups} near-match${rel.low_confidence_groups ? `, ${rel.low_confidence_groups} low-confidence` : ""}).`
      : "No duplicate rows or near-duplicates were found.",
  );
  return lines;
}

export default function Summary({ analysis }: { analysis: Analysis }) {
  return (
    <section>
      <h2>Summary</h2>
      <div className="card">
        {summaryLines(analysis).map((l, i) => <p key={i} style={{ margin: i ? "8px 0 0" : 0 }}>{l}</p>)}
        <p className="muted" style={{ margin: "12px 0 0" }}>
          Written from the engine&apos;s computed facts with fixed templates; no language model is involved.
        </p>
      </div>
    </section>
  );
}

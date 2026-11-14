import type { Report } from "../../lib/engine";
import { cell, int } from "../../lib/format";

const STAT_KEYS = ["min", "median", "mean", "max"] as const;

export default function HealthSection({ report }: { report: Report }) {
  const { profile } = report;
  return (
    <section>
      <h2>Health Score</h2>
      <div className="card">
        <div className="score">
          <span className="score-num">{report.health_score}</span>
          <span>/ 100 · {int(profile.rows)} rows × {profile.cols} columns · {profile.missing_pct}% of cells missing ·{" "}
            {int(profile.duplicate_rows)} duplicate rows ({profile.duplicate_pct}%)</span>
        </div>
        <h3 style={{ marginTop: 16 }}>Why this score</h3>
        {report.score_reasons.length === 0 ? (
          <p style={{ margin: 0 }}>No deductions: the engine found nothing to subtract points for.</p>
        ) : (
          <ul className="plain">
            {report.score_reasons.map((r) => <li key={r}>{r}</li>)}
          </ul>
        )}
      </div>

      <h3 style={{ marginTop: 20 }}>Columns</h3>
      <div className="card table-scroll">
        <table className="data">
          <thead>
            <tr>
              <th>Column</th><th>Type</th><th>Missing</th><th>Unique</th>
              {STAT_KEYS.map((k) => <th key={k}>{k}</th>)}
              <th>Top values</th>
            </tr>
          </thead>
          <tbody>
            {profile.columns.map((c) => (
              <tr key={c.name}>
                <td><b>{c.name}</b></td>
                <td>{c.type}</td>
                <td>{c.missing_pct}%</td>
                <td>{int(c.unique)}</td>
                {STAT_KEYS.map((k) => <td key={k}>{cell(c[k])}</td>)}
                <td>
                  {c.top_values
                    ? Object.entries(c.top_values).slice(0, 3).map(([v, n]) => `${v} (${int(n)})`).join(", ")
                    : "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

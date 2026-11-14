import type { ChangePoint, Drift, DriftColumn } from "../../lib/engine";
import { int } from "../../lib/format";

// Two plain-SVG panels built only from the /analyse `drift` payload:
//  1. drift size per column (Jensen-Shannon divergence, first half vs second half), one axis;
//  2. when each streaming detector (Page-Hinkley circle, ADWIN diamond) saw a change.
// Drifted bars take the accent colour, stable ones grey; the level is also written as text.

const W = 760;
const LABEL_W = 150;
const RIGHT_W = 150;
const ROW_H = 30;

function BarPanel({ columns }: { columns: DriftColumn[] }) {
  const rows = columns.filter((c) => !c.skipped && c.js_divergence !== undefined)
    .sort((a, b) => b.js_divergence! - a.js_divergence!);
  const max = Math.max(...rows.map((c) => c.js_divergence!), 1e-9);
  const plotW = W - LABEL_W - RIGHT_W;
  const height = rows.length * ROW_H + 8;
  return (
    <svg viewBox={`0 0 ${W} ${height}`} width="100%" role="img"
      aria-label="Drift size per column, first half of the file compared with the second half">
      {rows.map((c, i) => {
        const y = i * ROW_H + 4;
        const w = Math.max((c.js_divergence! / max) * plotW, 2);
        return (
          <g key={c.column}>
            <title>{`${c.column}: JS divergence ${c.js_divergence} bits, level ${c.level}`}</title>
            <text x={LABEL_W - 10} y={y + 17} fontSize="13" textAnchor="end">{c.column}</text>
            <rect x={LABEL_W} y={y + 5} width={w} height={14} rx={3}
              style={{ fill: c.drifted ? "var(--accent)" : "var(--grey-mark)" }} />
            <text x={LABEL_W + w + 8} y={y + 17} fontSize="12">
              {c.js_divergence!.toFixed(3)} · {c.level}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function parseTime(v: string | number | undefined): number {
  return typeof v === "string" ? Date.parse(v) : NaN;
}

function TimelinePanel({ points, drift }: { points: ChangePoint[]; drift: Drift }) {
  const columns = [...new Set(points.map((p) => p.column))];
  const start = parseTime(drift.period?.start);
  const end = parseTime(drift.period?.end);
  const byDate = points.every((p) => !Number.isNaN(parseTime(p.change_at))) && end > start;
  const plotW = W - LABEL_W - 30;
  const rowsUsed = drift.rows_used ?? 0;
  const xOf = (p: ChangePoint) => {
    const t = byDate ? (parseTime(p.change_at) - start) / (end - start) : (p.change_line - 2) / Math.max(rowsUsed - 1, 1);
    return LABEL_W + Math.min(Math.max(t, 0), 1) * plotW;
  };
  const height = columns.length * ROW_H + 40;
  return (
    <svg viewBox={`0 0 ${W} ${height}`} width="100%" role="img"
      aria-label="Where each detector saw a change, per column, along the file's time range">
      {columns.map((col, i) => {
        const y = i * ROW_H + 18;
        return (
          <g key={col}>
            <text x={LABEL_W - 10} y={y + 4} fontSize="13" textAnchor="end">{col}</text>
            <line x1={LABEL_W} x2={LABEL_W + plotW} y1={y} y2={y} strokeWidth={1} style={{ stroke: "var(--border)" }} />
            {points.filter((p) => p.column === col).map((p, j) => {
              const x = xOf(p);
              return (
                <g key={j}>
                  <title>{p.reason}</title>
                  {p.detector === "adwin"
                    ? <rect x={x - 5} y={y - 5} width={10} height={10} transform={`rotate(45 ${x} ${y})`}
                        style={{ fill: "var(--accent)", stroke: "var(--surface)", strokeWidth: 2 }} />
                    : <circle cx={x} cy={y} r={6} style={{ fill: "var(--accent)", stroke: "var(--surface)", strokeWidth: 2 }} />}
                </g>
              );
            })}
          </g>
        );
      })}
      <text x={LABEL_W} y={height - 6} fontSize="12">{byDate ? drift.period?.start : "first row"}</text>
      <text x={LABEL_W + plotW} y={height - 6} fontSize="12" textAnchor="end">{byDate ? drift.period?.end : "last row"}</text>
    </svg>
  );
}

export default function DriftChart({ drift }: { drift: Drift }) {
  if (drift.skipped) {
    return (
      <section>
        <h2>Drift</h2>
        <div className="alert info">Drift detection did not run: {drift.reason}</div>
      </section>
    );
  }
  const columns = drift.columns ?? [];
  const skipped = columns.filter((c) => c.skipped);
  const points = drift.change_points;
  return (
    <section>
      <h2>Drift</h2>
      <p className="muted">
        Rows ordered by <code>{drift.time_column}</code> ({drift.period?.start} to {drift.period?.end}, {int(drift.rows_used ?? 0)} rows).
        Each column&apos;s first half is compared with its second half; bars show the Jensen–Shannon divergence in bits.
      </p>
      <div className="card">
        <BarPanel columns={columns} />
        <p className="legend">
          <span><i style={{ background: "var(--accent)" }} />drifted (level moderate or significant)</span>
          <span><i style={{ background: "var(--grey-mark)" }} />stable</span>
        </p>
        {skipped.length > 0 && (
          <p className="muted">Not compared: {skipped.map((c) => `${c.column} (${c.reason})`).join("; ")}.</p>
        )}
      </div>

      <h3 style={{ marginTop: 20 }}>Change points</h3>
      {points.length === 0 ? (
        <div className="alert ok">Neither Page-Hinkley nor ADWIN raised an alarm on any numeric column.</div>
      ) : (
        <div className="card">
          <TimelinePanel points={points} drift={drift} />
          <p className="legend">
            <span><svg width="12" height="12" aria-hidden><circle cx="6" cy="6" r="5" style={{ fill: "var(--accent)" }} /></svg> Page-Hinkley</span>
            <span><svg width="12" height="12" aria-hidden><rect x="2" y="2" width="8" height="8" transform="rotate(45 6 6)" style={{ fill: "var(--accent)" }} /></svg> ADWIN</span>
          </p>
          <table className="data" style={{ marginTop: 12 }}>
            <thead><tr><th>Column</th><th>Detector</th><th>What changed</th></tr></thead>
            <tbody>
              {points.map((p, i) => (
                <tr key={i}><td>{p.column}</td><td>{p.detector === "adwin" ? "ADWIN" : "Page-Hinkley"}</td><td>{p.reason}</td></tr>
              ))}
            </tbody>
          </table>
          {drift.truncated && (
            <p className="muted">Showing {points.length} of {drift.change_points_total} change points.</p>
          )}
        </div>
      )}
    </section>
  );
}

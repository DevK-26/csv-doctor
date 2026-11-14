import type { Anomalies } from "../../lib/engine";
import { dec, int } from "../../lib/format";

export default function AnomalyTable({ anomalies }: { anomalies: Anomalies }) {
  return (
    <section>
      <h2>Anomalies</h2>
      {anomalies.skipped ? (
        <div className="alert info">Anomaly detection did not run: {anomalies.reason}</div>
      ) : (
        <>
          <p className="muted">
            {anomalies.flagged_count} of {int(anomalies.rows_scored ?? 0)} rows flagged ({anomalies.flagged_pct}%) on{" "}
            {(anomalies.features_used ?? []).join(", ")}. A row is flagged when the ensemble score reaches{" "}
            {anomalies.threshold} and at least two of the three detectors agree.
            {anomalies.truncated && ` Showing the top ${anomalies.rows_returned}.`}
          </p>
          {(anomalies.rows ?? []).length === 0 ? (
            <div className="alert ok">No rows were flagged.</div>
          ) : (
            <div className="card table-scroll">
              <table className="data">
                <thead>
                  <tr><th>File line</th><th>Score</th><th>Detectors</th><th>Why it was flagged</th></tr>
                </thead>
                <tbody>
                  {anomalies.rows!.map((r) => (
                    <tr key={r.row_index}>
                      <td>{int(r.line_number)}</td>
                      <td>{dec(r.score, 2)}</td>
                      <td>{r.agreement}</td>
                      <td><ul className="plain">{r.reasons.map((x) => <li key={x}>{x}</li>)}</ul></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </section>
  );
}

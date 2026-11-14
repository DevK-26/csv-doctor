import bench from "../lib/benchmarks.json";
import { dec, int, signed } from "../lib/format";

// Every figure below is read from lib/benchmarks.json, which scripts/extract-benchmarks.mjs
// generates from services/engine/benchmarks/results/*.md. Only labels are written here.

const REPO = process.env.NEXT_PUBLIC_REPO_URL ?? "https://github.com/DevK-26/csv-doctor";

function Source({ path }: { path: string }) {
  return (
    <p className="source">
      Measured in <a href={`${REPO}/blob/main/${path}`}>{path}</a>
    </p>
  );
}

export default function BenchmarkTiles() {
  const { anomaly, drift, dedupe, scale } = bench;
  const models = [
    ["Autoencoder", anomaly.models.autoencoder],
    ["Isolation Forest", anomaly.models.isolation_forest],
    ["Ensemble (the product's rule)", anomaly.models.ensemble],
    ["Local Outlier Factor", anomaly.models.local_outlier_factor],
  ] as const;
  const ph = drift.detectors[0];

  return (
    <section aria-label="Measured benchmarks" className="grid4">
      <article className="card">
        <p className="stat-label">Anomaly detection · F1</p>
        <p className="stat-value">{dec(anomaly.models.autoencoder.f1)}</p>
        <p className="stat-context">
          Autoencoder on {anomaly.dataset}, {int(anomaly.rows)} rows ({int(anomaly.labelled_anomalies)} labelled
          anomalies). The ensemble scores F1 {dec(anomaly.models.ensemble.f1)}, beating{" "}
          {anomaly.acceptance.beats} ({dec(anomaly.acceptance.beats_f1)}).
        </p>
        <table className="mini">
          <thead><tr><th>Model</th><th className="r">F1</th><th className="r">AUROC</th></tr></thead>
          <tbody>
            {models.map(([name, m]) => (
              <tr key={name}><td>{name}</td><td className="r">{dec(m.f1)}</td><td className="r">{dec(m.auroc)}</td></tr>
            ))}
          </tbody>
        </table>
        <Source path={anomaly.source} />
      </article>

      <article className="card">
        <p className="stat-label">Drift detection · delay</p>
        <p className="stat-value">{signed(ph.delay_samples)} samples</p>
        <p className="stat-context">
          {ph.name} after a planted +{drift.shift_sigma}σ mean shift at sample {int(drift.planted_index)} of{" "}
          {int(drift.stream_length)} (seed {drift.seed}). {drift.false_alarms_on_control === 0
            ? "Zero false alarms on the control stream."
            : `${drift.false_alarms_on_control} false alarm(s) on the control stream.`}
        </p>
        <table className="mini">
          <thead><tr><th>Detector</th><th className="r">Delay</th></tr></thead>
          <tbody>
            {drift.detectors.map((d) => (
              <tr key={d.name}><td>{d.name}</td><td className="r">{signed(d.delay_samples)}</td></tr>
            ))}
          </tbody>
        </table>
        <Source path={drift.source} />
      </article>

      <article className="card">
        <p className="stat-label">Fuzzy dedupe · pair F1</p>
        <p className="stat-value">{dec(dedupe.f1)}</p>
        <p className="stat-context">
          {dedupe.dataset} (seed {dedupe.seed}): {int(dedupe.entities)} entities, {int(dedupe.rows)} rows,{" "}
          {int(dedupe.true_pairs)} true duplicate pairs.
        </p>
        <table className="mini">
          <tbody>
            <tr><td>Pair precision</td><td className="r">{dec(dedupe.precision)}</td></tr>
            <tr><td>Pair recall</td><td className="r">{dec(dedupe.recall)}</td></tr>
            <tr><td>Pair F1</td><td className="r">{dec(dedupe.f1)}</td></tr>
          </tbody>
        </table>
        <Source path={dedupe.source} />
      </article>

      <article className="card">
        <p className="stat-label">Scale · wall time</p>
        <p className="stat-value">{scale.wall_seconds.toFixed(2)} s</p>
        <p className="stat-context">
          {int(scale.rows)} rows × {scale.columns} columns ({scale.csv_mb} MB CSV) profiled, {int(scale.rows_per_second)} rows/s,
          peak memory {int(scale.peak_memory_mb)} MB. Measured {scale.measured_on}.
        </p>
        <Source path={scale.source} />
      </article>
    </section>
  );
}

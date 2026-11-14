import type { Relations } from "../../lib/engine";
import { int } from "../../lib/format";

export default function DedupeClusters({ relations }: { relations: Relations }) {
  return (
    <section>
      <h2>Duplicates</h2>
      {relations.skipped ? (
        <div className="alert info">Duplicate detection did not run: {relations.reason}</div>
      ) : (
        <>
          <p className="muted">
            {relations.duplicate_groups} group(s); {int(relations.duplicate_rows)} row(s) are surplus copies beyond the first of each group.
            {relations.reason && ` Note from the engine: ${relations.reason}.`}
            {relations.groups_truncated && " More groups exist than are listed."}
          </p>
          {relations.groups.length === 0 && <div className="alert ok">No duplicate groups were found.</div>}
          <div style={{ display: "grid", gap: 12 }}>
            {relations.groups.map((g) => (
              <article className="card" key={g.group_id}>
                <h3>
                  Cluster {g.group_id} · {g.kind === "exact" ? "exact duplicates" : "near-duplicates"} ·{" "}
                  {g.size} rows · confidence {Math.round(g.confidence * 100)}%
                </h3>
                <p className="muted" style={{ margin: "0 0 8px" }}>
                  Members: file lines {g.rows.map((r) => r + 2).join(", ")} (weakest pair similarity{" "}
                  {Math.round(g.weakest_pair * 100)}%)
                </p>
                <ul className="plain">{g.reasons.map((x) => <li key={x}>{x}</li>)}</ul>
              </article>
            ))}
          </div>
        </>
      )}
    </section>
  );
}

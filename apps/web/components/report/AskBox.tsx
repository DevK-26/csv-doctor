"use client";

import { useState } from "react";
import { ask, EngineError, type AskResult, type ColumnProfile } from "../../lib/engine";

interface Props {
  file: File | null;
  columns: ColumnProfile[];
  /** When set, the box is disabled and this explains why. */
  unavailable?: string;
}

function suggestions(columns: ColumnProfile[]): string[] {
  const num = columns.find((c) => c.type === "numeric")?.name;
  const cat = columns.find((c) => c.type === "categorical")?.name;
  const out: string[] = [];
  if (num) out.push(`What is the average ${num}?`);
  if (num && cat) out.push(`What is the average ${num} by ${cat}?`);
  return out;
}

export default function AskBox({ file, columns, unavailable }: Props) {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<AskResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const submit = async (q: string) => {
    if (!file || !q.trim()) return;
    setBusy(true); setError(null); setResult(null);
    try {
      setResult(await ask(file, q.trim()));
    } catch (e) {
      setError(e instanceof EngineError ? e.message : "Something went wrong asking the engine.");
    } finally {
      setBusy(false);
    }
  };

  // A number is shown only when the engine says "verified" AND its verification block passed.
  const shown = result && result.status === "verified" && result.verification?.passed === true && result.answer;
  const failedChecks = result?.verification?.checks.filter((c) => !c.passed) ?? [];

  return (
    <section>
      <h2>Ask your data</h2>
      {unavailable ? (
        <div className="alert info">{unavailable}</div>
      ) : (
        <>
          <p className="muted">
            Your question becomes a small program that runs in a sandbox, and its result is checked against an
            independent re-computation. If the check fails, no number is shown.
          </p>
          <form className="row" onSubmit={(e) => { e.preventDefault(); submit(question); }}>
            <input type="text" value={question} maxLength={500} placeholder="e.g. What is the average units by region?"
              aria-label="Question about your data" onChange={(e) => setQuestion(e.target.value)} disabled={busy || !file} />
            <button className="btn" type="submit" disabled={busy || !file || !question.trim()}>{busy ? "Checking…" : "Ask"}</button>
          </form>
          <p className="samples">
            {suggestions(columns).map((s) => (
              <button key={s} type="button" disabled={busy || !file} onClick={() => { setQuestion(s); submit(s); }}>{s}</button>
            ))}
          </p>
        </>
      )}

      {error && <div className="alert err" role="alert">{error}</div>}

      {result && (
        <div className="card" style={{ marginTop: 12 }}>
          <p className="muted" style={{ margin: "0 0 8px" }}>Q: {result.question}</p>
          {shown ? (
            <>
              <div className="alert ok" style={{ margin: "0 0 10px" }}><b>Verified.</b> {result.message}</div>
              <p style={{ fontSize: 20, margin: "0 0 8px" }}>{result.answer!.text}</p>
            </>
          ) : result.status === "failed" ? (
            <div className="alert warn" style={{ margin: 0 }}>
              <b>No answer.</b> {result.message}
            </div>
          ) : (
            <div className="alert err" style={{ margin: 0 }}>
              <b>Not verified, so no number is shown.</b>{" "}
              {result.status === "unverified" ? result.message : "The engine did not confirm this answer."}
              {failedChecks.length > 0 && (
                <ul className="plain">{failedChecks.map((c) => <li key={c.name}><code>{c.name}</code>: {c.detail}</li>)}</ul>
              )}
            </div>
          )}

          {result.assumptions.length > 0 && (
            <p className="muted">Assumptions: {result.assumptions.join("; ")}</p>
          )}
          {result.verification && (
            <details>
              <summary>How it was checked</summary>
              <p className="muted">{result.verification.method}</p>
              <ul className="plain">
                {result.verification.checks.map((c) => (
                  <li key={c.name}>{c.passed ? "✓" : "✗"} <code>{c.name}</code>: {c.detail}</li>
                ))}
              </ul>
            </details>
          )}
          {result.program && (
            <details>
              <summary>Program that ran in the sandbox</summary>
              <pre className="code">{result.program}</pre>
            </details>
          )}
        </div>
      )}
    </section>
  );
}

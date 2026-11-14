"use client";

import { useRef, useState } from "react";

export const SAMPLES = [
  { file: "sales.csv", label: "Sales" },
  { file: "survey.csv", label: "Survey" },
  { file: "analytics.csv", label: "Website analytics" },
] as const;

interface Props {
  onFile: (file: File) => void;
  disabled?: boolean;
}

/** Drop zone + file picker + "try a sample". Calls onFile with a real File object. */
export default function UploadPanel({ onFile, disabled }: Props) {
  const [over, setOver] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  const accept = (file: File | undefined | null) => {
    if (!file || disabled) return;
    setError(null);
    onFile(file);
  };

  const loadSample = async (name: string) => {
    setError(null);
    try {
      const res = await fetch(`/samples/${name}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      accept(new File([blob], name, { type: "text/csv" }));
    } catch {
      setError(`Could not load the sample ${name} from this site.`);
    }
  };

  return (
    <div>
      <div
        className={`drop${over ? " over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); accept(e.dataTransfer.files[0]); }}
      >
        <p style={{ margin: "0 0 14px", fontSize: 18 }}>Drop your .csv here</p>
        <label className="btn" style={disabled ? { opacity: 0.55, cursor: "not-allowed" } : undefined}>
          <input
            ref={input} type="file" accept=".csv,text/csv" disabled={disabled}
            onChange={(e) => { accept(e.target.files?.[0]); e.target.value = ""; }}
          />
          <span>Choose a file</span>
        </label>
        <p className="muted" style={{ margin: "14px 0 0" }}>
          Up to 10 MB / 50,000 rows gets the full diagnosis; larger files (up to 512 MB) are profiled
          on the async scale path.
        </p>
      </div>
      <p className="samples">
        <span>No file handy? Try a sample:</span>
        {SAMPLES.map((s) => (
          <span key={s.file}>
            <button type="button" disabled={disabled} onClick={() => loadSample(s.file)}>{s.label}</button>{" "}
            <a href={`/samples/${s.file}`} download className="muted">(.csv)</a>
          </span>
        ))}
      </p>
      {error && <div className="alert err" role="alert">{error}</div>}
    </div>
  );
}

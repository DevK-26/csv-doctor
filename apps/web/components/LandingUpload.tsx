"use client";

import { useRouter } from "next/navigation";
import UploadPanel from "./UploadPanel";
import { setPendingFile } from "../lib/pendingFile";

/** Landing-page upload: stash the file, go to the report page, which runs the analysis. */
export default function LandingUpload() {
  const router = useRouter();
  return (
    <UploadPanel
      onFile={(file) => {
        setPendingFile(file);
        router.push("/report");
      }}
    />
  );
}

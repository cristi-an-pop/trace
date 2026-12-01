import React, { useEffect, useRef, useState } from "react";
import { Upload, X } from "lucide-react";
import { api, PatientListItem } from "@/lib/api";

export function UploadBundleDialog({
  open,
  onClose,
  onUploaded,
}: {
  open: boolean;
  onClose: () => void;
  onUploaded: (patient: PatientListItem) => void;
}) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      setError(null);
      setFile(null);
      dlg.showModal();
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open]);

  // Fallback for browsers lacking closedby="any": require both press and release outside dialog bounds.
  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg || "closedBy" in HTMLDialogElement.prototype) return;
    let pressedOutside = false;
    const isOutside = (e: PointerEvent) => {
      const r = dlg.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    const onDown = (e: PointerEvent) => {
      pressedOutside = dlg.open && isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && dlg.open && isOutside(e)) onClose();
      pressedOutside = false;
    };
    dlg.addEventListener("pointerdown", onDown);
    dlg.addEventListener("pointerup", onUp);
    return () => {
      dlg.removeEventListener("pointerdown", onDown);
      dlg.removeEventListener("pointerup", onUp);
    };
  }, [onClose]);

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) {
      setError("Please choose an HL7 FHIR R4 Bundle JSON file.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const content = await file.text();
      const { patient } = await api.uploadBundle(file.name, content);
      onUploaded(patient);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      closedby="any"
      aria-labelledby="upload-bundle-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      className="studio-dialog surface-popover m-auto w-[min(92vw,500px)] rounded-3xl p-6 text-[var(--fg-primary)]"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <span className="type-micro uppercase text-[var(--fg-secondary)]">Option A Ingestion</span>
          <h1 id="upload-bundle-title" className="mt-0.5 text-lg font-semibold tracking-[-0.015em]">
            Upload HL7 FHIR R4 Patient Bundle
          </h1>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close upload dialog"
          className="pressable inline-flex h-8 w-8 items-center justify-center rounded-full border border-[var(--border-subtle)] text-[var(--fg-secondary)]"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <p className="type-body mt-2 text-sm text-[var(--fg-secondary)]">
        Bundles are SHA-256 hashed, projected into 17 clinical resource types with RFC 6901 pointers, and indexed locally inside{" "}
        <code>outputs/webapp-uploads/</code> without modifying published cohort records.
      </p>

      <form onSubmit={handleUpload} className="mt-4 space-y-4">
        <div>
          <label htmlFor="fhir-bundle-file" className="block text-xs font-semibold text-[var(--fg-secondary)]">
            FHIR Bundle JSON file (max 25 MB)
          </label>
          <div className="mt-1.5 flex items-center gap-3 rounded-2xl border border-dashed border-[var(--border-subtle)] bg-black/[0.02] p-4 dark:bg-white/[0.03]">
            <Upload className="h-5 w-5 shrink-0 text-[var(--fg-secondary)]" aria-hidden="true" />
            <input
              id="fhir-bundle-file"
              type="file"
              accept=".json,application/json"
              onChange={(ev) => setFile(ev.target.files?.[0] || null)}
              className="w-full text-xs text-[var(--fg-primary)] file:mr-3 file:rounded-lg file:border-0 file:bg-[var(--fg-primary)] file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-[var(--bg-canvas)]"
            />
          </div>
        </div>

        {error ? (
          <div role="alert" className="rounded-xl border border-red-500/30 bg-red-500/10 p-3 text-xs text-[var(--accent-red)]">
            {error}
          </div>
        ) : null}

        <div className="flex items-center justify-end gap-2 pt-1">
          <button
            type="button"
            autoFocus
            onClick={onClose}
            className="pressable rounded-xl border border-[var(--border-subtle)] px-4 py-2 text-sm font-medium text-[var(--fg-primary)]"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={submitting}
            className="pressable rounded-xl bg-[var(--fg-primary)] px-4 py-2 text-sm font-semibold text-[var(--bg-canvas)] disabled:opacity-50"
          >
            {submitting ? "Indexing Bundle…" : "Ingest & Inspect"}
          </button>
        </div>
      </form>
    </dialog>
  );
}

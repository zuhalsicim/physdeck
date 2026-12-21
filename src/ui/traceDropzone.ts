// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import type { PhysDeckTraceV1 } from "../parsers/traceTypes.ts";
import { buildPhysDeckExportSnapshot } from "../parsers/traceValidator.ts";
import type { DeckId, DeckMetric, DeckParams } from "../types.ts";

export function readBlobText(blob: Blob): Promise<string> {
  if (typeof blob.text === "function") {
    return blob.text();
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = (): void => {
      resolve(typeof reader.result === "string" ? reader.result : "");
    };
    reader.onerror = (): void => {
      reject(new Error("Unable to read trace blob"));
    };
    reader.readAsText(blob);
  });
}

export interface TraceDropzoneOptions {
  readonly root: HTMLElement;
  readonly studioShell: HTMLElement;
  readonly loadTraceBtn: HTMLButtonElement;
  readonly traceFileInput: HTMLInputElement;
  readonly onIngestTraceText: (rawText: string) => void;
  readonly showToast: (msg: string) => void;
}

export function bindTraceFileAndDropzone(opts: TraceDropzoneOptions): () => void {
  const { root, studioShell, loadTraceBtn, traceFileInput, onIngestTraceText, showToast } = opts;

  loadTraceBtn.addEventListener("click", () => {
    traceFileInput.click();
  });

  traceFileInput.addEventListener("change", () => {
    const selected = traceFileInput.files?.[0];
    traceFileInput.value = "";
    if (selected === undefined) {
      return;
    }
    void readBlobText(selected).then(
      (txt) => {
        onIngestTraceText(txt);
      },
      () => {
        showToast("Unable to read selected trace file");
      },
    );
  });

  const onDragOver = (ev: DragEvent): void => {
    ev.preventDefault();
    studioShell.classList.add("drag-over");
  };

  const onDragLeave = (ev: DragEvent): void => {
    const next = ev.relatedTarget;
    if (next === null || !(next instanceof Node) || !root.contains(next)) {
      studioShell.classList.remove("drag-over");
    }
  };

  const onDrop = (ev: DragEvent): void => {
    ev.preventDefault();
    studioShell.classList.remove("drag-over");
    const droppedFile = ev.dataTransfer?.files[0];
    if (droppedFile !== undefined) {
      void readBlobText(droppedFile).then(
        (txt) => {
          onIngestTraceText(txt);
        },
        () => {
          showToast("Unable to read dropped trace file");
        },
      );
      return;
    }
    const rawJson =
      ev.dataTransfer?.getData("application/json") ??
      ev.dataTransfer?.getData("text/plain") ??
      "";
    if (rawJson.trim().length > 0) {
      onIngestTraceText(rawJson);
    }
  };

  root.addEventListener("dragenter", onDragOver);
  root.addEventListener("dragover", onDragOver);
  root.addEventListener("dragleave", onDragLeave);
  root.addEventListener("drop", onDrop);

  return () => {
    root.removeEventListener("dragenter", onDragOver);
    root.removeEventListener("dragover", onDragOver);
    root.removeEventListener("dragleave", onDragLeave);
    root.removeEventListener("drop", onDrop);
  };
}

export function triggerTraceJsonExport(args: {
  readonly deckId: DeckId;
  readonly title: string;
  readonly seed: number;
  readonly stepCount: number;
  readonly params: DeckParams;
  readonly metrics: readonly DeckMetric[];
  readonly activeTrace?: PhysDeckTraceV1;
  readonly showToast: (msg: string) => void;
}): void {
  const snapshot = buildPhysDeckExportSnapshot({
    deckId: args.deckId,
    title: args.title,
    seed: args.seed,
    stepCount: args.stepCount,
    params: args.params,
    metrics: args.metrics,
    ...(args.activeTrace !== undefined ? { activeTrace: args.activeTrace } : {}),
  });
  const jsonText = JSON.stringify(snapshot, null, 2);

  const isJsdom =
    typeof navigator !== "undefined" && navigator.userAgent.toLowerCase().includes("jsdom");
  let downloaded = false;
  if (!isJsdom && typeof URL.createObjectURL === "function") {
    try {
      const blob = new Blob([jsonText], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `physdeck-${args.deckId}-seed${args.seed}.json`;
      a.click();
      URL.revokeObjectURL(url);
      downloaded = true;
    } catch {
      downloaded = false;
    }
  }

  if ("clipboard" in navigator && typeof navigator.clipboard.writeText === "function") {
    void navigator.clipboard.writeText(jsonText).then(
      () => {
        args.showToast("JSON telemetry downloaded & copied");
      },
      () => {
        args.showToast(downloaded ? "JSON telemetry downloaded" : "JSON export failed");
      },
    );
  } else {
    args.showToast("JSON telemetry downloaded");
  }
}

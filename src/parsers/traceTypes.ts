// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import type { DeckMetric } from "../types.ts";

export const MAX_TRACE_PERMALINK_CHARS = 8192;
export const MAX_TRACE_DECODE_B64_CHARS = 65536;
export const MAX_TRACE_RAW_CHARS = 4_000_000;

export type TraceVerdict = "PASS" | "HOLD" | "INSUFFICIENT_POWER" | "FAIL";

export interface PhysDeckTraceFrame {
  readonly step: number;
  readonly label: string;
  readonly values: readonly number[];
  readonly reference?: readonly number[];
  readonly defect?: number;
}

export interface PhysDeckTraceV1 {
  readonly schema: "physdeck.trace.v1";
  readonly source: string;
  readonly version: string;
  readonly title: string;
  readonly gateName: string;
  readonly verdict: TraceVerdict;
  readonly summary: string;
  readonly targetDeck?: string;
  readonly frames: readonly PhysDeckTraceFrame[];
  readonly metrics?: readonly DeckMetric[];
}

export interface ParsedJbeamNode {
  readonly id: string;
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly massKg: number;
  readonly pinned: boolean;
  readonly degree: number;
  readonly sumSpring: number;
  readonly gershgorinRatio: number;
  readonly repairedRatio: number;
}

export interface ParsedJbeamBeam {
  readonly id1: string;
  readonly id2: string;
  readonly idx1: number;
  readonly idx2: number;
  readonly beamSpring: number;
  readonly repairedSpring: number;
  readonly beamDamp: number;
  readonly pairwiseRatio: number;
}

export interface ParsedJbeamOverlay {
  readonly partName: string;
  readonly dtSec: number;
  readonly nodes: readonly ParsedJbeamNode[];
  readonly beams: readonly ParsedJbeamBeam[];
  readonly maxGershgorinRatio: number;
  readonly maxPairwiseRatio: number;
  readonly unstableNodeCount: number;
  readonly repairedMaxRatio: number;
}

export type SuballocResourceKind = "linear" | "optimal";

export interface ParsedSuballocBlock {
  readonly id: string;
  readonly kind: SuballocResourceKind;
  readonly size: number;
  readonly align: number;
  readonly candidateOffset: number;
  readonly repairedOffset: number;
  readonly candidateAliased: boolean;
}

export interface ParsedSuballocStepSnapshot {
  readonly step: number;
  readonly label: string;
  readonly liveBlocks: readonly ParsedSuballocBlock[];
  readonly candidatePageStates: readonly number[];
  readonly repairedPageStates: readonly number[];
  readonly candidateCollisionPages: readonly number[];
  readonly repairedCollisionPages: readonly number[];
  readonly candidateOverlapCount: number;
  readonly candidateUsedBytes: number;
  readonly repairedUsedBytes: number;
}

export interface ParsedSuballocOverlay {
  readonly capacity: number;
  readonly granularity: number;
  readonly pageCount: number;
  readonly opCount: number;
  readonly steps: readonly ParsedSuballocStepSnapshot[];
  readonly peakCandidateCollisions: number;
  readonly peakRepairedCollisions: number;
}

export type DetectedTraceKind =
  | "physdeck-trace-v1"
  | "jbeam-vehicle"
  | "gpu-suballocator";

export interface TraceParseSuccess {
  readonly ok: true;
  readonly detectedKind: DetectedTraceKind;
  readonly trace: PhysDeckTraceV1;
  readonly compactJson: string;
  readonly jbeamOverlay?: ParsedJbeamOverlay;
  readonly suballocOverlay?: ParsedSuballocOverlay;
}

export interface TraceParseFailure {
  readonly ok: false;
  readonly error: string;
}

export type TraceParseResult = TraceParseSuccess | TraceParseFailure;

export type BuiltinTraceKey =
  | "coupled-live"
  | "pasteur-kink"
  | "zeroth-wedge"
  | "beamng-hub"
  | "traverse-aliasing";

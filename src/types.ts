// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

export type ParamValue = number | string | boolean;
export type DeckParams = Record<string, ParamValue>;

export interface SliderControl {
  readonly kind: "slider";
  readonly key: string;
  readonly label: string;
  readonly min: number;
  readonly max: number;
  readonly step: number;
  readonly unit?: string;
}

export interface SelectOption {
  readonly value: string;
  readonly label: string;
}

export interface SelectControl {
  readonly kind: "select";
  readonly key: string;
  readonly label: string;
  readonly options: readonly SelectOption[];
}

export interface ToggleControl {
  readonly kind: "toggle";
  readonly key: string;
  readonly label: string;
}

export type DeckControl = SliderControl | SelectControl | ToggleControl;

export interface DeckAction {
  readonly id: string;
  readonly label: string;
}

export interface DeckPreset {
  readonly id: string;
  readonly label: string;
  readonly params: DeckParams;
}

export interface DeckQuickGuide {
  readonly howToPlay: string;
  readonly whatToWatch: string;
}

export type MetricStatus = "ok" | "warn" | "alarm";

export interface DeckMetric {
  readonly label: string;
  readonly value: string;
  readonly status: MetricStatus;
}

export type DeckId =
  | "wind-tunnel"
  | "automata-gas"
  | "jbeam-ffb"
  | "vram-suballoc"
  | "wave-tomography"
  | "float32-fleet"
  | "trace-inspector";

export const ALL_DECK_IDS: readonly DeckId[] = [
  "wind-tunnel",
  "automata-gas",
  "jbeam-ffb",
  "vram-suballoc",
  "wave-tomography",
  "float32-fleet",
  "trace-inspector",
];

export interface SimulationDeck<S = unknown> {
  readonly id: DeckId;
  readonly shortLabel: string;
  readonly title: string;
  readonly domain: string;
  readonly summary: string;
  readonly quickGuide: DeckQuickGuide;
  readonly unifiedRepos: readonly string[];
  readonly invariantFormula: string;
  readonly wgslComputeSource: string;
  readonly controls: readonly DeckControl[];
  readonly actions: readonly DeckAction[];
  readonly presets: readonly DeckPreset[];
  defaultParams(): DeckParams;
  createState(seed: number, params: DeckParams): S;
  step(state: S, params: DeckParams, substeps?: number): void;
  applyAction?(state: S, actionId: string, params: DeckParams): void;
  isAutoPaused?(state: S): boolean;
  clearAutoPause?(state: S): void;
  handlePointer?(
    state: S,
    normX: number,
    normY: number,
    isPressed: boolean,
    params: DeckParams,
  ): void;
  render(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    state: S,
    params: DeckParams,
  ): void;
  getMetrics(state: S, params: DeckParams): readonly DeckMetric[];
}

export function numParam(params: DeckParams, key: string, fallback: number): number {
  const v = params[key];
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

export function strParam(params: DeckParams, key: string, fallback: string): string {
  const v = params[key];
  return typeof v === "string" ? v : fallback;
}

export function boolParam(params: DeckParams, key: string, fallback: boolean): boolean {
  const v = params[key];
  return typeof v === "boolean" ? v : fallback;
}

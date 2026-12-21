// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import "./styles.css";
import { registerPhysDeckTraceViewer } from "./embed/traceViewerElement.ts";
import { bootstrapStudio, type StudioController } from "./ui/appShell.ts";

export { bootstrapStudio, type StudioController };

registerPhysDeckTraceViewer();

const appRoot = document.querySelector<HTMLElement>("#app");
if (appRoot) {
  bootstrapStudio(appRoot);
}

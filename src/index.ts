// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import * as decks from "./decks/index.ts";
import * as embed from "./embed/index.ts";
import * as math from "./math/index.ts";
import * as parsers from "./parsers/index.ts";
import * as shaders from "./shaders/index.ts";
import * as solvers from "./solvers/index.ts";

export const PHYSDECK_VERSION = "1.2.0";

export * from "./types.ts";
export * from "./math/index.ts";
export * from "./shaders/index.ts";
export * from "./solvers/index.ts";
export * from "./parsers/index.ts";
export * from "./embed/index.ts";
export * from "./decks/index.ts";

export { decks, embed, math, parsers, shaders, solvers };

// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

export const JBEAM_DEFAULT_DT_SEC = 0.0005;
export const JBEAM_GERSHGORIN_LIMIT = 2.0;
export const JBEAM_WARN_RATIO = 1.65;
export const JBEAM_REPAIRED_TARGET_RATIO = 1.6;

/**
 * Computes the coupled nodal explicit Verlet Gershgorin eigenvalue ratio
 * r_i = dt^2 * sum_j (2 * k_ij / m_i). Explicit Verlet requires r_i <= 4.0 in 1D scalar
 * modes or r_i <= 2.0 under the conservative symmetric stiffness bound used in BeamNG audits.
 */
export function computeNodalGershgorinRatio(
  sumSpringNm: number,
  massKg: number,
  dtSec = JBEAM_DEFAULT_DT_SEC,
  pinned = false,
): number {
  if (pinned) {
    return 0.0;
  }
  const safeMass = Math.max(1e-6, massKg);
  return dtSec * dtSec * ((2.0 * Math.max(0, sumSpringNm)) / safeMass);
}

/**
 * Computes the dimensionless nodal Gershgorin natural frequency product
 * omega_G * dt = sqrt(2 * sum_j k_ij / m_i) * dt (stable below 2.0).
 */
export function computeNodalGershgorinOmegaDt(
  sumSpringNm: number,
  massKg: number,
  dtSec = JBEAM_DEFAULT_DT_SEC,
  pinned = false,
): number {
  if (pinned) {
    return 0.0;
  }
  const safeMass = Math.max(0.05, massKg);
  return Math.sqrt((2.0 * Math.max(0, sumSpringNm)) / safeMass) * dtSec;
}

/**
 * Computes pairwise 2-node spring eigenvalue ratio dt^2 * k * (1/m_a + 1/m_b).
 */
export function computePairwiseEigenRatio(
  springNm: number,
  massAKg: number,
  pinnedA: boolean,
  massBKg: number,
  pinnedB: boolean,
  dtSec = JBEAM_DEFAULT_DT_SEC,
): number {
  const invA = pinnedA ? 0.0 : 1.0 / Math.max(1e-6, massAKg);
  const invB = pinnedB ? 0.0 : 1.0 / Math.max(1e-6, massBKg);
  return dtSec * dtSec * Math.max(0, springNm) * (invA + invB);
}

/**
 * Computes pairwise 2-node natural frequency product omega_pair * dt = sqrt(k * (1/m_a + 1/m_b)) * dt.
 */
export function computePairwiseOmegaDt(
  springNm: number,
  massAKg: number,
  pinnedA: boolean,
  massBKg: number,
  pinnedB: boolean,
  dtSec = JBEAM_DEFAULT_DT_SEC,
): number {
  const invA = pinnedA ? 0.0 : 1.0 / Math.max(0.05, massAKg);
  const invB = pinnedB ? 0.0 : 1.0 / Math.max(0.05, massBKg);
  return Math.sqrt(Math.max(0, springNm) * (invA + invB)) * dtSec;
}

/**
 * Computes the uniform stiffness scale factor in (0, 1] that brings an unstable
 * endpoint peak Gershgorin ratio back down to targetRatio (default 1.60 < 2.00).
 */
export function computeRepairedSpringScale(
  graphMaxRatio: number,
  endpointPeakRatio: number,
  limit = JBEAM_GERSHGORIN_LIMIT,
  targetRatio = JBEAM_REPAIRED_TARGET_RATIO,
): number {
  if (graphMaxRatio > limit && endpointPeakRatio > targetRatio) {
    return targetRatio / endpointPeakRatio;
  }
  return 1.0;
}

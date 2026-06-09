import type { Med, Plan } from '../types';

// ---------------------------------------------------------------------------
// Cost engine: run an annual "allowed cost" through the plan's cost-sharing
// (deductible -> coinsurance -> OOP max) to get the member's out-of-pocket.
// ---------------------------------------------------------------------------

/** Member out-of-pocket for a given annual allowed spend under a plan. */
export function memberOOP(allowedSpend: number, plan: Plan): number {
  const spend = Math.max(0, allowedSpend);
  const underDeductible = Math.min(spend, plan.deductible);
  const afterDeductible = spend - underDeductible;
  const coinsuranceShare = afterDeductible * plan.coinsurance;
  const member = underDeductible + coinsuranceShare;
  return Math.min(member, plan.oopMax);
}

/** Annual member cost of a med billed through insurance (uses the tier copay/coinsurance). */
export function insuredMedAnnual(med: Med, plan: Plan): number {
  // Prefer the explicit estimated per-fill insured cost on the med, but fall
  // back to the plan's tier schedule if the estimate is missing.
  if (med.monthlyInsuredCost > 0) {
    return med.monthlyInsuredCost * med.expectedFillsPerYear;
  }
  const tier = plan.rxTiers.find((t) => t.tier === med.tier) ?? plan.rxTiers[0];
  if (tier?.copay != null) return tier.copay * med.expectedFillsPerYear;
  // Coinsurance tier: approximate allowed cost from the cash price as a proxy.
  const allowed = med.monthlyCashCouponCost * 4; // rough list-vs-coupon spread
  return allowed * (tier?.coinsurance ?? plan.coinsurance) * med.expectedFillsPerYear;
}

/** Annual member cost of a med paid cash with a coupon/savings card. */
export function cashMedAnnual(med: Med): number {
  return med.monthlyCashCouponCost * med.expectedFillsPerYear;
}

/** Total annual insured Rx spend across all meds (counts toward deductible/OOP). */
export function totalInsuredRxAnnual(meds: Med[], plan: Plan): number {
  return meds.reduce((sum, m) => sum + insuredMedAnnual(m, plan), 0);
}

export type ScenarioKey = 'healthy' | 'expected' | 'catastrophic';

export type ScenarioResult = {
  key: ScenarioKey;
  label: string;
  medicalSpend: number; // allowed medical (non-Rx)
  rxSpend: number; // insured Rx allowed
  oop: number; // member out-of-pocket (medical + Rx, capped at OOP max)
  premium: number; // annual employee premium
  total: number; // premium + oop
  hitsOopMax: boolean;
};

/**
 * Build the Healthy / Expected / Catastrophic scenarios for a plan.
 * - Healthy: minimal utilization (~10% of expected medical, essential Rx only).
 * - Expected: persona's expected medical + full insured Rx.
 * - Catastrophic: utilization large enough to reach the OOP max.
 */
export function buildScenarios(
  plan: Plan,
  meds: Med[],
  expectedMedicalSpend: number,
): ScenarioResult[] {
  const premium = plan.premiumMonthlyEmployee * 12;
  const expectedRx = totalInsuredRxAnnual(meds, plan);

  const mk = (
    key: ScenarioKey,
    label: string,
    medicalSpend: number,
    rxSpend: number,
  ): ScenarioResult => {
    const oop = memberOOP(medicalSpend + rxSpend, plan);
    return {
      key,
      label,
      medicalSpend,
      rxSpend,
      oop,
      premium,
      total: premium + oop,
      hitsOopMax: oop >= plan.oopMax - 0.5,
    };
  };

  // Catastrophic: enough allowed spend to blow past the OOP max with margin.
  const catastrophicAllowed =
    plan.deductible + (plan.oopMax - plan.deductible) / plan.coinsurance + 25000;

  return [
    mk('healthy', 'Healthy', expectedMedicalSpend * 0.1, expectedRx * 0.4),
    mk('expected', 'Expected', expectedMedicalSpend, expectedRx),
    mk('catastrophic', 'Catastrophic', catastrophicAllowed, expectedRx),
  ];
}

/** The expected-scenario result, convenience accessor. */
export function expectedScenario(scenarios: ScenarioResult[]): ScenarioResult {
  return scenarios.find((s) => s.key === 'expected') ?? scenarios[1];
}

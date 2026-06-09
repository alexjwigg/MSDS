import type { Persona, Plan } from '../types';
import { LIMITS, clamp } from './constants';
import { insuredMedAnnual } from './costEngine';
import { computeRouting } from './rxRouting';

// ---------------------------------------------------------------------------
// FSA / HSA / Dependent Care FSA sizing.
// Health FSA recommendation = predictable annual spend (known insured med
// copays + planned out-of-pocket items). HSA recommendation fills the IRS
// headroom and flags the employer match. DCFSA sized to dependent-care spend.
// ---------------------------------------------------------------------------

export type OptimizerResult = {
  // Health FSA
  healthFsaRecommended: number;
  fsaUseItOrLoseIt: true;
  predictableRxCopays: number;
  plannedOtherItems: number;
  // HSA (only when plan is HSA-eligible)
  hsaEligible: boolean;
  hsaRecommended: number;
  hsaLimit: number;
  employerHsaContribution: number;
  hsaMatchNote: string;
  // Dependent Care FSA
  dependentCareRecommended: number;
  // OTC reminder
  otcEligibleEstimate: number;
};

const isFamilyPlan = (plan: Plan) => /family/i.test(plan.name);

export function computeOptimizer(persona: Persona, plan: Plan): OptimizerResult {
  // Predictable, recurring spend we can confidently pre-tax: insured med copays
  // for drugs we'd still route through insurance (cash+coupon drugs aren't FSA
  // copays, though the cash spend is itself FSA/HSA-eligible — captured in OTC).
  const routing = computeRouting(plan, persona.meds, persona.expectedMedicalSpend);
  const predictableRxCopays = routing.routes
    .filter((r) => r.recommend === 'insurance')
    .reduce((s, r) => s + r.insuredAnnual, 0);

  // Planned other items: a slice of expected medical that is predictable
  // (e.g., known visits, glasses, dental) — modeled as ~20% of expected spend.
  const plannedOtherItems = Math.round(persona.expectedMedicalSpend * 0.2);

  const healthFsaRecommended = clamp(
    Math.round(predictableRxCopays + plannedOtherItems),
    0,
    LIMITS.healthFsa,
  );

  // HSA: fill remaining headroom after the employer contribution.
  const hsaEligible = plan.hsaEligible;
  const hsaLimit = isFamilyPlan(plan) ? LIMITS.hsaFamily : LIMITS.hsaIndividual;
  const hsaRecommended = hsaEligible
    ? clamp(hsaLimit - plan.employerHsaContribution, 0, hsaLimit)
    : 0;
  const hsaMatchNote = !hsaEligible
    ? 'This plan is not HSA-eligible.'
    : plan.employerHsaContribution > 0
      ? `Employer contributes $${plan.employerHsaContribution.toLocaleString()} — free money. Contribute at least enough to capture any match.`
      : 'No employer HSA contribution on this plan.';

  // Dependent Care FSA: sized to dependent-care spend, capped at the IRS limit.
  const dependentCareRecommended = persona.dependentCareSpend
    ? clamp(persona.dependentCareSpend, 0, LIMITS.dependentCareFsa)
    : 0;

  // OTC-eligible estimate: cash+coupon Rx spend plus a modest OTC allowance.
  const cashRxSpend = routing.routes
    .filter((r) => r.recommend === 'cash')
    .reduce((s, r) => s + r.cashAnnual, 0);
  const otcEligibleEstimate = Math.round(cashRxSpend + 250);

  return {
    healthFsaRecommended,
    fsaUseItOrLoseIt: true,
    predictableRxCopays: Math.round(predictableRxCopays),
    plannedOtherItems,
    hsaEligible,
    hsaRecommended,
    hsaLimit,
    employerHsaContribution: plan.employerHsaContribution,
    hsaMatchNote,
    dependentCareRecommended,
    otcEligibleEstimate,
  };
}

// Re-export to keep a single import site for screens that need med-level detail.
export { insuredMedAnnual };

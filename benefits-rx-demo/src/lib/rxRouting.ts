import type { Med, Plan } from '../types';
import {
  cashMedAnnual,
  insuredMedAnnual,
  memberOOP,
  totalInsuredRxAnnual,
} from './costEngine';

// ---------------------------------------------------------------------------
// Rx routing — the hero. For each med, decide: bill insurance, or pay cash with
// a coupon? Key subtlety: cash+coupon dollars do NOT count toward the
// deductible or OOP max. So if the member is going to reach the OOP max anyway,
// everything should go through insurance (each dollar accelerates hitting the
// max, after which marginal cost is $0). Otherwise route each drug to whichever
// is cheaper out of pocket.
// ---------------------------------------------------------------------------

export type Route = 'insurance' | 'cash';

export type MedRoute = {
  med: Med;
  insuredAnnual: number;
  cashAnnual: number;
  recommend: Route;
  /** Dollars saved this year by following the recommendation vs. billing insurance. */
  savings: number;
  reason: string;
};

export type RoutingResult = {
  routes: MedRoute[];
  /** True if expected utilization reaches the plan OOP max. */
  reachesOopMax: boolean;
  /** Net annual savings from following all recommendations. */
  totalSavings: number;
  /** Cost if everything is naively billed to insurance. */
  allInsuredCost: number;
  /** Cost if recommendations are followed. */
  recommendedCost: number;
  /** Routing certainty depends on accumulator disclosure. */
  certainty: 'confident' | 'likely';
  headline: string;
};

export function computeRouting(
  plan: Plan,
  meds: Med[],
  expectedMedicalSpend: number,
): RoutingResult {
  const insuredRx = totalInsuredRxAnnual(meds, plan);
  const projectedOOP = memberOOP(expectedMedicalSpend + insuredRx, plan);
  const reachesOopMax = projectedOOP >= plan.oopMax - 0.5;

  // Accumulator disclosure drives how confident we can be that coupon dollars
  // behave as assumed. Unknown -> we hedge the language to "likely".
  const certainty: RoutingResult['certainty'] =
    plan.accumulatorStatus === 'unknown' ? 'likely' : 'confident';

  const routes: MedRoute[] = meds.map((med) => {
    const insuredAnnual = insuredMedAnnual(med, plan);
    const cashAnnual = cashMedAnnual(med);

    if (reachesOopMax) {
      // Everything counts toward a max you'll hit anyway -> bill insurance.
      return {
        med,
        insuredAnnual,
        cashAnnual,
        recommend: 'insurance',
        savings: 0,
        reason:
          'You are projected to hit your out-of-pocket max, so every insured dollar counts toward it. Paying cash would not count and could cost more overall.',
      };
    }

    const cashWins = cashAnnual < insuredAnnual;
    if (cashWins) {
      return {
        med,
        insuredAnnual,
        cashAnnual,
        recommend: 'cash',
        savings: insuredAnnual - cashAnnual,
        reason:
          `Cash + coupon is cheaper than your insured copay. Heads up: these dollars do not count toward your deductible or OOP max` +
          (plan.accumulatorStatus === 'unknown'
            ? ' (your plan has not disclosed its accumulator policy).'
            : '.'),
      };
    }

    return {
      med,
      insuredAnnual,
      cashAnnual,
      recommend: 'insurance',
      savings: 0,
      reason:
        'Your insured copay is at or below the cash+coupon price, and it counts toward your deductible/OOP max.',
    };
  });

  const allInsuredCost = routes.reduce((s, r) => s + r.insuredAnnual, 0);
  const recommendedCost = routes.reduce(
    (s, r) => s + (r.recommend === 'cash' ? r.cashAnnual : r.insuredAnnual),
    0,
  );
  const totalSavings = Math.max(0, allInsuredCost - recommendedCost);

  const headline = reachesOopMax
    ? 'Bill everything through insurance — you reach your out-of-pocket max'
    : totalSavings > 0
      ? `Route the flagged drugs to cash + coupon and ${certainty === 'likely' ? 'likely ' : ''}save big`
      : 'Insurance is already your best route for these drugs';

  return {
    routes,
    reachesOopMax,
    totalSavings,
    allInsuredCost,
    recommendedCost,
    certainty,
    headline,
  };
}

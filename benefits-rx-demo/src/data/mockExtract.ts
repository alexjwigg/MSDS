import type { ExtractedPlan, ExtractionResult, Gap } from '../types';

// ---------------------------------------------------------------------------
// Pre-seeded abstraction of an uploaded benefits document. In MOCK mode this is
// returned instantly so live demos are reliable. The shape mirrors what the
// LIVE Anthropic extraction is asked to produce.
// ---------------------------------------------------------------------------

export const MOCK_EXTRACTED: ExtractedPlan = {
  source: 'Summary of Benefits and Coverage (uploaded)',
  planName: 'Meridian Choice PPO 2500',
  fundingType: 'selfFunded',
  network: 'Meridian National PPO',
  deductible: { individual: 2500, family: 5000 },
  oopMax: { individual: 6500, family: 13000 },
  coinsurance: 0.2,
  rxTiers: [
    { tier: 1, copay: 10 },
    { tier: 2, copay: 45 },
    { tier: 3, copay: 85 },
    { tier: 4, coinsurance: 0.3 },
  ],
  hsaEligible: false,
  employerHsaContribution: 0,
  accumulatorStatus: 'unknown',
  fsaOffered: true,
  dependentCareFsaOffered: true,
  notableBenefits: [
    '$0 telehealth visits',
    'Free preventive screenings (in-network)',
    'Lifestyle Spending Account: $500/yr',
    'Wellness reward: up to $300 for completing a health assessment',
  ],
  confidence: 0.86,
};

export function buildGaps(plan: ExtractedPlan): Gap[] {
  const gaps: Gap[] = [];

  if (plan.accumulatorStatus === 'unknown') {
    gaps.push({
      id: 'accumulator-unknown',
      title: 'Copay accumulator policy not disclosed',
      detail:
        'The document does not state whether manufacturer coupon dollars count toward your deductible/OOP max. Rx routing recommendations are labeled "likely" until confirmed. Ask HR or the PBM.',
      severity: 'high',
    });
  }
  if (!plan.hsaEligible && plan.fsaOffered) {
    gaps.push({
      id: 'no-hsa',
      title: 'No HSA on this plan',
      detail:
        'This plan is not HSA-eligible, so you lose the triple-tax-advantaged HSA. If your employer offers an HDHP+HSA option, compare it — especially if you can capture an HSA match.',
      severity: 'medium',
    });
  }
  if (plan.fsaOffered) {
    gaps.push({
      id: 'fsa-unfunded',
      title: 'Health FSA available but unconfigured',
      detail:
        'A Health FSA is offered. Pre-tax your predictable copays and planned out-of-pocket spend — but remember it is use-it-or-lose-it.',
      severity: 'medium',
    });
  }
  if (plan.dependentCareFsaOffered) {
    gaps.push({
      id: 'dcfsa',
      title: 'Dependent Care FSA available',
      detail:
        'If you pay for daycare, preschool, or eldercare, a Dependent Care FSA can shelter up to $5,000 pre-tax. Not currently elected.',
      severity: 'low',
    });
  }
  if (plan.notableBenefits.some((b) => /lifestyle/i.test(b))) {
    gaps.push({
      id: 'lsa-unused',
      title: 'Lifestyle Spending Account looks unused',
      detail:
        'There is an LSA balance available. It typically does not roll over — use it on eligible wellness purchases before year end.',
      severity: 'low',
    });
  }
  gaps.push({
    id: 'preventive',
    title: 'Free preventive care available',
    detail:
      'In-network preventive screenings are covered at 100%. Make sure annual physicals and recommended screenings are scheduled.',
    severity: 'info',
  });

  return gaps;
}

export const MOCK_RESULT: ExtractionResult = {
  mode: 'MOCK',
  extracted: MOCK_EXTRACTED,
  gaps: buildGaps(MOCK_EXTRACTED),
};

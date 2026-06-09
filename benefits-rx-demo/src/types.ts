// ---------------------------------------------------------------------------
// Core domain model for the Benefits & Rx demo.
// Results are COMPUTED from this seed data (see src/lib/*), never hardcoded.
// ---------------------------------------------------------------------------

export type RxTier = {
  tier: number;
  /** Flat dollar copay for a fill at this tier (mutually exclusive with coinsurance). */
  copay?: number;
  /** Coinsurance share (0.2 = 20%) of the drug's allowed cost at this tier. */
  coinsurance?: number;
};

/**
 * Whether manufacturer copay-card / coupon dollars are credited toward the
 * member's deductible and out-of-pocket maximum ("accumulator adjustment").
 * - 'counts'        : coupon dollars count toward deductible/OOP max.
 * - 'doesNotCount'  : a copay accumulator is in place; coupon dollars do NOT count.
 * - 'unknown'       : not disclosed in the plan docs -> routing labeled "likely".
 */
export type AccumulatorStatus = 'counts' | 'doesNotCount' | 'unknown';

export type Plan = {
  name: string;
  fundingType: 'selfFunded' | 'fullyInsured';
  state: string;
  premiumMonthlyEmployee: number;
  deductible: number;
  oopMax: number;
  coinsurance: number; // 0.2 = 20%
  rxTiers: RxTier[];
  hsaEligible: boolean;
  employerHsaContribution: number;
  accumulatorStatus: AccumulatorStatus;
};

export type Med = {
  name: string;
  tier: number;
  /** Estimated member cost per fill when billed through insurance. */
  monthlyInsuredCost: number;
  /** Estimated member cost per fill when paying cash with a coupon/savings card. */
  monthlyCashCouponCost: number;
  expectedFillsPerYear: number;
};

export type Incentives = {
  lsaBalance: number; // unused lifestyle spending account balance
  wellnessReward: number; // reward $ available for completing wellness activities
  hsaMatch: number; // employer HSA match still available
  freeScreenings: string[];
  telehealth: boolean;
};

export type Persona = {
  id: string;
  label: string;
  /** Short human description shown on the landing chooser. */
  blurb: string;
  plans: Plan[];
  meds: Med[];
  incentives: Incentives;
  expectedMedicalSpend: number; // expected annual allowed medical (non-Rx) spend
  /** Optional dependent-care spend for Dependent Care FSA sizing. */
  dependentCareSpend?: number;
};

// ---- Upload / extraction model -------------------------------------------

export type GapSeverity = 'high' | 'medium' | 'low' | 'info';

export type Gap = {
  id: string;
  title: string;
  detail: string;
  severity: GapSeverity;
};

/** Structured JSON abstracted from an uploaded benefits document. */
export type ExtractedPlan = {
  source: string;
  planName: string;
  fundingType: string;
  network: string;
  deductible: { individual: number; family: number };
  oopMax: { individual: number; family: number };
  coinsurance: number;
  rxTiers: RxTier[];
  hsaEligible: boolean;
  employerHsaContribution: number;
  accumulatorStatus: AccumulatorStatus;
  fsaOffered: boolean;
  dependentCareFsaOffered: boolean;
  notableBenefits: string[];
  confidence: number; // 0..1
};

export type ExtractionResult = {
  mode: 'MOCK' | 'LIVE';
  extracted: ExtractedPlan;
  gaps: Gap[];
};

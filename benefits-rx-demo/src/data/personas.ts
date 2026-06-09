import type { Persona } from '../types';

// ---------------------------------------------------------------------------
// Seeded demo personas. Numbers are realistic but illustrative.
// All downstream results (cost projections, Rx routing, FSA/HSA sizing) are
// COMPUTED from these inputs in src/lib/* — nothing here is a hardcoded result.
// ---------------------------------------------------------------------------

export const PERSONAS: Persona[] = [
  // -------------------------------------------------------------------------
  // HERO persona: on a GLP-1. A manufacturer savings card makes cash+coupon
  // dramatically cheaper than the insured tier-3 copay, and this person does
  // NOT reach their OOP max -> big animated savings number on the hero card.
  // -------------------------------------------------------------------------
  {
    id: 'glp1',
    label: 'Jordan, 41 — on a GLP-1',
    blurb: 'PPO with an HSA option. Takes a GLP-1 plus two maintenance meds.',
    expectedMedicalSpend: 2400,
    plans: [
      {
        name: 'Acme PPO 1500',
        fundingType: 'selfFunded',
        state: 'TX',
        premiumMonthlyEmployee: 310,
        deductible: 1500,
        oopMax: 6000,
        coinsurance: 0.2,
        rxTiers: [
          { tier: 1, copay: 10 },
          { tier: 2, copay: 45 },
          { tier: 3, copay: 90 },
          { tier: 4, coinsurance: 0.3 },
        ],
        hsaEligible: false,
        employerHsaContribution: 0,
        accumulatorStatus: 'unknown',
      },
    ],
    meds: [
      // GLP-1: insured specialty copay is steep; manufacturer card ~ $25/mo.
      { name: 'GLP-1 (semaglutide)', tier: 4, monthlyInsuredCost: 280, monthlyCashCouponCost: 25, expectedFillsPerYear: 12 },
      { name: 'Atorvastatin (statin)', tier: 1, monthlyInsuredCost: 12, monthlyCashCouponCost: 6, expectedFillsPerYear: 12 },
      { name: 'Lisinopril (BP)', tier: 1, monthlyInsuredCost: 10, monthlyCashCouponCost: 4, expectedFillsPerYear: 12 },
    ],
    incentives: {
      lsaBalance: 500,
      wellnessReward: 300,
      hsaMatch: 0,
      freeScreenings: ['Annual physical', 'A1C / metabolic panel', 'Blood pressure check'],
      telehealth: true,
    },
  },

  // -------------------------------------------------------------------------
  // Healthy high-earner on an HDHP+HSA. Won't touch the deductible, so cash+
  // coupon beats insured copays on several routine meds. Big HSA headroom.
  // -------------------------------------------------------------------------
  {
    id: 'healthy',
    label: 'Maya, 29 — healthy high-earner',
    blurb: 'HDHP + HSA. Low utilization, leaves HSA match and LSA on the table.',
    expectedMedicalSpend: 650,
    plans: [
      {
        name: 'Acme HDHP 2800 + HSA',
        fundingType: 'selfFunded',
        state: 'CA',
        premiumMonthlyEmployee: 95,
        deductible: 2800,
        oopMax: 5500,
        coinsurance: 0.2,
        rxTiers: [
          { tier: 1, copay: 15 },
          { tier: 2, copay: 50 },
          { tier: 3, copay: 95 },
          { tier: 4, coinsurance: 0.3 },
        ],
        hsaEligible: true,
        employerHsaContribution: 750,
        accumulatorStatus: 'counts',
      },
    ],
    meds: [
      { name: 'Combined oral contraceptive', tier: 2, monthlyInsuredCost: 45, monthlyCashCouponCost: 9, expectedFillsPerYear: 12 },
      { name: 'Cetirizine (allergy)', tier: 2, monthlyInsuredCost: 38, monthlyCashCouponCost: 8, expectedFillsPerYear: 12 },
      { name: 'Sumatriptan (migraine, PRN)', tier: 2, monthlyInsuredCost: 60, monthlyCashCouponCost: 18, expectedFillsPerYear: 6 },
    ],
    incentives: {
      lsaBalance: 750,
      wellnessReward: 400,
      hsaMatch: 500,
      freeScreenings: ['Annual physical', 'Cervical cancer screening', 'Mental health check-in'],
      telehealth: true,
    },
  },

  // -------------------------------------------------------------------------
  // Family with chronic meds + a child in dependent care. High utilization
  // reaches the OOP max -> routing recommends INSURANCE for everything,
  // because every dollar counts toward the max that's going to be hit anyway.
  // Shows the "compare plans" toggle (two plan options).
  // -------------------------------------------------------------------------
  {
    id: 'family',
    label: 'The Garcias — family with chronic meds',
    blurb: 'Two working parents, two kids, daycare. High utilization, two plan choices.',
    // High enough (chronic care + a planned surgery year) to reach the OOP max
    // under the PPO — demonstrating the "bill everything through insurance" path.
    expectedMedicalSpend: 32000,
    dependentCareSpend: 9200,
    plans: [
      {
        name: 'Acme PPO 3000 (family)',
        fundingType: 'fullyInsured',
        state: 'NY',
        premiumMonthlyEmployee: 520,
        deductible: 3000,
        oopMax: 9000,
        coinsurance: 0.2,
        rxTiers: [
          { tier: 1, copay: 10 },
          { tier: 2, copay: 40 },
          { tier: 3, copay: 80 },
          { tier: 4, coinsurance: 0.3 },
        ],
        hsaEligible: false,
        employerHsaContribution: 0,
        accumulatorStatus: 'doesNotCount',
      },
      {
        name: 'Acme HDHP 5000 + HSA (family)',
        fundingType: 'fullyInsured',
        state: 'NY',
        premiumMonthlyEmployee: 300,
        deductible: 5000,
        oopMax: 10000,
        coinsurance: 0.2,
        rxTiers: [
          { tier: 1, copay: 12 },
          { tier: 2, copay: 45 },
          { tier: 3, copay: 90 },
          { tier: 4, coinsurance: 0.3 },
        ],
        hsaEligible: true,
        employerHsaContribution: 1500,
        accumulatorStatus: 'doesNotCount',
      },
    ],
    meds: [
      { name: 'Insulin (long-acting)', tier: 3, monthlyInsuredCost: 80, monthlyCashCouponCost: 35, expectedFillsPerYear: 12 },
      { name: 'Albuterol inhaler', tier: 2, monthlyInsuredCost: 40, monthlyCashCouponCost: 30, expectedFillsPerYear: 6 },
      { name: 'Adderall XR (ADHD)', tier: 2, monthlyInsuredCost: 40, monthlyCashCouponCost: 55, expectedFillsPerYear: 12 },
      { name: 'Levothyroxine (thyroid)', tier: 1, monthlyInsuredCost: 10, monthlyCashCouponCost: 7, expectedFillsPerYear: 12 },
    ],
    incentives: {
      lsaBalance: 250,
      wellnessReward: 600,
      hsaMatch: 1500,
      freeScreenings: ['Well-child visits', 'Diabetic eye exam', 'Annual physical (x2)'],
      telehealth: true,
    },
  },
];

// ---------------------------------------------------------------------------
// PERSONA_REAL — stub for pasting a real, de-identified benefit JSON.
// Left intentionally as a separate constant so a real plan can be dropped in
// without disturbing the seeded demo personas above. If filled out (id set to
// something truthy other than "REPLACE_ME"), it is appended to the chooser.
// ---------------------------------------------------------------------------
export const PERSONA_REAL: Persona = {
  id: 'REPLACE_ME',
  label: 'Real plan (paste here)',
  blurb: 'Paste a de-identified real benefit JSON into PERSONA_REAL in src/data/personas.ts.',
  expectedMedicalSpend: 0,
  plans: [
    {
      name: '',
      fundingType: 'selfFunded',
      state: '',
      premiumMonthlyEmployee: 0,
      deductible: 0,
      oopMax: 0,
      coinsurance: 0.2,
      rxTiers: [{ tier: 1, copay: 0 }],
      hsaEligible: false,
      employerHsaContribution: 0,
      accumulatorStatus: 'unknown',
    },
  ],
  meds: [],
  incentives: {
    lsaBalance: 0,
    wellnessReward: 0,
    hsaMatch: 0,
    freeScreenings: [],
    telehealth: false,
  },
};

/** All personas available in the chooser (real one appended only if filled in). */
export const ALL_PERSONAS: Persona[] =
  PERSONA_REAL.id && PERSONA_REAL.id !== 'REPLACE_ME'
    ? [...PERSONAS, PERSONA_REAL]
    : PERSONAS;

// Illustrative IRS-style contribution limits used for FSA/HSA sizing.
// These are demo figures; not tax advice. Update annually if reused.
export const LIMITS = {
  healthFsa: 3300,
  hsaIndividual: 4300,
  hsaFamily: 8550,
  dependentCareFsa: 5000,
};

export const money = (n: number): string =>
  n.toLocaleString('en-US', {
    style: 'currency',
    currency: 'USD',
    maximumFractionDigits: 0,
  });

export const money2 = (n: number): string =>
  n.toLocaleString('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });

export const clamp = (n: number, lo: number, hi: number) =>
  Math.max(lo, Math.min(hi, n));

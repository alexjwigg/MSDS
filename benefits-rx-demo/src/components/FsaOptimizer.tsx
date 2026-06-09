import type { Persona, Plan } from '../types';
import { computeOptimizer } from '../lib/fsaOptimizer';
import { money } from '../lib/constants';

function Stat({
  label,
  value,
  sub,
  tone = 'default',
}: {
  label: string;
  value: string;
  sub?: string;
  tone?: 'default' | 'brand' | 'muted';
}) {
  const valueClass =
    tone === 'brand'
      ? 'text-brand-600'
      : tone === 'muted'
        ? 'text-ink-500'
        : 'text-ink-900';
  return (
    <div className="rounded-xl bg-slate-50 p-3">
      <div className="text-xs font-medium text-ink-500">{label}</div>
      <div className={`tnum mt-0.5 text-xl font-bold ${valueClass}`}>{value}</div>
      {sub && <div className="mt-1 text-xs leading-snug text-ink-500">{sub}</div>}
    </div>
  );
}

export default function FsaOptimizer({
  persona,
  plan,
}: {
  persona: Persona;
  plan: Plan;
}) {
  const o = computeOptimizer(persona, plan);

  return (
    <section className="card animate-fadeup">
      <span className="card-title">FSA / HSA optimizer</span>
      <p className="mt-1 text-sm text-ink-500">
        Pre-tax the spend you can predict. Recommendations computed from your
        meds and expected costs.
      </p>

      <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
        <Stat
          label="Health FSA election"
          value={money(o.healthFsaRecommended)}
          tone="brand"
          sub={`Predictable copays ${money(o.predictableRxCopays)} + planned items ${money(
            o.plannedOtherItems,
          )}. ⚠️ Use-it-or-lose-it — don't over-elect.`}
        />
        {o.hsaEligible ? (
          <Stat
            label="HSA contribution"
            value={money(o.hsaRecommended)}
            tone="brand"
            sub={`Fills your ${money(o.hsaLimit)} limit after the employer's ${money(
              o.employerHsaContribution,
            )}. ${o.hsaMatchNote}`}
          />
        ) : (
          <Stat
            label="HSA contribution"
            value="Not eligible"
            tone="muted"
            sub={o.hsaMatchNote}
          />
        )}
        {o.dependentCareRecommended > 0 ? (
          <Stat
            label="Dependent Care FSA"
            value={money(o.dependentCareRecommended)}
            sub={`Sized to your dependent-care spend, capped at the ${money(
              5000,
            )} limit. Separate from the Health FSA.`}
          />
        ) : (
          <Stat
            label="Dependent Care FSA"
            value="Not needed"
            tone="muted"
            sub="No dependent-care spend on file for this persona."
          />
        )}
        <Stat
          label="OTC-eligible spend reminder"
          value={`~${money(o.otcEligibleEstimate)}`}
          sub="FSA/HSA cards cover OTC meds, first-aid, sunscreen, and your cash+coupon Rx. Don't leave it on the table."
        />
      </div>
    </section>
  );
}

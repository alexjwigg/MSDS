import { useState } from 'react';
import type { Plan, Med } from '../types';
import { computeRouting, type MedRoute } from '../lib/rxRouting';
import { money } from '../lib/constants';
import { AnimatedMoney } from './AnimatedNumber';

function RouteBadge({ route }: { route: MedRoute['recommend'] }) {
  return route === 'cash' ? (
    <span className="pill bg-brand-100 text-brand-700">
      💳 Pay cash + coupon
    </span>
  ) : (
    <span className="pill bg-slate-100 text-ink-700">🏥 Bill insurance</span>
  );
}

function MedRow({ r }: { r: MedRoute }) {
  const [open, setOpen] = useState(false);
  const cheaper = Math.min(r.insuredAnnual, r.cashAnnual);
  const dearer = Math.max(r.insuredAnnual, r.cashAnnual);
  return (
    <>
      <tr className="border-t border-slate-100 align-middle">
        <td className="py-3 pr-2">
          <div className="font-medium text-ink-900">{r.med.name}</div>
          <div className="text-xs text-ink-500">
            tier {r.med.tier} · {r.med.expectedFillsPerYear} fills/yr
          </div>
        </td>
        <td className="py-3 px-2 text-right tnum">
          <span
            className={
              r.recommend === 'insurance'
                ? 'font-semibold text-ink-900'
                : 'text-ink-500'
            }
          >
            {money(r.insuredAnnual)}
          </span>
        </td>
        <td className="py-3 px-2 text-right tnum">
          <span
            className={
              r.recommend === 'cash'
                ? 'font-semibold text-ink-900'
                : 'text-ink-500'
            }
          >
            {money(r.cashAnnual)}
          </span>
        </td>
        <td className="py-3 px-2">
          <RouteBadge route={r.recommend} />
        </td>
        <td className="py-3 pl-2 text-right tnum">
          {r.savings > 0 ? (
            <span className="font-semibold text-brand-600">
              −{money(r.savings)}
            </span>
          ) : (
            <span className="text-ink-500">—</span>
          )}
        </td>
        <td className="py-3 pl-2 text-right">
          <button
            onClick={() => setOpen((o) => !o)}
            className="text-xs font-medium text-brand-600 hover:underline"
            aria-expanded={open}
          >
            {open ? 'Hide' : 'Why?'}
          </button>
        </td>
      </tr>
      {open && (
        <tr className="bg-slate-50/60">
          <td colSpan={6} className="px-2 py-3 text-xs leading-relaxed text-ink-700">
            {r.reason}{' '}
            <span className="text-ink-500">
              (cheaper route {money(cheaper)} vs {money(dearer)}.)
            </span>
          </td>
        </tr>
      )}
    </>
  );
}

export default function RxRoutingCard({
  plan,
  meds,
  expectedMedicalSpend,
}: {
  plan: Plan;
  meds: Med[];
  expectedMedicalSpend: number;
}) {
  const routing = computeRouting(plan, meds, expectedMedicalSpend);

  return (
    <section className="card animate-fadeup ring-2 ring-brand-200">
      <div className="flex items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="card-title text-brand-700">Rx routing</span>
            <span className="pill bg-brand-600 text-white">HERO</span>
          </div>
          <h2 className="mt-1 text-lg font-bold text-ink-900">
            {routing.headline}
          </h2>
        </div>
      </div>

      {/* Big animated net savings */}
      <div className="mt-4 rounded-2xl bg-gradient-to-br from-brand-600 to-brand-700 p-5 text-white">
        <div className="text-xs font-medium uppercase tracking-wide text-brand-100">
          {routing.reachesOopMax
            ? 'Best move this year'
            : `Net annual savings${routing.certainty === 'likely' ? ' (likely)' : ''}`}
        </div>
        {routing.reachesOopMax ? (
          <div className="mt-1 text-2xl font-extrabold">
            Bill everything through insurance
          </div>
        ) : (
          <div className="mt-1 flex items-baseline gap-2">
            <AnimatedMoney
              value={routing.totalSavings}
              className="text-5xl font-extrabold tracking-tight tnum"
            />
            <span className="text-brand-100">/ year</span>
          </div>
        )}
        <div className="mt-1 text-sm text-brand-100">
          {routing.reachesOopMax
            ? 'Your projected spend reaches your out-of-pocket max, so every insured dollar counts toward it.'
            : `If you billed all of these through insurance you'd pay ${money(
                routing.allInsuredCost,
              )}. Following the routing below, you'd pay ${money(
                routing.recommendedCost,
              )}.`}
        </div>
      </div>

      {/* Per-med routing table */}
      <div className="mt-4 overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-xs uppercase tracking-wide text-ink-500">
              <th className="pb-2 pr-2 font-medium">Medication</th>
              <th className="pb-2 px-2 text-right font-medium">Insured / yr</th>
              <th className="pb-2 px-2 text-right font-medium">Cash + coupon / yr</th>
              <th className="pb-2 px-2 font-medium">Recommendation</th>
              <th className="pb-2 pl-2 text-right font-medium">You save</th>
              <th className="pb-2 pl-2" />
            </tr>
          </thead>
          <tbody>
            {routing.routes.map((r) => (
              <MedRow key={r.med.name} r={r} />
            ))}
          </tbody>
        </table>
      </div>

      {routing.certainty === 'likely' && (
        <p className="mt-4 rounded-xl bg-amber-50 px-3 py-2 text-xs text-amber-800 ring-1 ring-amber-100">
          ⚠️ Your plan hasn't disclosed its copay-accumulator policy, so we've
          labeled these recommendations <strong>likely</strong>. Cash + coupon
          dollars usually don't count toward your deductible/OOP max — confirm
          with HR or your PBM. (Flagged in the Needs &amp; Gaps panel.)
        </p>
      )}
    </section>
  );
}

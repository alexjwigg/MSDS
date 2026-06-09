import { useState } from 'react';
import { money } from '../lib/constants';

/**
 * Calibration / learning loop: let the user confirm or correct ONE real number
 * they actually paid (their annual medical out-of-pocket spend). When they
 * apply it, the whole dashboard re-renders off the new estimate — making the
 * "the model learns from you" loop visible in the demo.
 */
export default function Calibration({
  baseline,
  current,
  onApply,
  onReset,
}: {
  baseline: number;
  current: number;
  onApply: (value: number) => void;
  onReset: () => void;
}) {
  const [draft, setDraft] = useState<string>(String(current));
  const calibrated = current !== baseline;

  const apply = () => {
    const n = Number(draft);
    if (!Number.isFinite(n) || n < 0) return;
    onApply(Math.round(n));
  };

  return (
    <section className="card animate-fadeup">
      <div className="flex items-baseline justify-between gap-2">
        <span className="card-title">Calibration</span>
        {calibrated && (
          <span className="pill bg-brand-100 text-brand-700">✓ Calibrated</span>
        )}
      </div>
      <p className="mt-1 text-sm text-ink-500">
        We estimate your non-Rx medical spend at{' '}
        <span className="font-medium text-ink-700">{money(baseline)}</span>. Tell
        us what you actually paid last year and every projection re-renders.
      </p>

      <div className="mt-4 flex flex-wrap items-end gap-3">
        <label className="flex-1 min-w-[180px]">
          <span className="text-xs font-medium text-ink-500">
            Your actual annual medical spend
          </span>
          <div className="mt-1 flex items-center rounded-xl ring-1 ring-slate-200 focus-within:ring-2 focus-within:ring-brand-400">
            <span className="pl-3 text-ink-500">$</span>
            <input
              type="number"
              min={0}
              step={100}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && apply()}
              className="tnum w-full rounded-xl bg-transparent px-2 py-2.5 text-ink-900 outline-none"
            />
          </div>
        </label>
        <button onClick={apply} className="btn-primary">
          Re-estimate
        </button>
        {calibrated && (
          <button onClick={onReset} className="btn-ghost">
            Reset
          </button>
        )}
      </div>

      {calibrated && (
        <p className="mt-3 rounded-xl bg-brand-50 px-3 py-2 text-xs text-brand-700 ring-1 ring-brand-100">
          Updated from {money(baseline)} → {money(current)}. The scenario fan, Rx
          routing, and FSA/HSA sizing above all reflect this number now.
        </p>
      )}
    </section>
  );
}

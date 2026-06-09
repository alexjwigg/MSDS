import type { ExtractionResult, Persona } from '../types';
import { ALL_PERSONAS } from '../data/personas';
import { computeRouting } from '../lib/rxRouting';
import { money } from '../lib/constants';
import UploadFlow from './UploadFlow';

function PersonaCard({
  persona,
  onPick,
}: {
  persona: Persona;
  onPick: (p: Persona) => void;
}) {
  const plan = persona.plans[0];
  const routing = computeRouting(plan, persona.meds, persona.expectedMedicalSpend);
  const teaser = routing.reachesOopMax
    ? 'Hits OOP max → bill insurance'
    : routing.totalSavings > 0
      ? `Save ${money(routing.totalSavings)}/yr on Rx`
      : 'Insurance is already optimal';

  return (
    <button
      onClick={() => onPick(persona)}
      className="card group text-left transition-transform hover:-translate-y-0.5 hover:shadow-lg"
    >
      <div className="flex items-center justify-between">
        <span className="font-semibold text-ink-900">{persona.label}</span>
        <span className="text-ink-300 transition-transform group-hover:translate-x-0.5">
          →
        </span>
      </div>
      <p className="mt-1 text-sm text-ink-500">{persona.blurb}</p>
      <div className="mt-3 flex flex-wrap gap-2">
        <span className="pill bg-brand-100 text-brand-700">{teaser}</span>
        <span className="pill bg-slate-100 text-ink-700">
          {persona.plans.length > 1
            ? `${persona.plans.length} plan options`
            : plan.name}
        </span>
      </div>
    </button>
  );
}

export default function Landing({
  onPickPersona,
  onUpload,
}: {
  onPickPersona: (p: Persona) => void;
  onUpload: (r: ExtractionResult) => void;
}) {
  return (
    <div className="mx-auto max-w-6xl px-4">
      {/* Hero */}
      <header className="pt-14 pb-10 text-center sm:pt-20">
        <span className="pill mx-auto bg-brand-100 text-brand-700">
          💊 Benefits &amp; Rx · Investor demo
        </span>
        <h1 className="mx-auto mt-4 max-w-3xl text-4xl font-extrabold tracking-tight text-ink-900 sm:text-5xl">
          See what your benefits are{' '}
          <span className="text-brand-600">really worth.</span>
        </h1>
        <p className="mx-auto mt-4 max-w-2xl text-lg text-ink-500">
          We project your annual cost, tell you per-medication whether to bill
          insurance or pay cash with a coupon, and surface the benefits you're
          leaving on the table.
        </p>
      </header>

      {/* Persona chooser */}
      <section>
        <h2 className="text-sm font-semibold uppercase tracking-wide text-ink-500">
          Pick a preloaded persona
        </h2>
        <div className="mt-3 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {ALL_PERSONAS.map((p) => (
            <PersonaCard key={p.id} persona={p} onPick={onPickPersona} />
          ))}
        </div>
      </section>

      {/* Divider */}
      <div className="my-8 flex items-center gap-4 text-xs font-medium uppercase tracking-wide text-ink-300">
        <span className="h-px flex-1 bg-slate-200" />
        or
        <span className="h-px flex-1 bg-slate-200" />
      </div>

      {/* Upload */}
      <section className="pb-6">
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-ink-500">
          Upload my benefits
        </h2>
        <UploadFlow onResult={onUpload} />
      </section>
    </div>
  );
}

import type { ExtractionResult, GapSeverity } from '../types';
import JsonViewer from './JsonViewer';

const SEV_STYLES: Record<GapSeverity, { dot: string; pill: string; label: string }> = {
  high: { dot: 'bg-rose-500', pill: 'bg-rose-100 text-rose-700', label: 'High' },
  medium: { dot: 'bg-amber-500', pill: 'bg-amber-100 text-amber-700', label: 'Medium' },
  low: { dot: 'bg-sky-500', pill: 'bg-sky-100 text-sky-700', label: 'Low' },
  info: { dot: 'bg-slate-400', pill: 'bg-slate-100 text-ink-500', label: 'Info' },
};

const SEV_ORDER: GapSeverity[] = ['high', 'medium', 'low', 'info'];

export default function NeedsGapsPanel({ result }: { result: ExtractionResult }) {
  const gaps = [...result.gaps].sort(
    (a, b) => SEV_ORDER.indexOf(a.severity) - SEV_ORDER.indexOf(b.severity),
  );

  return (
    <section className="card animate-fadeup">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="card-title">Needs &amp; gaps — from your upload</span>
        <div className="flex items-center gap-2">
          <span className="pill bg-slate-100 text-ink-700">
            {result.mode === 'LIVE' ? 'Live extraction' : 'Mock extraction'}
          </span>
          <span className="pill bg-brand-100 text-brand-700">
            {(result.extracted.confidence * 100).toFixed(0)}% confidence
          </span>
        </div>
      </div>

      <p className="mt-1 text-sm text-ink-500">
        We abstracted your benefits document into structured data and ran a
        needs/gaps analysis. Here's what we found.
      </p>

      <div className="mt-4 grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Gaps list */}
        <div>
          <h3 className="text-sm font-semibold text-ink-700">
            Flagged gaps ({gaps.length})
          </h3>
          <ul className="mt-3 space-y-2">
            {gaps.map((g) => {
              const s = SEV_STYLES[g.severity];
              return (
                <li key={g.id} className="rounded-xl bg-slate-50 p-3">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className={`h-2 w-2 rounded-full ${s.dot}`} />
                      <span className="font-medium text-ink-900">{g.title}</span>
                    </div>
                    <span className={`pill ${s.pill}`}>{s.label}</span>
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-ink-500">
                    {g.detail}
                  </p>
                </li>
              );
            })}
          </ul>
        </div>

        {/* Extracted JSON */}
        <div>
          <h3 className="text-sm font-semibold text-ink-700">
            Extracted data points
          </h3>
          <div className="mt-3">
            <JsonViewer data={result.extracted} />
          </div>
          {result.extracted.notableBenefits.length > 0 && (
            <div className="mt-3 flex flex-wrap gap-2">
              {result.extracted.notableBenefits.map((b) => (
                <span key={b} className="pill bg-brand-50 text-brand-700">
                  ✓ {b}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

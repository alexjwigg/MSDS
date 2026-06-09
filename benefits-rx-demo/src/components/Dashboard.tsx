import type { ExtractionResult, Persona } from '../types';
import RxRoutingCard from './RxRoutingCard';
import ScenarioFan from './ScenarioFan';
import FsaOptimizer from './FsaOptimizer';
import IncentivesCard from './IncentivesCard';
import Calibration from './Calibration';
import NeedsGapsPanel from './NeedsGapsPanel';
import UploadFlow from './UploadFlow';

export default function Dashboard({
  persona,
  activePlanIndex,
  onChangePlan,
  effectiveMedicalSpend,
  onCalibrate,
  onResetCalibration,
  extraction,
  onUpload,
}: {
  persona: Persona;
  activePlanIndex: number;
  onChangePlan: (i: number) => void;
  effectiveMedicalSpend: number;
  onCalibrate: (value: number) => void;
  onResetCalibration: () => void;
  extraction: ExtractionResult | null;
  onUpload: (r: ExtractionResult) => void;
}) {
  const plan = persona.plans[activePlanIndex];

  return (
    <div className="mx-auto max-w-6xl px-4 pb-10">
      {/* Persona / plan header */}
      <div className="flex flex-wrap items-center justify-between gap-3 py-6">
        <div>
          <h1 className="text-2xl font-bold text-ink-900">{persona.label}</h1>
          <p className="text-sm text-ink-500">{persona.blurb}</p>
        </div>
        {persona.plans.length > 1 && (
          <label className="flex items-center gap-2 text-sm text-ink-700">
            <span className="text-ink-500">Plan:</span>
            <select
              value={activePlanIndex}
              onChange={(e) => onChangePlan(Number(e.target.value))}
              className="rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-sm text-ink-900"
            >
              {persona.plans.map((p, i) => (
                <option key={p.name} value={i}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      {/* HERO first */}
      <div className="grid grid-cols-1 gap-5">
        <RxRoutingCard
          plan={plan}
          meds={persona.meds}
          expectedMedicalSpend={effectiveMedicalSpend}
        />

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <ScenarioFan
            plans={persona.plans}
            activePlan={activePlanIndex}
            meds={persona.meds}
            expectedMedicalSpend={effectiveMedicalSpend}
          />
          <FsaOptimizer persona={persona} plan={plan} />
        </div>

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <IncentivesCard incentives={persona.incentives} />
          <Calibration
            baseline={persona.expectedMedicalSpend}
            current={effectiveMedicalSpend}
            onApply={onCalibrate}
            onReset={onResetCalibration}
          />
        </div>

        {/* Needs & gaps (from upload) */}
        {extraction ? (
          <NeedsGapsPanel result={extraction} />
        ) : (
          <section className="card animate-fadeup">
            <span className="card-title">Needs &amp; gaps</span>
            <p className="mt-1 mb-4 text-sm text-ink-500">
              Upload your benefits document to abstract it into structured data
              and run a needs/gaps analysis.
            </p>
            <UploadFlow onResult={onUpload} variant="compact" />
          </section>
        )}
      </div>
    </div>
  );
}

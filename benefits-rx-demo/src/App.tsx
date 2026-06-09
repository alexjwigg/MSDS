import { useState } from 'react';
import type { ExtractionResult, Persona } from './types';
import { PERSONAS } from './data/personas';
import Landing from './components/Landing';
import Dashboard from './components/Dashboard';
import Footer from './components/Footer';

type View = 'landing' | 'dashboard';

export default function App() {
  const [view, setView] = useState<View>('landing');
  const [persona, setPersona] = useState<Persona | null>(null);
  const [activePlanIndex, setActivePlanIndex] = useState(0);
  const [extraction, setExtraction] = useState<ExtractionResult | null>(null);
  // Calibration override of the persona's expected medical spend (in-memory).
  const [medicalSpendOverride, setMedicalSpendOverride] = useState<number | null>(
    null,
  );

  const pickPersona = (p: Persona) => {
    setPersona(p);
    setActivePlanIndex(0);
    setMedicalSpendOverride(null);
    setView('dashboard');
  };

  const handleUpload = (r: ExtractionResult) => {
    setExtraction(r);
    // If arriving via upload from the landing page, default to the hero persona
    // so the financial cards are populated alongside the needs/gaps analysis.
    if (!persona) {
      setPersona(PERSONAS[0]);
      setActivePlanIndex(0);
      setMedicalSpendOverride(null);
    }
    setView('dashboard');
  };

  const goHome = () => {
    setView('landing');
  };

  const effectiveMedicalSpend =
    medicalSpendOverride ?? persona?.expectedMedicalSpend ?? 0;

  return (
    <div className="flex min-h-full flex-col">
      {/* Top bar */}
      <nav className="sticky top-0 z-10 border-b border-slate-200 bg-white/80 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3">
          <button
            onClick={goHome}
            className="flex items-center gap-2 font-extrabold text-ink-900"
          >
            <span className="text-xl">💊</span>
            <span>
              Benefit<span className="text-brand-600">Lens</span>
            </span>
          </button>
          {view === 'dashboard' && (
            <button onClick={goHome} className="btn-ghost px-3 py-1.5 text-xs">
              ← Switch persona
            </button>
          )}
        </div>
      </nav>

      <main className="flex-1">
        {view === 'landing' || !persona ? (
          <Landing onPickPersona={pickPersona} onUpload={handleUpload} />
        ) : (
          <Dashboard
            persona={persona}
            activePlanIndex={activePlanIndex}
            onChangePlan={setActivePlanIndex}
            effectiveMedicalSpend={effectiveMedicalSpend}
            onCalibrate={setMedicalSpendOverride}
            onResetCalibration={() => setMedicalSpendOverride(null)}
            extraction={extraction}
            onUpload={handleUpload}
          />
        )}
      </main>

      <Footer />
    </div>
  );
}

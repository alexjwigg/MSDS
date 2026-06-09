import { useRef, useState } from 'react';
import type { ExtractionResult } from '../types';
import { LIVE_EXTRACT, extractBenefits } from '../lib/liveExtract';

/**
 * Simulated "upload your benefits" flow. Accepts a file and produces a
 * structured abstraction via extractBenefits() (MOCK by default, LIVE if the
 * env flag + API key are set). Robust for live demos — never throws.
 */
export default function UploadFlow({
  onResult,
  variant = 'full',
}: {
  onResult: (r: ExtractionResult) => void;
  variant?: 'full' | 'compact';
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [fileName, setFileName] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const run = async (file: File | null) => {
    setBusy(true);
    setFileName(file?.name ?? 'sample-benefits.pdf');
    const result = await extractBenefits(file);
    setBusy(false);
    onResult(result);
  };

  const onPick = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] ?? null;
    void run(f);
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const f = e.dataTransfer.files?.[0] ?? null;
    void run(f);
  };

  const compact = variant === 'compact';

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={onDrop}
      className={`rounded-2xl border-2 border-dashed text-center transition-colors ${
        dragOver ? 'border-brand-400 bg-brand-50' : 'border-slate-300 bg-white'
      } ${compact ? 'p-5' : 'p-8'}`}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".pdf,.txt,.md,.json,application/pdf,text/plain"
        className="hidden"
        onChange={onPick}
      />
      <div className={compact ? 'text-2xl' : 'text-4xl'}>📄</div>
      <h3 className={`mt-2 font-semibold text-ink-900 ${compact ? 'text-sm' : 'text-lg'}`}>
        {busy ? 'Analyzing your benefits…' : 'Upload your benefits document'}
      </h3>
      {!compact && (
        <p className="mx-auto mt-1 max-w-sm text-sm text-ink-500">
          Drop a Summary of Benefits PDF (or any file) and we'll abstract it into
          structured data and flag your gaps.
        </p>
      )}

      {busy ? (
        <div className="mt-4 flex items-center justify-center gap-2 text-sm text-brand-600">
          <span className="h-2 w-2 animate-ping rounded-full bg-brand-500" />
          Abstracting {fileName} → structured JSON
        </div>
      ) : (
        <button
          onClick={() => inputRef.current?.click()}
          className="btn-primary mt-4"
        >
          Choose a file
        </button>
      )}

      <p className="mt-3 text-xs text-ink-500">
        Mode:{' '}
        <span className="font-medium text-ink-700">
          {LIVE_EXTRACT ? 'LIVE (Anthropic API)' : 'MOCK (instant, seeded)'}
        </span>
        {' · '}No file is uploaded anywhere in MOCK mode.
      </p>
    </div>
  );
}

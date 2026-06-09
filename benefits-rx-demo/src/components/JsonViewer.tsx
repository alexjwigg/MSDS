import { useState } from 'react';

/** Minimal syntax-highlighted, collapsible JSON viewer (no deps). */
function highlight(json: string): string {
  return json
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(
      /("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g,
      (match) => {
        let cls = 'text-emerald-700'; // number
        if (/^"/.test(match)) {
          cls = /:$/.test(match) ? 'text-sky-700 font-medium' : 'text-amber-700';
        } else if (/true|false/.test(match)) {
          cls = 'text-purple-700';
        } else if (/null/.test(match)) {
          cls = 'text-rose-700';
        }
        return `<span class="${cls}">${match}</span>`;
      },
    );
}

export default function JsonViewer({
  data,
  title = 'Abstracted plan JSON',
  defaultOpen = true,
}: {
  data: unknown;
  title?: string;
  defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const json = JSON.stringify(data, null, 2);

  return (
    <div className="rounded-xl ring-1 ring-slate-200">
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between gap-2 rounded-t-xl bg-slate-50 px-3 py-2 text-left"
        aria-expanded={open}
      >
        <span className="text-sm font-medium text-ink-700">{title}</span>
        <span className="text-xs text-ink-500">{open ? '▲ Hide' : '▼ Show'}</span>
      </button>
      {open && (
        <pre className="tnum max-h-80 overflow-auto rounded-b-xl bg-ink-900 p-4 text-xs leading-relaxed text-slate-200">
          <code dangerouslySetInnerHTML={{ __html: highlight(json) }} />
        </pre>
      )}
    </div>
  );
}

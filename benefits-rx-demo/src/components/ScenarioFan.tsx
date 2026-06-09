import { useState } from 'react';
import {
  Area,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  CartesianGrid,
} from 'recharts';
import type { Plan, Med } from '../types';
import { buildScenarios } from '../lib/costEngine';
import { money } from '../lib/constants';

const ORDER: Array<'healthy' | 'expected' | 'catastrophic'> = [
  'healthy',
  'expected',
  'catastrophic',
];

type Row = {
  scenario: string;
  band: [number, number];
  total: number;
  premium: number;
  oop: number;
};

function planRows(plan: Plan, meds: Med[], expectedMedicalSpend: number): Row[] {
  const scenarios = buildScenarios(plan, meds, expectedMedicalSpend);
  const totals = scenarios.map((s) => s.total);
  const lo = Math.min(...totals);
  return ORDER.map((key) => {
    const s = scenarios.find((x) => x.key === key)!;
    return {
      scenario: s.label,
      band: [lo, s.total],
      total: s.total,
      premium: s.premium,
      oop: s.oop,
    };
  });
}

function CustomTooltip({ active, payload }: any) {
  if (!active || !payload?.length) return null;
  const row: Row = payload[0].payload;
  return (
    <div className="rounded-xl bg-white px-3 py-2 text-xs shadow-card ring-1 ring-slate-100">
      <div className="font-semibold text-ink-900">{row.scenario}</div>
      <div className="mt-1 tnum text-ink-700">Total: {money(row.total)}</div>
      <div className="tnum text-ink-500">Premium: {money(row.premium)}</div>
      <div className="tnum text-ink-500">Out-of-pocket: {money(row.oop)}</div>
    </div>
  );
}

export default function ScenarioFan({
  plans,
  activePlan,
  meds,
  expectedMedicalSpend,
}: {
  plans: Plan[];
  activePlan: number;
  meds: Med[];
  expectedMedicalSpend: number;
}) {
  const multiPlan = plans.length > 1;
  const [compare, setCompare] = useState(false);

  const primary = planRows(plans[activePlan], meds, expectedMedicalSpend);
  const secondary =
    multiPlan && compare
      ? planRows(plans[activePlan === 0 ? 1 : 0], meds, expectedMedicalSpend)
      : null;

  // Merge for charting when comparing.
  const data = primary.map((row, i) => ({
    ...row,
    totalB: secondary ? secondary[i].total : undefined,
  }));

  return (
    <section className="card animate-fadeup">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="card-title">Annual cost — scenario fan</span>
        {multiPlan && (
          <label className="flex cursor-pointer items-center gap-1.5 text-xs text-ink-700">
            <input
              type="checkbox"
              checked={compare}
              onChange={(e) => setCompare(e.target.checked)}
              className="accent-brand-600"
            />
            Compare with other plan
          </label>
        )}
      </div>

      <p className="mt-1 text-sm text-ink-500">
        Total cost (premium + out-of-pocket) for{' '}
        <span className="font-medium text-ink-700">{plans[activePlan].name}</span>{' '}
        if the year turns out healthy, expected, or catastrophic.
      </p>

      <div className="mt-4 h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <defs>
              <linearGradient id="fan" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#1ea582" stopOpacity={0.35} />
                <stop offset="100%" stopColor="#1ea582" stopOpacity={0.04} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#eef2f4" vertical={false} />
            <XAxis dataKey="scenario" tick={{ fontSize: 12, fill: '#48646f' }} axisLine={false} tickLine={false} />
            <YAxis
              tickFormatter={(v) => `$${(v / 1000).toFixed(0)}k`}
              tick={{ fontSize: 12, fill: '#48646f' }}
              axisLine={false}
              tickLine={false}
              width={48}
            />
            <Tooltip content={<CustomTooltip />} />
            <Area
              type="monotone"
              dataKey="band"
              stroke="none"
              fill="url(#fan)"
              isAnimationActive
            />
            <Line
              type="monotone"
              dataKey="total"
              name={plans[activePlan].name}
              stroke="#11856a"
              strokeWidth={3}
              dot={{ r: 4, fill: '#11856a' }}
              isAnimationActive
            />
            {secondary && (
              <Line
                type="monotone"
                dataKey="totalB"
                name="Compared plan"
                stroke="#6366f1"
                strokeWidth={2.5}
                strokeDasharray="5 4"
                dot={{ r: 3, fill: '#6366f1' }}
                isAnimationActive
              />
            )}
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      <div className="mt-3 grid grid-cols-3 gap-2 text-center">
        {primary.map((row) => (
          <div key={row.scenario} className="rounded-xl bg-slate-50 p-2">
            <div className="text-xs text-ink-500">{row.scenario}</div>
            <div className="tnum text-sm font-semibold text-ink-900">
              {money(row.total)}
            </div>
          </div>
        ))}
      </div>
      {secondary && (
        <p className="mt-2 text-xs text-indigo-600">
          Dashed line = {plans[activePlan === 0 ? 1 : 0].name} for the same
          utilization.
        </p>
      )}
    </section>
  );
}

import type { Incentives } from '../types';
import { money } from '../lib/constants';

type Nudge = {
  icon: string;
  label: string;
  value: string;
  nudge: string;
  active: boolean;
};

function buildNudges(inc: Incentives): Nudge[] {
  const nudges: Nudge[] = [];

  nudges.push({
    icon: '🎁',
    label: 'Lifestyle Spending Account',
    value: money(inc.lsaBalance),
    nudge:
      inc.lsaBalance > 0
        ? 'Unused balance. Often does not roll over — spend it on eligible wellness purchases before year end.'
        : 'No LSA balance available.',
    active: inc.lsaBalance > 0,
  });

  nudges.push({
    icon: '🏆',
    label: 'Wellness reward',
    value: money(inc.wellnessReward),
    nudge:
      inc.wellnessReward > 0
        ? 'Available for completing a health assessment or biometric screening. Free money for ~20 minutes.'
        : 'No wellness reward available.',
    active: inc.wellnessReward > 0,
  });

  nudges.push({
    icon: '💰',
    label: 'Employer HSA match',
    value: money(inc.hsaMatch),
    nudge:
      inc.hsaMatch > 0
        ? 'Match still on the table. Contribute enough to capture every matched dollar — it is an instant return.'
        : 'No HSA match on this plan.',
    active: inc.hsaMatch > 0,
  });

  nudges.push({
    icon: '🩺',
    label: 'Free preventive screenings',
    value: `${inc.freeScreenings.length} available`,
    nudge:
      inc.freeScreenings.length > 0
        ? `Covered at 100%: ${inc.freeScreenings.join(', ')}. Schedule what you're due for.`
        : 'No free screenings listed.',
    active: inc.freeScreenings.length > 0,
  });

  nudges.push({
    icon: '📱',
    label: 'Telehealth',
    value: inc.telehealth ? 'Included' : 'Not offered',
    nudge: inc.telehealth
      ? 'Often $0 or low-cost. Use it for quick visits instead of urgent care.'
      : 'Telehealth not part of this plan.',
    active: inc.telehealth,
  });

  return nudges;
}

export default function IncentivesCard({ incentives }: { incentives: Incentives }) {
  const nudges = buildNudges(incentives);
  const totalLeftOnTable =
    incentives.lsaBalance + incentives.wellnessReward + incentives.hsaMatch;

  return (
    <section className="card animate-fadeup">
      <div className="flex items-baseline justify-between gap-2">
        <span className="card-title">Benefits you're not using</span>
        {totalLeftOnTable > 0 && (
          <span className="pill bg-amber-100 text-amber-800">
            {money(totalLeftOnTable)} on the table
          </span>
        )}
      </div>

      <ul className="mt-4 space-y-2">
        {nudges.map((n) => (
          <li
            key={n.label}
            className={`flex items-start gap-3 rounded-xl p-3 ${
              n.active ? 'bg-brand-50 ring-1 ring-brand-100' : 'bg-slate-50 opacity-70'
            }`}
          >
            <span className="text-lg leading-none">{n.icon}</span>
            <div className="min-w-0 flex-1">
              <div className="flex items-baseline justify-between gap-2">
                <span className="font-medium text-ink-900">{n.label}</span>
                <span className="tnum text-sm font-semibold text-ink-700">
                  {n.value}
                </span>
              </div>
              <p className="mt-0.5 text-xs leading-snug text-ink-500">{n.nudge}</p>
            </div>
            {n.active && (
              <button className="btn-primary shrink-0 px-3 py-1.5 text-xs">
                Use it
              </button>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}

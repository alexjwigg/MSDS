# BenefitLens — Benefits & Rx demo

> **What this demo shows (investor context):** People routinely overpay for
> healthcare they've already bought. BenefitLens turns a person's plan into
> plain-language money decisions: it projects their annual cost across
> scenarios, tells them **per medication whether to bill insurance or pay cash
> with a coupon** (with a real dollar savings number), right-sizes their
> FSA/HSA/Dependent-Care elections, and surfaces employer perks they're leaving
> unused. The hero is the **Rx routing recommendation** — a large, animated net
> annual savings figure computed live from seeded plan data. There's also a
> simulated "upload your benefits" flow that abstracts a plan document into
> structured JSON and runs a needs/gaps analysis.

This is a **demo for investors only** — not production, no real PHI, no login.
It runs fully client-side on seeded data and loads instantly.

---

## Run it

```bash
npm install
npm run dev
```

Then open the printed URL (default http://localhost:5173).

### Build for static hosting (Netlify / Vercel)

```bash
npm run build      # outputs to dist/
npm run preview    # preview the production build locally
```

- **Netlify:** build command `npm run build`, publish directory `dist`.
- **Vercel:** framework preset "Vite"; build `npm run build`, output `dist`.

---

## The flow

1. **Landing** — "See what your benefits are really worth." Pick a preloaded
   persona _or_ upload a benefits document.
2. **Dashboard**
   - **Rx routing (HERO)** — per-med insured vs. cash+coupon cost, a
     recommendation, and a big animated net annual savings number.
   - **Scenario fan** — annual total cost (premium + out-of-pocket) across
     Healthy / Expected / Catastrophic. Personas with >1 plan get a compare toggle.
   - **FSA / HSA optimizer** — recommended Health FSA (use-it-or-lose-it),
     HSA contribution (with employer match), Dependent Care FSA, OTC reminder.
   - **Benefits you're not using** — LSA balance, wellness reward, HSA match,
     free screenings, telehealth, each with a "use it" nudge.
   - **Calibration** — correct one real number you actually paid and watch every
     projection re-render (the learning loop, made visible).
3. **Needs / Gaps panel** — from the upload: a collapsible viewer of the
   abstracted plan JSON plus flagged gaps with severity.

## Personas (seeded)

| Persona | Story | What it demonstrates |
| --- | --- | --- |
| **Jordan, 41 — on a GLP-1** | PPO, takes a GLP-1 + two maintenance meds | **Hero:** manufacturer savings card makes cash+coupon far cheaper than the insured copay → large savings |
| **Maya, 29 — healthy high-earner** | HDHP + HSA, low utilization | Won't touch the deductible → cash+coupon wins on routine meds; big HSA/LSA headroom |
| **The Garcias — family with chronic meds** | Two plan choices, high utilization, daycare | Reaches the OOP max → **bill everything through insurance**; plan-compare + Dependent Care FSA |

`PERSONA_REAL` in `src/data/personas.ts` is a clearly-marked stub for pasting a
real, de-identified benefit JSON; it appears in the chooser once filled in.

## How the numbers are computed (not hardcoded)

Everything renders from the seed data via `src/lib/`:

- **Cost engine** (`costEngine.ts`): runs annual allowed spend through
  `deductible → coinsurance → OOP max` to get member out-of-pocket. The scenario
  fan layers premium + OOP for Healthy/Expected/Catastrophic.
- **Rx routing** (`rxRouting.ts`): if projected spend **reaches the OOP max**,
  recommend insurance for everything (every dollar counts toward a max you'll hit
  anyway). Otherwise, per drug, pick the cheaper of insured copay vs. cash+coupon.
  Critically, **cash+coupon dollars do _not_ count toward the deductible/OOP
  max** — reflected in both the math and the explanations.
- **Accumulator caveat:** each plan carries
  `accumulatorStatus: 'counts' | 'doesNotCount' | 'unknown'`. When `unknown`,
  routing is labeled **"likely"** and the uncertainty is flagged in the gaps panel.
- **FSA/HSA optimizer** (`fsaOptimizer.ts`): Health FSA = predictable annual
  spend (insured copays + planned items); HSA fills the IRS headroom after the
  employer contribution; Dependent Care FSA is sized to dependent-care spend.

## Upload + JSON abstraction (two modes)

Controlled by the `VITE_LIVE_EXTRACT` env flag (see `.env.example`):

- **MOCK (default):** the file picker accepts a file but returns a pre-seeded
  abstracted JSON + gaps analysis instantly. Reliable for live demos — nothing
  leaves the browser.
- **LIVE:** set `VITE_LIVE_EXTRACT=true` and `VITE_ANTHROPIC_API_KEY=...` in a
  `.env.local`. The uploaded file's text is sent to the Anthropic API
  (`claude-sonnet-4-6`) with a strict JSON-schema extraction prompt; the response
  is parsed and rendered. **Any failure falls back to MOCK** so a demo never
  breaks. The key is read from `import.meta.env` and never hardcoded.

  > Note: LIVE mode calls the Anthropic API directly from the browser (for demo
  > convenience). For anything beyond a demo, proxy these calls through a backend
  > so the key isn't exposed.

## Tech & guardrails

- React + Vite + TypeScript + Tailwind, single page, charts via `recharts`.
- **State is in memory only** — no `localStorage` / `sessionStorage`, no PHI
  persistence.
- Persistent footer: _"Demo only. Informational — not medical, legal, or
  financial advice. Not affiliated with any insurer or pharmacy."_

## Project layout

```
src/
  types.ts                # domain model (Plan, Med, Incentives, Persona, …)
  data/
    personas.ts           # seeded personas + PERSONA_REAL stub
    mockExtract.ts        # pre-seeded document abstraction + gaps
  lib/
    costEngine.ts         # deductible → coinsurance → OOP math, scenarios
    rxRouting.ts          # the hero: per-med insurance vs. cash+coupon
    fsaOptimizer.ts       # FSA / HSA / DCFSA sizing
    liveExtract.ts        # MOCK/LIVE upload extraction (Anthropic API)
    constants.ts          # limits + money formatting
  components/             # Landing, Dashboard, and the cards
```

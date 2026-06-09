import type { ExtractedPlan, ExtractionResult } from '../types';
import { MOCK_RESULT, buildGaps } from '../data/mockExtract';

// ---------------------------------------------------------------------------
// Upload + JSON abstraction. Two modes, selected by the VITE_LIVE_EXTRACT flag.
//
//   MOCK (default): return a pre-seeded abstraction instantly. Reliable for
//                   live investor demos — no network, no API key.
//   LIVE:           send the uploaded file's text to the Anthropic API with a
//                   strict JSON-schema extraction prompt, parse, run gaps.
//                   Falls back to MOCK on any error.
// ---------------------------------------------------------------------------

export const LIVE_EXTRACT =
  String(import.meta.env.VITE_LIVE_EXTRACT).toLowerCase() === 'true';

const ANTHROPIC_API_KEY = import.meta.env.VITE_ANTHROPIC_API_KEY as
  | string
  | undefined;

const EXTRACTION_MODEL = 'claude-sonnet-4-6';

const SCHEMA_PROMPT = `You are a benefits-document extraction engine. Read the plan document text below and return ONLY a JSON object (no prose, no markdown fences) matching this TypeScript type exactly:

{
  "source": string,
  "planName": string,
  "fundingType": "selfFunded" | "fullyInsured" | string,
  "network": string,
  "deductible": { "individual": number, "family": number },
  "oopMax": { "individual": number, "family": number },
  "coinsurance": number,            // 0.2 means 20%
  "rxTiers": { "tier": number, "copay"?: number, "coinsurance"?: number }[],
  "hsaEligible": boolean,
  "employerHsaContribution": number,
  "accumulatorStatus": "counts" | "doesNotCount" | "unknown",
  "fsaOffered": boolean,
  "dependentCareFsaOffered": boolean,
  "notableBenefits": string[],      // e.g. telehealth, LSA, wellness reward, free screenings
  "confidence": number              // 0..1 your confidence in the extraction
}

Rules:
- If a value is not stated in the document, use a sensible default and set accumulatorStatus to "unknown" when the copay-accumulator policy is not described.
- Numbers must be plain numbers (no "$" or commas).
- Output JSON only.

DOCUMENT TEXT:
`;

async function readFileAsText(file: File): Promise<string> {
  // For the demo we read the raw text. Real PDFs would need extraction; if the
  // text is unreadable we still send what we have and rely on the fallback.
  try {
    return await file.text();
  } catch {
    return '';
  }
}

function safeParseExtracted(raw: string): ExtractedPlan {
  // Strip any accidental markdown fences, then grab the first {...} block.
  const cleaned = raw.replace(/```json/gi, '').replace(/```/g, '').trim();
  const start = cleaned.indexOf('{');
  const end = cleaned.lastIndexOf('}');
  const json = start >= 0 && end >= 0 ? cleaned.slice(start, end + 1) : cleaned;
  return JSON.parse(json) as ExtractedPlan;
}

async function liveExtract(file: File): Promise<ExtractionResult> {
  if (!ANTHROPIC_API_KEY) {
    throw new Error('VITE_ANTHROPIC_API_KEY is not set.');
  }
  const text = await readFileAsText(file);
  const truncated = text.slice(0, 60_000); // keep the request bounded

  const res = await fetch('https://api.anthropic.com/v1/messages', {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      'x-api-key': ANTHROPIC_API_KEY,
      'anthropic-version': '2023-06-01',
      // Required for browser-originated calls.
      'anthropic-dangerous-direct-browser-access': 'true',
    },
    body: JSON.stringify({
      model: EXTRACTION_MODEL,
      max_tokens: 1500,
      messages: [{ role: 'user', content: SCHEMA_PROMPT + truncated }],
    }),
  });

  if (!res.ok) {
    throw new Error(`Anthropic API error ${res.status}`);
  }

  const data = await res.json();
  const textBlock: string =
    data?.content?.find((b: { type: string }) => b.type === 'text')?.text ?? '';
  const extracted = safeParseExtracted(textBlock);

  return {
    mode: 'LIVE',
    extracted,
    gaps: buildGaps(extracted),
  };
}

/**
 * Extract structured benefits JSON from an uploaded file.
 * Always resolves: LIVE failures fall back to the seeded MOCK result so a demo
 * never breaks in front of an audience.
 */
export async function extractBenefits(file: File | null): Promise<ExtractionResult> {
  if (LIVE_EXTRACT && file) {
    try {
      return await liveExtract(file);
    } catch (err) {
      // Graceful fallback — surface nothing scary to the audience.
      console.warn('Live extraction failed, falling back to MOCK:', err);
      return MOCK_RESULT;
    }
  }
  // MOCK mode: simulate a brief "analyzing…" beat for realism, then return.
  await new Promise((r) => setTimeout(r, 650));
  return MOCK_RESULT;
}

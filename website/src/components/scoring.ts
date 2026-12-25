// The heuristic head's arithmetic, from src/Hyperplane/Heads/{HeadBundle,CosineAbstention}.gs.
// tests/scoring.test.ts pins it to answers from the .NET engine.
const TEMPERATURE = 0.06702037537345655;
const NONE_LOGIT = 0.0754033085746606;
const CHOICE_TEMPERATURE = 1.048267123796744;

const norm = (v: number[]) => Math.hypot(...v);
const dot = (a: number[], b: number[]) => a.reduce((sum, x, i) => sum + x * b[i], 0);

export function softmax(logits: number[], temperature = 1): number[] {
  const top = Math.max(...logits);
  const weights = logits.map((x) => Math.exp((x - top) / temperature));
  const total = weights.reduce((a, b) => a + b, 0);
  return weights.map((w) => w / total);
}

export type Choice = {probabilities: number[]; none: number; confidence: number; answer: number | null};

/** `answer` is an option index, or null when `none` wins or confidence is below the threshold. */
export function decide(state: number[], options: number[][], threshold: number): Choice {
  const center = state.map((_, i) => options.reduce((sum, o) => sum + o[i], 0) / options.length);
  const centered = options.map((o) => o.map((x, i) => x - center[i]));
  const logits = centered.map((o) => dot(state, o) / (norm(state) * norm(o)) / TEMPERATURE);
  const all = softmax([...logits, NONE_LOGIT / TEMPERATURE], CHOICE_TEMPERATURE);
  const probabilities = all.slice(0, -1);
  const none = all[all.length - 1];
  const confidence = Math.max(...all);
  const best = probabilities.indexOf(Math.max(...probabilities));
  return {probabilities, none, confidence, answer: none >= confidence || confidence < threshold ? null : best};
}

/** Cider's Choice confidence: the top probability rescaled so an even split is 0. */
export function choiceConfidence(probabilities: number[]): number {
  const n = probabilities.length;
  return Math.min(1, Math.max(0, (n * Math.max(...probabilities) - 1) / (n - 1)));
}

export const percent = (x: number) => `${(100 * x).toFixed(1)}%`;

// Schema-10 output decoder: per-head logits -> 40-field command (or {"reject": true}).
// Port of `decode` in experiment_v10_1_bert_mini/train_v10.py: argmax per scalar head (labels are JSON strings in
// spec.scalar_vocab), intent "REJECT" -> {"reject": true}, multi-label heads by sigmoid >= 0.5, constraints map to
// {name: "HIGH"}, then the deterministic normalise rules.

import { DEFAULTS, clone, normaliseCommand, type V10Command, type V10Output, type V10Value } from "./schema";

export interface V10Spec {
  scalar_vocab: Record<string, string[]>;
  multilabel_vocab: Record<string, string[]>;
  max_len?: number;
}

export type HeadLogits = Record<string, ArrayLike<number>>;

export interface V10Decoded {
  command: V10Output;
  /** command before normalise (null for REJECT) */
  rawCommand: V10Command | null;
  /** softmax probability of the chosen label for each scalar head */
  headConfidence: Record<string, number>;
  /** softmax distribution of the intent head, highest first */
  intentTop: { label: string; p: number }[];
  pIntent: number;
  pReject: number;
  /** sigmoid probabilities of the multi-label heads */
  multilabelProbs: Record<string, Record<string, number>>;
}

function argmax(a: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i]! > a[best]!) best = i; // first max wins (torch.argmax)
  return best;
}

function softmax(a: ArrayLike<number>): number[] {
  let m = -Infinity;
  for (let i = 0; i < a.length; i++) m = Math.max(m, a[i]!);
  const e = Array.from(a, (x) => Math.exp(x - m));
  const s = e.reduce((x, y) => x + y, 0);
  return e.map((x) => x / s);
}

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

export function decodeV10(spec: V10Spec, logits: HeadLogits, thr = 0.5): V10Decoded {
  const sv = spec.scalar_vocab, mv = spec.multilabel_vocab;
  for (const k of [...Object.keys(sv), ...Object.keys(mv)]) {
    const n = (sv[k] ?? mv[k])!.length;
    if (!logits[k] || logits[k]!.length !== n) throw new Error(`v10 head ${k}: expected ${n} logits, got ${logits[k]?.length ?? "none"}`);
  }
  const headConfidence: Record<string, number> = {};
  const chosen: Record<string, V10Value> = {};
  for (const [k, labels] of Object.entries(sv)) {
    const i = argmax(logits[k]!);
    headConfidence[k] = softmax(logits[k]!)[i]!;
    chosen[k] = JSON.parse(labels[i]!) as V10Value;
  }
  const intentProbs = softmax(logits["intent"]!);
  const intentLabels = sv["intent"]!.map((l) => JSON.parse(l) as string);
  const intentTop = intentLabels.map((label, i) => ({ label, p: intentProbs[i]! })).sort((a, b) => b.p - a.p);
  const rejIdx = intentLabels.indexOf("REJECT");
  const pReject = rejIdx >= 0 ? intentProbs[rejIdx]! : 0;
  const pIntent = headConfidence["intent"]!;
  const multilabelProbs: Record<string, Record<string, number>> = {};
  for (const [k, labels] of Object.entries(mv)) {
    multilabelProbs[k] = Object.fromEntries(labels.map((l, i) => [l, sigmoid(logits[k]![i]!)]));
  }
  const base = { headConfidence, intentTop, pIntent, pReject, multilabelProbs };
  if (chosen["intent"] === "REJECT") return { ...base, command: { reject: true }, rawCommand: null };

  const cmd: V10Command = clone(DEFAULTS);
  for (const k of Object.keys(sv)) cmd[k] = chosen[k]!;
  const on = (k: string) => (mv[k] ?? []).filter((l) => multilabelProbs[k]![l]! >= thr);
  cmd.options = on("options");
  cmd.disabled_options = on("disabled_options");
  cmd.constraints = Object.fromEntries(on("constraints").map((l) => [l, "HIGH"]));
  return { ...base, rawCommand: clone(cmd), command: normaliseCommand(cmd) };
}

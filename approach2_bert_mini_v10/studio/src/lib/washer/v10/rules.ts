// Deterministic text rules for schema-10 commands (port of experiment_v10_1_bert_mini/v10_rules.py).
// OFF by default in the pipeline (the reference evaluation keeps them off); provided for parity and experiments.
//
//   R1 number binding   a number explicitly attached to a stage ("soak for 10 minutes", "40 degrees", "800 rpm",
//                       "start in 2 hours") overrides the model's value when exactly one such value is stated.
//   R2 named programme  exactly one catalogue programme named with programme wording overrides the model's programme.

import { clone, isPlainObject, type V10Command, type V10Output, type V10Value } from "./schema";
import type { V10SafetyGate } from "./gate";

const NUM_WORDS: [string, number][] = [["one", 1], ["two", 2], ["three", 3], ["five", 5], ["ten", 10], ["fifteen", 15],
  ["twenty", 20], ["twenty five", 25], ["thirty", 30], ["forty", 40], ["forty five", 45], ["sixty", 60], ["ninety", 90],
  ["four hundred", 400], ["six hundred", 600], ["eight hundred", 800], ["one thousand", 1000], ["a thousand", 1000],
  ["twelve hundred", 1200], ["fourteen hundred", 1400], ["fifteen hundred", 1500]];
const NUM_MAP = new Map(NUM_WORDS);
const NUM = "(\\d+|" + NUM_WORDS.map(([w]) => w).sort((a, b) => b.length - a.length).join("|") + ")";
const MIN = String.raw`[\s-]*(?:min(?:ute)?s?)\b`;
const HOURS = String.raw`[\s-]*(?:hours?|hrs?)\b`;

const STAGE_PATTERNS: [string, string[]][] = [
  ["soak_duration", [String.raw`\bsoak(?:ing|ed)?\b[^.;,]{0,20}?\b(?:for\s+)?` + NUM + MIN, String.raw`\b` + NUM + MIN + String.raw`[\s-]+soak`]],
  ["dry_duration", [String.raw`\bdry(?:ing)?\b[^.;,]{0,20}?\b(?:for\s+)?` + NUM + MIN, String.raw`\b` + NUM + MIN + String.raw`[\s-]+dry`]],
  ["wash_duration", [String.raw`\bwash(?:ing)?\s+(?:for|duration\s+(?:of|to|at)?)\s+` + NUM + MIN, String.raw`\b` + NUM + MIN + String.raw`[\s-]+wash`]],
  ["temperature", [String.raw`\b` + NUM + String.raw`\s*(?:°\s*c|°|degrees?(?:\s*celsius)?)\b`]],
  ["spin_speed", [String.raw`\b` + NUM + String.raw`\s*rpm\b`]],
];
const DELAY_PATTERNS: [string, number][] = [
  [String.raw`\b(?:delay(?:ed)?|start|begin|run)\b[^.;]{0,25}?\b(?:in|after|by)\s+` + NUM + MIN, 1],
  [String.raw`\b(?:delay(?:ed)?|start|begin|run)\b[^.;]{0,25}?\b(?:in|after|by)\s+` + NUM + HOURS, 60],
];
const SELF_CORRECTION = new RegExp(String.raw`\b(?:withdraw|revise|replac|instead|rather|actually|second\s+thought|` +
  String.raw`from\s+[\w\s]{1,30}?\s+to\b|change\s+(?:it|that)\s+to)`, "i");
const STAGE_OF: Record<string, string> = { soak_duration: "soak", dry_duration: "dry" };
const SOURCE_OF: Record<string, string> = { wash_duration: "wash_duration_source", temperature: "temperature_source",
  spin_speed: "spin_speed_source", delay_duration: "delay_duration_source" };
const RELEVANT_INTENT: Record<string, string> = { soak_duration: "SET_SOAK", dry_duration: "SET_DRY",
  wash_duration: "SET_WASH_DURATION", temperature: "SET_TEMPERATURE", spin_speed: "SET_SPIN_SPEED", delay_duration: "SET_DELAY" };

function val(tok: string): number | undefined {
  const t = tok.toLowerCase().replace(/-/g, " ");
  return /^\d+$/.test(t) ? parseInt(t, 10) : NUM_MAP.get(t);
}

function found(patterns: string[], text: string, scale = 1): Set<number> {
  const vals = new Set<number>();
  for (const p of patterns) {
    for (const m of text.matchAll(new RegExp(p, "gi"))) {
      const v = val(m[1]!);
      if (v !== undefined) vals.add(v * scale);
    }
  }
  return vals;
}

export type V10RuleTrace = [string, string, V10Value | undefined, V10Value][];

export class V10Rules {
  private enable: Set<string>;
  constructor(private allowed: Record<string, Set<V10Value>>, enable: string[] = ["R1", "R2"], private gate: V10SafetyGate | null = null) {
    this.enable = new Set(enable);
  }

  apply(text: string, cmd: V10Output): [V10Output, V10RuleTrace] {
    const c = cmd as V10Command;
    if (!isPlainObject(cmd) || (cmd as Record<string, unknown>)["reject"] || ["STOP", "CANCEL", "RESUME"].includes(c.intent as string)) return [cmd, []];
    if (SELF_CORRECTION.test(text)) return [cmd, []];
    const out = clone(c);
    const trace: V10RuleTrace = [];
    if (this.enable.has("R1")) {
      const cands: [string, Set<number>][] = STAGE_PATTERNS.map(([f, p]) => [f, found(p, text)]);
      const delay = new Set<number>();
      for (const [p, scale] of DELAY_PATTERNS) for (const v of found([p], text, scale)) delay.add(v);
      cands.push(["delay_duration", delay]);
      for (const [f, vals] of cands) {
        if (vals.size !== 1) continue;
        const v = vals.values().next().value!;
        if (!(this.allowed[f]?.has(v) ?? false) || out[f] === v) continue;
        const stage = STAGE_OF[f];
        const relevant = (out[f] !== null && out[f] !== undefined) || (stage && out[stage] === true) || out.intent === RELEVANT_INTENT[f];
        if (!relevant) continue;
        trace.push(["R1", f, out[f] ?? null, v]);
        out[f] = v;
        if (SOURCE_OF[f]) out[SOURCE_OF[f]!] = "USER";
        if (f === "temperature" || f === "spin_speed") out[f + "_constraint"] = null;
        if (stage) {
          out[stage] = true;
          out[stage + "_source"] = "USER";
        }
      }
    }
    if (this.enable.has("R2") && this.gate && ["START_CYCLE", "START_NEW_CYCLE", "SELECT_PROGRAM"].includes(out.intent as string)) {
      const named = this.gate.namedProgrammes(text);
      if (named.size === 1) {
        const p = named.values().next().value!;
        if (out.program_concept !== p && (this.allowed["program_concept"]?.has(p) ?? false)) {
          trace.push(["R2", "program_concept", out.program_concept ?? null, p]);
          out.program_concept = p;
          out.program_source = "USER";
        }
      }
    }
    return [out, trace];
  }
}

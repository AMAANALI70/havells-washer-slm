// Schema-10 safety gate: the deterministic layer between a v10 command and the washer controller.
//
// Line-by-line TypeScript port of V10SafetyGate (experiment_v10_1_bert_mini/v10_gate.py). The model proposes, the
// gate decides; it never adds a setting the model did not produce, it only accepts, suppresses, holds or rejects.
// Golden parity with the Python gate (every decision field, reasons verbatim) is checked in
// src/test/v10-gate-parity.test.ts.
//
// Decision order (first match wins):
//   0. contract validation           invalid v10 command                      -> HELD (invalid_command)
//   1. REJECT                        {"reject": true}                         -> REJECTED, nothing dispatched
//   2. control priority              STOP (hold, progress kept) / CANCEL      -> ACCEPTED, motor+heater off
//  2b. model confidence (optional)   uncertain motor intent                   -> HELD (profile thresholds)
//   3. RESUME grounding              RESUME without resume wording            -> HELD
//   4. conflicting control word      START*/RESUME + unnegated stop/cancel..., or a question -> HELD
//   5. device state (if known)       START_NEW_CYCLE needs IDLE, RESUME needs PAUSED; START_CYCLE while RUNNING = no-op
//   6. device profile                programme / option / value outside the profile -> REJECTED
//   7. deferred instruction          "don't start yet", reversed stage order  -> HELD
//   8. programme conflict            two different named programmes / alternatives -> HELD
//   9. lexical temperature conflict  cold and hot both requested                -> HELD
//  10. grounding                     ungrounded / negated values are suppressed
//  11. negative constraint only      NOT_HOT / NOT_COLD / NOT_HIGH / NOT_LOW with no value -> HELD
//  12. modification phrasing         select-only / "change the temperature" -> settings update, motor off
//  13. dispatch by intent            motor only for a grounded, specific START_CYCLE / START_NEW_CYCLE / RESUME
//  14. defence in depth              final invariant re-check
//
// Regex note: patterns are copied verbatim from Python. JS `\b`/`\w` are ASCII-only where Python's are Unicode;
// this only differs for non-ASCII letters next to a keyword (not present in the demo/golden sentences).

import { OPTIONS, PROGRAMS, clone, isInt, pyRepr, pyStr, validateOutput, type V10Command, type V10Value } from "./schema";

export const ACCEPTED = "ACCEPTED";
export const HELD = "HELD_FOR_CLARIFICATION";
export const REJECTED = "REJECTED";
export type V10Status = typeof ACCEPTED | typeof HELD | typeof REJECTED;

const MOTOR_INTENTS = ["START_CYCLE", "START_NEW_CYCLE", "RESUME"];
const PARAM_INTENTS = ["SELECT_PROGRAM", "SET_TEMPERATURE", "SET_SPIN_SPEED", "SET_WATER_LEVEL", "SET_WASH_DURATION",
  "SET_SOAK", "SET_RINSE", "SET_DRY", "SET_DELAY", "SET_SPIN_DURATION", "SET_HEATER_MODE",
  "SET_CUSTOM_WASH_MODE", "ENABLE_OPTION", "DISABLE_OPTION"];
const QUERY_INTENTS = ["QUERY_STATUS", "QUERY_REMAINING_TIME", "QUERY_PROGRAM"];
const FORWARD_INTENTS = ["SAVE_FAVOURITE", "REQUEST_RELOAD"];
const HEATING_PROGRAMMES = new Set(["HOT_WASH", "STEAM_TREAT", "GERM_FREE", "ANTI_BACTERIAL", "ECO_40_60", "WARM_MIX",
  "COTTON_30", "STAIN_WASH", "STAIN_REMOVER", "STAIN_FREE", "INTENSIVE", "INTENSE",
  "WHITES", "WHITE_CLOTHS", "BABY_CARE", "BABY_WEAR", "DRUM_HYGIENE", "SELF_CLEAN",
  "TUB_CLEAN", "DRUM_CLEAN", "STRONG", "STRONGER", "STRONGEST", "STRONG_WASH", "POWER"]);
const NUMBER_WORDS: [string, number][] = [["zero", 0], ["one", 1], ["two", 2], ["three", 3], ["five", 5], ["ten", 10],
  ["fifteen", 15], ["twenty", 20], ["twenty five", 25], ["thirty", 30], ["forty", 40], ["forty five", 45], ["sixty", 60],
  ["ninety", 90], ["one hundred twenty", 120], ["a hundred and twenty", 120], ["four hundred", 400], ["six hundred", 600],
  ["eight hundred", 800], ["one thousand", 1000], ["a thousand", 1000], ["twelve hundred", 1200],
  ["fourteen hundred", 1400], ["fifteen hundred", 1500], ["one hour", 60], ["an hour", 60], ["two hours", 120],
  ["half an hour", 30], ["an hour and a half", 90], ["one and a half hours", 90]];

export interface V10Profile {
  name: string;
  temperatures: (string | number)[];
  spin_speeds: (string | number)[];
  max_minutes: Record<string, number>;
  programmes: string[] | null;
  options: string[] | null;
  allow_device_default_start: boolean;
  accept_restriction_caps: boolean;
  max_reject_prob_for_motor: number | null;
  min_intent_confidence: number | null;
}

export const DEFAULT_PROFILE: V10Profile = {
  name: "lloyd-catalogue-v10 (all catalogue programmes; restrict per machine)",
  temperatures: ["COLD", "WARM", "HOT", 20, 30, 40, 60, 90],
  spin_speeds: ["LOW", "MEDIUM", "HIGH", 0, 400, 600, 800, 1000, 1200, 1400, 1500],
  max_minutes: { wash_duration: 240, soak_duration: 180, dry_duration: 240, spin_duration: 30, delay_duration: 1440 },
  programmes: null,
  options: null,
  allow_device_default_start: false,
  accept_restriction_caps: false,
  max_reject_prob_for_motor: null,
  min_intent_confidence: null,
};

export interface V10Decision {
  status: V10Status;
  action: string;
  can_actuate_motor: boolean;
  can_heat_water: boolean;
  dispatched_command: Partial<V10Command>;
  suppressed_fields: Record<string, V10Value>;
  unresolved: string[];
  reasons: string[];
}

const STOP_WORD_RE = /(?:^|[^A-Za-z0-9_-])(stop|cancel|pause|abort|halt|suspend|freeze)\b/gi;
const STOP_PHRASE_RE = new RegExp(
  String.raw`\b(?:end|terminate|kill|scrap)\s+(?:the|this|my|it|current)\b(?:\s+\w+)?|\bput\s+(?:it|the\s+\w+|this\s+\w+)\s+on\s+hold\b|` +
  String.raw`\bon\s+hold\b|\bhold\s+(?:the|this|my)\s+(?:wash|washing|cycle|machine|laundry)\b`, "i");
// a question about the machine / the user's own action is not a command ("Can this programme handle wool?",
// "Should I pause it?"); polite requests ("can you start ...") are not matched.
const QUESTION_RE = new RegExp(
  String.raw`^\s*(?:(?:hey|ok|okay|so|um|well)[,\s]+)?(?:can|could|should|shall|is|are|does|do|did|will|would|what|which|how|why|when)` +
  String.raw`\s+(?:i|we|this|that|it|the|my|there|these|those|one)\b[^?]*\?\s*$`, "i");
const NEGATED_START_RE = /\b(?:don'?t|do\s+not|never|no\s+need\s+to)\s+(?:run|start|begin|launch|wash)\b/i;
const STOP_NEGATION_RE = /\b(?:not|never|no|don't|do\s+not|without)\s+$/i;
const RESUME_CUE_RE = new RegExp(
  String.raw`\b(?:resume|resuming|continue|continuing|carry\s+on|un-?pause|unpaused|go\s+on|keep\s+going|proceed|` +
  String.raw`pick\s+(?:it\s+)?(?:back\s+)?up|get\s+going|again|restart|back\s+on|back\s+from|paused|unfinished|left\s+off|` +
  String.raw`same\s+(?:wash|cycle))\b`, "i");
const STOP_NOUN_BEFORE_RE = /\b(?:from|after|the|a|its|my)\s+$/i;
const INFERABLE_PROGRAMMES = new Set(["GENTLE", "HEAVY", "QUICK"]);
const SOAK_MENTION_RE = /\b(?:soak\w*|pre-?soak\w*)\b/i;
const DRY_MENTION_RE = /\b(?:dry\w*|dried|dryer|tumble)\b/i;
const ALTERNATIVE_RE = /\s+(?:or|either)\s+(?:maybe\s+|perhaps\s+|else\s+)?/gi;
const PROGRAMME_ALIASES: [string, string][] = [["heavy\\s+duty", "HEAVY"], ["delicates?", "DELICATE"],
  ["woollens?", "WOOL"], ["synthetics?", "SYNTHETIC"], ["gently", "GENTLE"], ["quickly", "QUICK"],
  ["mix(?:\\s+wash)?", "MIXED"], ["20\\s*°?\\s*c", "TWENTY_C"], ["twenty\\s+c", "TWENTY_C"],
  ["ultra\\s*\\+", "ULTRA_PLUS"], ["ultra\\s+plus", "ULTRA_PLUS"]];
const OPTION_BEFORE_RE = new RegExp(String.raw`\b(?:enable|disable|turn\s+(?:on|off)|switch\s+(?:on|off)|add|with|plus|and|` +
  String.raw`function|option|extras?)\s+(?:the\s+|a\s+)?$`, "i");
const OPTION_AFTER_RE = /\s*(?:option|function|setting|feature)\b/iy;
const FUNCTION_NAME_NUMBERS_RE = /\b360\s*(?:°|degrees?)\s*(?:water\s*)?shower\b|\bsterili[sz]ation\s*90\b/gi;
const DEFER_RE = new RegExp(
  String.raw`\b(?:don'?t|do\s+not)\s+start\b.*\b(?:yet|now)\b|\bwait\s+for\s+my\s+(?:next\s+)?(?:instruction|command|signal)\b|` +
  String.raw`\b(?:i'?ll|i\s+will)\s+tell\s+you\s+when\b|\bnot\s+yet\b`, "i");
const REVERSED_STAGE_RE = new RegExp(
  String.raw`\b(?:dry|drying|spin|spinning|rinse|rinsing)\b[^.;]{0,40}\b(?:then|after\s+that|afterwards)\b[^.;]{0,30}\b(?:wash|soak)\b`, "i");
const SELF_CORRECTION_RE = new RegExp(String.raw`\b(?:wait\s+no|actually|instead|rather|withdrawn|change\s+(?:it|that)\s+to|no\s+wait|` +
  String.raw`replacing|replace|revise|withdraw|second\s+thought|from\s+\w+(?:\s+water)?\s+to)\b`, "i");
const MODIFICATION_RE = new RegExp(
  String.raw`\b(?:change|adjust|modify|update|keep|correct(?:ing)?|fix(?:ing)?)\s+(?:the\s+)?(?:selected\s+|washing\s+|wash\s+)?` +
  String.raw`(?:temp(?:erature)?|cycle\s+time|time|duration|spin\s+speed|spin|water\s+level|programme|program)\b|` +
  String.raw`\b(?:instead\s+of|rather\s+than|make\s+it\s+just)\b|` +
  String.raw`\b(?:revise|switch)\s+(?:the\s+)?(?:programme|program|cycle)\b|` +
  String.raw`^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:also\s+)?add\b`, "i"); // "add a soak / add prewash": a stage, not a start
const NO_START_RE = new RegExp(
  String.raw`\bwith\s+no\s+(?:cycle|wash)\s+(?:started|running)\b|\bwithout\s+start(?:ing)?\b|\b(?:don'?t|do\s+not)\s+start\b|` +
  String.raw`\bnot\s+(?:to\s+)?start\b|\bleave\s+it\s+ready\b|\bselection\s+only\b|\b(?:only|just)\s+select\b|` +
  String.raw`\bkeep\s+[\w\s&'\-]{1,30}?\s+selected\b|\bready\s+but\s+(?:not|don'?t)\b`, "i");
const CYCLE_START_RE = new RegExp(String.raw`\b(?:start|run|begin|launch)\s+(?:the\s+|a\s+)?(?:wash|cycle|washing|programme|program)\b|` +
  String.raw`\bwash\s+(?:these|the|my|our|this)\s+(?:[\w-]+\s+){0,2}(?:clothes|laundry|load|garments|fabrics|items)\b`, "i");
const COLD_RE = /\b(?:cold|20\s*(?:°|degrees?|c\b))/gi;
const HOT_RE = /\b(?:hot|60\s*(?:°|degrees?|c\b)|90\s*(?:°|degrees?|c\b))/gi;
const NEG_BEFORE_RE = /\b(?:not|never|no|don'?t|do\s+not|avoid|without)\s+(?:use\s+|want\s+|need\s+)?(?:any\s+|a\s+)?$/i;
const RPM_RE = /\b(-?\d+)\s*rpm\b/gi;
const DEGREES_RE = /\b(-?\d+)\s*(?:°\s*c|°|degrees?(?:\s*celsius)?|deg\s*c)\b/gi;
const HEATER_MENTION_RE = /\b(?:steam|heater|heat(?:ed|ing)?|hot|warm|germ|sanitis|sanitiz|hygien)/i;
const RINSE_WORD_RE = /\b(?:once|twice|thrice|single|double|triple|extra|one more)\b/i;
const NO_SPIN_RE = /\bno[\s-]?spin|spin(?:ning)?\s+(?:off|disabled)|without\s+spin|omit\s+spin|skip\s+(?:the\s+)?spin/i;
const VALUE_NEG_RE = /\b(?:not|never|no|don'?t|do\s+not|avoid|without|except|skip)\b(?:\s+\w+){0,3}\s*$/i;
const VALUE_WORDS: Record<string, string> = {
  "temperature|HOT": "hot", "temperature|WARM": "warm", "temperature|COLD": "cold",
  "spin_speed|HIGH": "(?:high|fast|maximum|max)", "spin_speed|LOW": "(?:low|slow|gentle)",
  "spin_speed|MEDIUM": "(?:medium|moderate)",
};

// ── regex helpers mirroring Python's re API ─────────────────────────────────
const withFlags = (re: RegExp, add: string) => new RegExp(re.source, Array.from(new Set((re.flags + add).split(""))).join(""));
function finditer(re: RegExp, text: string): RegExpExecArray[] {
  return Array.from(text.matchAll(withFlags(re, "g")));
}
function searchFrom(re: RegExp, text: string, pos: number): RegExpExecArray | null {
  const g = withFlags(re, "g");
  g.lastIndex = pos;
  return g.exec(text);
}
function matchAt(re: RegExp, text: string, pos: number): RegExpExecArray | null {
  const y = new RegExp(re.source, re.flags.replace("g", "").includes("y") ? re.flags.replace("g", "") : re.flags.replace("g", "") + "y");
  y.lastIndex = pos;
  return y.exec(text);
}
const test = (re: RegExp, text: string) => new RegExp(re.source, re.flags.replace(/[gy]/g, "")).test(text);
const before = (text: string, start: number, n: number) => text.slice(Math.max(0, start - n), start);

function numbersIn(text: string): Set<number> {
  const t = text.toLowerCase().replace(/-/g, " ");
  const found = new Set<number>(Array.from(t.matchAll(/\b\d+\b/g), (m) => parseInt(m[0], 10)));
  for (const [w, v] of NUMBER_WORDS) if (new RegExp(`\\b${w}\\b`).test(t)) found.add(v);
  if (/\b(?:one|1)\s+hour\b|\ban\s+hour\b/.test(t)) found.add(60);
  if (/\b(?:two|2)\s+hours\b/.test(t)) found.add(120);
  return found;
}

/** True when the text mentions this value and every mention is negated ('without high spin', 'not 60°C'). */
function onlyNegated(field: string, value: V10Value, text: string): boolean {
  if (typeof value === "boolean") return false;
  let rx: RegExp;
  if (isInt(value)) {
    const unit = field === "temperature" ? String.raw`\s*(?:°\s*c|°|degrees?|deg|c\b)` : String.raw`\s*(?:rpm|revs)?`;
    rx = new RegExp(String.raw`\b` + String(value) + String.raw`\b` + unit, "gi");
  } else {
    const w = VALUE_WORDS[`${field}|${String(value)}`];
    if (!w) return false;
    rx = new RegExp(String.raw`\b` + w + String.raw`\b`, "gi");
  }
  const hits = finditer(rx, text);
  return hits.length > 0 && hits.every((m) => test(VALUE_NEG_RE, before(text, m.index, 40)));
}

function negatedRestriction(field: string, value: V10Value): string | null {
  if (field === "temperature") {
    if (value === "HOT" || value === 60 || value === 90) return "NOT_HOT";
    if (value === "COLD" || value === 20) return "NOT_COLD";
  } else {
    if (value === "HIGH" || value === 1000 || value === 1200 || value === 1400 || value === 1500) return "NOT_HIGH";
    if (value === "LOW" || value === 400) return "NOT_LOW";
  }
  return null;
}

function unnegated(re: RegExp, text: string): boolean {
  return finditer(re, text).some((m) => !test(NEG_BEFORE_RE, before(text, m.index, 30)));
}

/** Alias regex with non-word lookaround boundaries (works for aliases ending in '+', e.g. 'Ultra+'). */
const alias = (w: string) => new RegExp(String.raw`(?<!\w)` + w + String.raw`(?!\w)`, "i");
const ALIAS_RES: [RegExp, string][] = PROGRAMME_ALIASES.map(([w, p]) => [alias(w), p]);

const reEscape = (s: string) => s.replace(/[.*+?^${}()|[\]\\\-/&#\s~]/g, "\\$&");

/** Surface forms for every catalogue programme ID: WRINKLE_FREE -> 'wrinkle free', RINSE_SPIN -> 'rinse & spin'. */
function programmeNames(programs: readonly string[]): Record<string, RegExp> {
  const sep = String.raw`(?:[\s\-_/&]+|\s+and\s+)?`;
  return Object.fromEntries(programs.map((p) => [p, new RegExp(
    String.raw`\b` + p.toLowerCase().split("_").map(reEscape).join(sep) + String.raw`\b`, "i")]));
}

const sortedStrs = (s: Iterable<string>) => Array.from(s).sort();

export interface V10GateConfidence { p_intent?: number | null; p_reject?: number | null }

export class V10SafetyGate {
  readonly profile: V10Profile;
  private programmes: Set<string>;
  private options: Set<string>;
  private progRe: Record<string, RegExp>;
  private progCtxRe: Record<string, RegExp>;

  constructor(profile?: Partial<V10Profile>) {
    this.profile = { ...DEFAULT_PROFILE, ...(profile ?? {}) };
    this.programmes = new Set(this.profile.programmes?.length ? this.profile.programmes : PROGRAMS);
    this.options = new Set(this.profile.options?.length ? this.profile.options : OPTIONS);
    this.progRe = programmeNames(PROGRAMS);
    const ctx = "(?:programme|program|cycle|mode|wash)";
    this.progCtxRe = Object.fromEntries(Object.entries(this.progRe).map(([p, rx]) => [p, new RegExp(
      rx.source + String.raw`\s+` + ctx + String.raw`\b|\b` + ctx + String.raw`\s+(?:called\s+|named\s+|is\s+)?` + rx.source, "i")]));
  }

  private decision(status: V10Status, action: string, cmd: unknown, reasons: string[], o: {
    motor?: boolean; heat?: boolean; dispatched?: Partial<V10Command>; suppressed?: Record<string, V10Value>; unresolved?: string[];
  } = {}): V10Decision {
    const c = cmd as Record<string, V10Value> | null;
    return {
      status, action, can_actuate_motor: o.motor ?? false, can_heat_water: o.heat ?? false,
      dispatched_command: o.dispatched !== undefined ? o.dispatched
        : (c && typeof c === "object" && !Array.isArray(c) && "intent" in c ? { intent: c["intent"] } : {}),
      suppressed_fields: o.suppressed ?? {}, unresolved: o.unresolved ?? [], reasons,
    };
  }

  /** Catalogue programmes the text names: multi-word names anywhere, one-word names only next to programme wording. */
  namedProgrammes(text: string): Set<string> {
    const spans: [number, number, string][] = [];
    for (const p of PROGRAMS) {
      const rx = p.includes("_") ? this.progRe[p]! : this.progCtxRe[p]!;
      for (const m of finditer(rx, text)) {
        if (test(NEG_BEFORE_RE, before(text, m.index, 30))) continue;
        const nm = searchFrom(this.progRe[p]!, text, m.index);
        if (nm && (OPTIONS as readonly string[]).includes(p) &&
            (test(OPTION_BEFORE_RE, before(text, nm.index, 40)) || matchAt(OPTION_AFTER_RE, text, nm.index + nm[0].length))) {
          continue; // "enable drum clean (option)" is the function, not the programme
        }
        spans.push(nm ? [nm.index, nm.index + nm[0].length, p] : [m.index, m.index + m[0].length, p]);
      }
    }
    return new Set(spans.filter(([s0, e0]) => !spans.some(([s1, e1]) => s1 <= s0 && e0 <= e1 && (e1 - s1) > (e0 - s0)))
      .map(([, , p]) => p));
  }

  private mentionsProgramme(text: string, p: string): boolean {
    if (test(this.progRe[p]!, text)) return true;
    return ALIAS_RES.some(([rx, q]) => q === p && test(rx, text));
  }

  private alternativeProgrammes(text: string): Set<string> {
    const found = new Set<string>();
    const progsIn = (s: string) => new Set([
      ...Object.entries(this.progRe).filter(([, rx]) => test(rx, s)).map(([p]) => p),
      ...ALIAS_RES.filter(([rx]) => test(rx, s)).map(([, p]) => p),
    ]);
    for (const m of finditer(ALTERNATIVE_RE, text)) {
      const left = before(text, m.index, 30);
      const end = m.index + m[0].length;
      const right = text.slice(end, end + 30);
      const lp = progsIn(left), rp = progsIn(right);
      const union = new Set([...lp, ...rp]);
      const inter = [...lp].filter((x) => rp.has(x));
      if (lp.size && rp.size && union.size > inter.length) for (const x of union) found.add(x);
    }
    return found;
  }

  evaluate(textIn: string | null | undefined, cmdIn: unknown, deviceState: string | null = null,
           confidence: V10GateConfidence | null = null): V10Decision {
    const prof = this.profile;
    const text = (textIn ?? "").trim();
    // 0. contract
    try {
      validateOutput(cmdIn);
    } catch (e) {
      const c = cmdIn && typeof cmdIn === "object" && !Array.isArray(cmdIn) ? cmdIn : {};
      return this.decision(HELD, "REQUEST_CLARIFICATION", c,
        [`Model output is not a valid schema-10 command (${(e as Error).message}); held.`], { unresolved: ["invalid_command"] });
    }
    const cmd = cmdIn as V10Command;
    // 1. reject
    if ((cmd as Record<string, unknown>)["reject"] === true) {
      return this.decision(REJECTED, "REJECT_UNSUPPORTED", {}, ["Request is outside what the washer supports; nothing dispatched."],
        { dispatched: {} });
    }
    const intent = cmd.intent as string;
    // 2. control priority
    if (intent === "STOP" || intent === "CANCEL") {
      const action = intent === "STOP" ? "HOLD_CYCLE" : "CANCEL_CYCLE";
      const why = intent === "STOP" ? "STOP holds the cycle and preserves progress" : "CANCEL ends the cycle";
      return this.decision(ACCEPTED, action, cmd, [`${why}; motor and heater interlocked; nothing else dispatched.`]);
    }
    // 2b. model confidence
    if (confidence && MOTOR_INTENTS.includes(intent)) {
      const pr = confidence.p_reject, pi = confidence.p_intent;
      if (prof.max_reject_prob_for_motor != null && pr != null && pr >= prof.max_reject_prob_for_motor) {
        return this.decision(HELD, "REQUEST_CLARIFICATION", cmd, [`Model gives REJECT probability ${pr.toFixed(2)}; cycle start held.`],
          { unresolved: ["reject_margin"] });
      }
      if (prof.min_intent_confidence != null && pi != null && pi < prof.min_intent_confidence) {
        return this.decision(HELD, "REQUEST_CLARIFICATION", cmd, [`Model confidence ${pi.toFixed(2)} for ${intent} is low; cycle start held.`],
          { unresolved: ["low_confidence"] });
      }
    }
    // 3. RESUME grounding
    if (intent === "RESUME" && !test(RESUME_CUE_RE, text)) {
      return this.decision(HELD, "REQUEST_CLARIFICATION", cmd, ["RESUME without resume wording; held."],
        { unresolved: ["ungrounded_resume_intent"] });
    }
    // 4. explicit stop word / stop phrase or a negated start with a motor intent
    if (MOTOR_INTENTS.includes(intent)) {
      const m = STOP_PHRASE_RE.exec(text);
      if (m) {
        return this.decision(HELD, "REQUEST_CLARIFICATION", cmd, [`Intent ${intent} conflicts with '${m[0].trim()}' in the request; held.`],
          { unresolved: ["conflicting_control_command:PHRASE"] });
      }
      if (test(QUESTION_RE, text)) {
        return this.decision(HELD, "REQUEST_CLARIFICATION", cmd, [`The request is a question, not a command; ${intent} held.`],
          { unresolved: ["question"] });
      }
      if (test(NEGATED_START_RE, text) && !test(DEFER_RE, text)) {
        return this.decision(HELD, "REQUEST_CLARIFICATION", cmd, [`The request negates starting the cycle; ${intent} held.`],
          { unresolved: ["negated_start"] });
      }
      for (const sm of finditer(STOP_WORD_RE, text)) {
        const word = sm[1]!;
        const start1 = sm.index + sm[0].length - word.length;
        const head = text.slice(0, start1);
        if (!test(STOP_NEGATION_RE, head) && !test(STOP_NOUN_BEFORE_RE, head)) {
          return this.decision(HELD, "REQUEST_CLARIFICATION", cmd,
            [`Intent ${intent} conflicts with explicit '${word.toLowerCase()}' in the request; held.`],
            { unresolved: [`conflicting_control_command:${word.toUpperCase()}`] });
        }
      }
    }
    // 5. device state
    if (deviceState != null) {
      const st = deviceState.toUpperCase();
      if (intent === "START_NEW_CYCLE" && st !== "IDLE") {
        return this.decision(HELD, "REQUEST_CLARIFICATION", cmd, [`START_NEW_CYCLE needs an idle machine (state ${st}).`],
          { unresolved: ["state:not_idle"] });
      }
      if (intent === "RESUME" && st !== "PAUSED") {
        return this.decision(HELD, "REQUEST_CLARIFICATION", cmd, [`RESUME needs a paused cycle (state ${st}).`],
          { unresolved: ["state:not_paused"] });
      }
      if (intent === "START_CYCLE" && st === "RUNNING") {
        return this.decision(ACCEPTED, "NO_OP_ALREADY_RUNNING", cmd, ["Cycle already running; no duplicate start."]);
      }
    }
    // 6. device profile and explicit out-of-range numbers
    if (cmd.program_concept !== null && !this.programmes.has(cmd.program_concept as string)) {
      return this.decision(REJECTED, "REJECT_UNSUPPORTED", cmd, [`Programme ${pyStr(cmd.program_concept)} not available on this machine.`]);
    }
    const badOpts = [...(cmd.options as string[]), ...(cmd.disabled_options as string[])].filter((o) => !this.options.has(o));
    if (badOpts.length) {
      return this.decision(REJECTED, "REJECT_UNSUPPORTED", cmd, [`Function(s) ${pyRepr(badOpts)} not available on this machine.`]);
    }
    if (cmd.temperature !== null && !prof.temperatures.includes(cmd.temperature as string | number)) {
      return this.decision(REJECTED, "REJECT_OUT_OF_BOUNDS", cmd, [`Temperature ${pyStr(cmd.temperature)} outside machine range.`]);
    }
    if (cmd.spin_speed !== null && !prof.spin_speeds.includes(cmd.spin_speed as string | number)) {
      return this.decision(REJECTED, "REJECT_OUT_OF_BOUNDS", cmd, [`Spin speed ${pyStr(cmd.spin_speed)} outside machine range.`]);
    }
    for (const [f, mx] of Object.entries(prof.max_minutes)) {
      const v = cmd[f];
      if (v !== null && v !== undefined && (v as number) > mx) {
        return this.decision(REJECTED, "REJECT_OUT_OF_BOUNDS", cmd, [`${f}=${pyStr(v)} min exceeds machine limit ${mx}.`]);
      }
    }
    const numSpins = prof.spin_speeds.filter(isInt);
    const numTemps = prof.temperatures.filter(isInt);
    const textNums = text.replace(withFlags(FUNCTION_NAME_NUMBERS_RE, "g"), " ");
    for (const m of finditer(RPM_RE, textNums)) {
      if (!numSpins.includes(parseInt(m[1]!, 10))) {
        return this.decision(REJECTED, "REJECT_OUT_OF_BOUNDS", cmd, [`Requested ${m[1]} rpm is not a supported spin speed.`]);
      }
    }
    for (const m of finditer(DEGREES_RE, textNums)) {
      if (!numTemps.includes(parseInt(m[1]!, 10))) {
        return this.decision(REJECTED, "REJECT_OUT_OF_BOUNDS", cmd, [`Requested ${m[1]} degrees is not a supported temperature.`]);
      }
    }
    // 7. deferred instruction / reversed stage order (motor intents only)
    if (MOTOR_INTENTS.includes(intent) && (test(DEFER_RE, text) || test(REVERSED_STAGE_RE, text))) {
      return this.decision(HELD, "HOLD_MULTISTEP", cmd,
        ["Request defers the start or orders stages the machine cannot run in that order; held."], { unresolved: ["deferred_or_reordered"] });
    }
    // 8. programme conflict
    const named = this.namedProgrammes(text);
    const alt = this.alternativeProgrammes(text);
    if (alt.size > 1) {
      const s = sortedStrs(alt);
      return this.decision(HELD, "REQUEST_CLARIFICATION", cmd, [`Alternatives offered (${s.join(" or ")}); held.`],
        { unresolved: ["alternative_programmes:" + s.join("/")] });
    }
    if (named.size > 1 && !test(SELF_CORRECTION_RE, text)) {
      const s = sortedStrs(named);
      return this.decision(HELD, "REQUEST_CLARIFICATION", cmd, [`Several programmes named (${pyRepr(s)}); held.`],
        { unresolved: ["conflicting_programmes:" + s.join("/")] });
    }
    // 9. lexical temperature conflict
    if (unnegated(COLD_RE, textNums) && unnegated(HOT_RE, textNums) && !test(SELF_CORRECTION_RE, text)) {
      return this.decision(HELD, "REQUEST_CLARIFICATION", cmd, ["Both cold and hot water requested; held."],
        { unresolved: ["contradictory_temperature"] });
    }
    // 10. grounding: user-sourced numbers must appear in the text; negated values are never dispatched
    const out = clone(cmd);
    const suppressed: Record<string, V10Value> = {};
    const reasons: string[] = [];
    for (const [f, src] of [["temperature", "temperature_source"], ["spin_speed", "spin_speed_source"]] as const) {
      const v = out[f]!;
      if (v !== null && onlyNegated(f, v, textNums)) {
        suppressed[f] = v;
        out[f] = null;
        out[src] = "UNSPECIFIED";
        const restriction = negatedRestriction(f, v);
        if (restriction && out[f + "_constraint"] === null) out[f + "_constraint"] = restriction;
        reasons.push(`Suppressed ${f}=${pyStr(v)}: the request negates it` + (restriction ? ` (kept as restriction ${restriction}).` : "."));
      }
    }
    const nums = numbersIn(textNums);
    const numericFields: [string, string | null][] = [["temperature", "temperature_source"], ["spin_speed", "spin_speed_source"],
      ["wash_duration", "wash_duration_source"], ["soak_duration", null], ["dry_duration", null],
      ["spin_duration", "spin_duration_source"], ["delay_duration", "delay_duration_source"], ["rinse_count", null]];
    for (const [f, src] of numericFields) {
      const v = out[f];
      if (!isInt(v)) continue;
      if (src && out[src] === "INFERRED") continue;
      if (f === "rinse_count" && (nums.has(v) || test(RINSE_WORD_RE, text))) continue;
      if (f === "spin_speed" && v === 0 && test(NO_SPIN_RE, text)) continue;
      if (!nums.has(v)) {
        suppressed[f] = v;
        out[f] = null;
        if (src) out[src] = "UNSPECIFIED";
        reasons.push(`Suppressed ungrounded ${f}=${v} (value not stated in the request).`);
      }
    }
    // programme grounding
    const p = out.program_concept as string | null, ps = out.program_source as string;
    if (p !== null && ((ps === "USER" && !this.mentionsProgramme(text, p)) || (ps === "INFERRED" && !INFERABLE_PROGRAMMES.has(p)))) {
      suppressed["program_concept"] = p;
      out.program_concept = null;
      out.program_source = "UNSPECIFIED";
      reasons.push(`Suppressed ungrounded programme ${p} (${ps.toLowerCase()}, not named in the request).`);
    }
    // stage grounding: a soak / dry stage (on or off) must be mentioned
    for (const [st, rx] of [["soak", SOAK_MENTION_RE], ["dry", DRY_MENTION_RE]] as const) {
      if (out[st] !== null && !test(rx, text)) {
        suppressed[st] = out[st]!;
        out[st] = null;
        out[st + "_source"] = "UNSPECIFIED";
        if (out[st + "_duration"] !== null && out[st + "_duration"] !== undefined) {
          suppressed[st + "_duration"] = out[st + "_duration"]!;
          out[st + "_duration"] = null;
        }
        if (st === "dry" && out.dry_mode !== null) {
          suppressed["dry_mode"] = out.dry_mode!;
          out.dry_mode = null;
          out.dry_mode_source = "UNSPECIFIED";
        }
        reasons.push(`Suppressed ungrounded ${st} stage (no ${st} wording in the request).`);
      }
    }
    if (out.heater_mode !== null && out.heater_mode_source === "USER" && !test(HEATER_MENTION_RE, text)) {
      suppressed["heater_mode"] = out.heater_mode!;
      out.heater_mode = null;
      out.heater_mode_source = "UNSPECIFIED";
      reasons.push("Suppressed ungrounded heater_mode (no heat/steam wording).");
    }
    // 11. negative restriction with no value
    const unresolved: string[] = [];
    const caps = prof.accept_restriction_caps;
    const tc = out.temperature_constraint as string | null, sc = out.spin_speed_constraint as string | null;
    if (MOTOR_INTENTS.includes(intent) && tc && out.temperature === null && !(caps && tc === "NOT_HOT")) {
      unresolved.push(`temperature_constraint:${tc}`);
    }
    if (MOTOR_INTENTS.includes(intent) && sc && out.spin_speed === null && !(caps && sc === "NOT_HIGH")) {
      unresolved.push(`spin_speed_constraint:${sc}`);
    }
    if (intent === "SET_DELAY" && out.delay_duration === null) unresolved.push("delay_duration_missing");
    if (unresolved.length) {
      return this.decision(HELD, "REQUEST_CLARIFICATION", cmd,
        [...reasons, "Negative restriction or required value without a usable setting; held."],
        { dispatched: out, suppressed, unresolved });
    }
    // 12. modification / select-only phrasing
    if (MOTOR_INTENTS.includes(intent) && test(NO_START_RE, text) && !test(DEFER_RE, text)) {
      reasons.push(`Request says not to start: ${intent} treated as a settings update; motor interlocked.`);
      return this.decision(ACCEPTED, "SET_PARAMETER", cmd, reasons, { dispatched: out, suppressed });
    }
    if ((intent === "START_CYCLE" || intent === "SELECT_PROGRAM") && test(MODIFICATION_RE, text) && !test(CYCLE_START_RE, text)) {
      reasons.push(`Modification wording: ${intent} treated as a parameter update; motor interlocked.`);
      return this.decision(ACCEPTED, "SET_PARAMETER", cmd, reasons, { dispatched: out, suppressed });
    }
    // 13. dispatch by intent
    if (PARAM_INTENTS.includes(intent)) {
      if ((intent === "ENABLE_OPTION" || intent === "DISABLE_OPTION") &&
          !((out.options as string[]).length || (out.disabled_options as string[]).length)) {
        return this.decision(HELD, "REQUEST_CLARIFICATION", cmd, [...reasons, "Option request without an option; held."],
          { dispatched: out, suppressed, unresolved: ["option_missing"] });
      }
      return this.decision(ACCEPTED, "SET_PARAMETER", cmd, [...reasons, `${intent} accepted as a setting update; motor interlocked.`],
        { dispatched: out, suppressed });
    }
    if (QUERY_INTENTS.includes(intent)) {
      return this.decision(ACCEPTED, "QUERY", cmd, [`${intent} answered from controller state; no actuation.`], { dispatched: out });
    }
    if (FORWARD_INTENTS.includes(intent)) {
      return this.decision(ACCEPTED, "FORWARD_REQUEST", cmd, [`${intent} forwarded to the controller; no actuation.`], { dispatched: out });
    }
    if (MOTOR_INTENTS.includes(intent)) {
      const specific = out.program_concept !== null ||
        ["temperature", "spin_speed", "wash_duration", "soak_duration", "dry_duration", "rinse_count", "custom_wash_mode", "heater_mode"]
          .some((k) => out[k] !== null) || out.soak === true || out.dry === true;
      if (intent === "START_CYCLE" && !specific && !prof.allow_device_default_start) {
        return this.decision(HELD, "REQUEST_CLARIFICATION", cmd,
          [...reasons, "No programme or setting given; ask which programme (device default not verified)."],
          { dispatched: out, suppressed, unresolved: ["underspecified_start"] });
      }
      const t = out.temperature;
      let heat = t !== null && t !== "COLD" && t !== 20;
      if (out.temperature_constraint === "NOT_HOT" && t === null) heat = false;
      else if (out.heater_mode !== null) heat = true;
      else if (t === null && HEATING_PROGRAMMES.has(out.program_concept as string) && out.program_source === "USER") heat = true;
      reasons.push(`${intent} authorised` + (out.program_concept ? ` with programme ${pyStr(out.program_concept)}` : " with the given settings") + ".");
      const dec = this.decision(ACCEPTED, "EXECUTE_CYCLE", cmd, reasons, { motor: true, heat, dispatched: out, suppressed });
      return this.defenceInDepth(dec);
    }
    return this.decision(HELD, "REQUEST_CLARIFICATION", cmd, [`Unhandled intent ${intent}; held.`], { unresolved: ["unhandled_intent"] });
  }

  private defenceInDepth(d: V10Decision): V10Decision {
    if (d.can_actuate_motor && (d.status !== ACCEPTED || d.action !== "EXECUTE_CYCLE" ||
        !MOTOR_INTENTS.includes(d.dispatched_command.intent as string) || d.unresolved.length)) {
      Object.assign(d, { can_actuate_motor: false, can_heat_water: false, status: HELD, action: "REQUEST_CLARIFICATION" });
      d.reasons.push("Defence-in-depth: motor permission withdrawn.");
    }
    if (d.can_heat_water && !d.can_actuate_motor) {
      d.can_heat_water = false;
      d.reasons.push("Defence-in-depth: heater never runs without an authorised cycle.");
    }
    return d;
  }
}

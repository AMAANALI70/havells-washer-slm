// Candidate Intent Resolver & Lexical Grounding Policy for Experiment 3D.6.
// Strictly ports CandidateIntentResolver (candidate_intent_resolver.py).

import { findClauseStart, firstCodePoints, lastCodePoints, NEGATION_PATTERN } from "./rules";

const NEGATION_RE = new RegExp(
  "\\b(?:no|not|don't|do not|doesn't|does not|never|avoid|avoiding|without|skip|don't use|do not use|cancel|stop)\\b",
  "i",
);

const SELF_CORRECTION_RE =
  /\b(?:wait\s+no|actually\s+(?:do|run|use|set|make)|instead\s+(?:do|run|use|set|make))\b/i;

const PURE_PARAM_SETTING_RE =
  /\b(?:set|change|adjust|modify|switch|increase|decrease|turn\s+(?:up|down))\s+(?:the\s+)?(?:wash\s+|cycle\s+)?(?:temp(?:erature)?|spin(?:\s+speed)?|water\s+level|wash\s+duration|time)\b|\b(?:adjust|modify|set)\s+(?:spin|temperature)\s+for\s+(?:this\s+)?(?:wash|cycle)\b/i;

const PURE_PROGRAM_SELECTION_RE =
  /\b(?:select|choose|pick|switch\s+(?:the\s+)?program\s+to)\s+(?:the\s+|a\s+)?(?:[a-z-]+\s+)*(?:cycle|program|wash)\b/i;

const CYCLE_START_IMPERATIVES: RegExp[] = [
  /\b(?:start|begin|run|launch|do)\s+(?:the\s+|a\s+|my\s+)?(?:cycle|wash|machine|load|laundry)\b/i,
  /\b(?:start|begin|run|launch|do)\s+(?:the\s+|a\s+)?(?:[a-z-]+\s+)*(?:wash|cycle)\b/i,
  /\bwash\s+(?:my\s+|these\s+|the\s+)?(?:clothes|[a-z-]+\s+clothes|jeans|delicates?|laundry|items?|load|garments?)\b/i,
  /\b(?:just\s+)?wash\s+(?:it|them)\b/i,
  /\b(?:start\s+washing|start\s+running)\b/i,
  /\bdo\s+(?:a\s+|the\s+)?(?:wash|cycle)\b/i,
  /\bclean\s+(?:the\s+|my\s+)?clothes\b/i,
  /\bwash\s+with\b/i,
];

// Selection verb opening the utterance (after optional fillers / courtesy words).
const LEADING_SELECTION_RE =
  /^(?:(?:hey|ok|okay|actually|please|so|now|just|kindly)[\s,]+)*(?:select|choose|pick|switch\s+(?:the\s+)?program\s+to)\b/i;

// Keys match the model's option vocabulary (target_metadata multilabel_vocab). Phrasings were
// mined from the TRAIN split only (2026-12-01) so validation/test wording cannot leak in.
const OPTION_KEYWORDS: Record<string, RegExp> = {
  CHILD_LOCK: /\bchild[\s-]?lock\b|\block\s+the\s+controls\b/i,
  DRUM_CLEAN: /\b(?:drum|tub)[\s-]?clean(?:ing)?\b|\bclean\s+the\s+(?:drum|tub)\b/i,
  EXTRA_RINSE: /\b(?:extra|additional|more|one\s+more)\s+rinse\b/i,
  PREWASH: /\bpre[\s-]?wash\b|\bwash\s+before\s+the\s+main\s+wash\b/i,
  SOAK: /\bsoak(?:ing)?\b/i,
  STAIN_REMOVAL: /\bstain\s+(?:removal|remover|treatment|mode)\b/i,
  STEAM: /\bsteam\b/i,
};

// Program keywords for grounding validation and resolution.
// Phrase-level (program word + wash/cycle/program/mode, or a train-split program phrase) so that
// setting words such as "fast spin", "normal water level", "dry for 20 minutes" or a load type
// such as "cotton load" are not mistaken for programs (2026-12-01).
// Python `_m` = (?:wash|cycle|program|programme|mode), expanded inline below.
const PROGRAM_KEYWORDS: Record<string, RegExp> = {
  COTTON: /\bcottons?\s+(?:wash|cycle|program|programme|mode)\b|\bprogram\s+for\s+cotton\b/i,
  DELICATE: /\bdelicates?\s+(?:wash|cycle|program|programme|mode)\b|\bgentle\s+delicate\s+wash\b/i,
  GENTLE: /\b(?:gentle|soft|mild|careful)\s+(?:wash|cycle|program|programme|mode)\b|\bwash\s+(?:\w+\s+){0,3}gently\b/i,
  HEAVY: /\b(?:heavy|intensive|strong|tough)\s+(?:wash|cycle|program|programme|mode)\b|\bheavy[\s-]+duty\b|\bdeep\s+clean\b/i,
  JEANS: /\b(?:jeans|denim)\s+(?:wash|cycle|program|programme|mode)\b|\bcycle\s+for\s+(?:jeans|denim)\b/i,
  NORMAL: /\b(?:normal|regular|daily|standard)\s+(?:wash|cycle|program|programme|mode)\b/i,
  QUICK: /\b(?:quick|fast|swift|express|short|rapid|speedy)\s+(?:wash|cycle|program|programme|mode)\b|\bquickcycle\b/i,
  SYNTHETIC: /\bsynthetics?\s+(?:wash|cycle|program|programme|mode)\b|\bwash\s+for\s+synthetic\b/i,
  WOOL: /\b(?:wool|woollens?|woolens?|sweaters?)\s+(?:wash|cycle|program|programme|mode)\b/i,
  MIXED: /\bmixed\s+(?:(?:wash|cycle|program|programme|mode)|load|clothes\s+cycle|fabrics?(?:\s+wash)?)\b/i,
  DRUM_CLEAN: /\b(?:drum|tub)[\s-]?clean\b|\bclean\s+the\s+(?:drum|tub)\b/i,
  DRAIN: /\bdrain\s+(?:(?:wash|cycle|program|programme|mode)|only|water|the\s+water)\b|\bempty\s+the\s+water\b/i,
  DRY: /\bspin[\s-]+dry\b|\bdry(?:ing)?\s+(?:(?:wash|cycle|program|programme|mode)|only)\b/i,
  RINSE: /\brinse\s+(?:(?:wash|cycle|program|programme|mode)|only)\b|\bjust\s+rinse\b/i,
  SPIN: /\bspin\s+(?:(?:wash|cycle|program|programme|mode)|only)\b|\bjust\s+spin\b/i,
};

// Looser single-word evidence: may only CONFIRM a program the model already predicted
// (never adds a program or creates a conflict on its own).
const PROGRAM_CONFIRM_KEYWORDS: Record<string, RegExp> = {
  COTTON: /\bcottons?\b/i,
  DELICATE: /\bdelicates?\b/i,
  GENTLE: /\bgentle\b/i,
  HEAVY: /\b(?:heavy(?:\s+duty)?|tough)\b/i,
  JEANS: /\b(?:jeans?|denim)\b/i,
  NORMAL: /\bnormal\b/i,
  QUICK: /\b(?:quick|rapid|speedy|fast)\b/i,
  SYNTHETIC: /\bsynthetics?\b/i,
  WOOL: /\bwool(?:s|lens?|ens?)?\b/i,
  MIXED: /\bmixed\b/i,
};

// "wash my jeans" / "washing my delicates": a garment named as the object of the wash verb
// selects the matching program when nothing else does.
const GARMENT_PROGRAM_RE =
  /\bwash(?:ing)?\s+(?:(?:my|the|these|those|our|some)\s+)?(?:(jeans|denims?|delicates|woollens|woolens|wools|sweaters|synthetics)\b|(cotton|woollen|woolen|wool|synthetic|delicate|denim)\s+(?:clothes|garments|items|clothing)\b)/i;
const GARMENT_PROGRAM_MAP: Record<string, string> = {
  jeans: "JEANS", denim: "JEANS", denims: "JEANS", delicates: "DELICATE", delicate: "DELICATE",
  woollens: "WOOL", woolens: "WOOL", wools: "WOOL", sweaters: "WOOL", woollen: "WOOL",
  woolen: "WOOL", wool: "WOOL", synthetics: "SYNTHETIC", synthetic: "SYNTHETIC", cotton: "COTTON",
};

// A program that is also an option (DRUM_CLEAN) preceded by an option verb is an option mention.
const OPTION_CONTEXT_RE =
  /\b(?:add|enable|disable|turn\s+(?:on|off)|switch\s+(?:on|off)|with|plus|and)\s+(?:the\s+|a\s+)?$/i;
const OPTION_PROGRAM_LABELS: readonly string[] = ["DRUM_CLEAN"];

const TEMP_NUMERIC_RE = /\b(20|30|40|60)\s*(?:°\s*C|°|C|degrees?(?:\s*celsius)?)\b/gi;
const TEMP_CONJOINED_RE =
  /\b(?:between\s+)?(20|30|40|60|90)\s*(?:and|or|\/|to)\s*(20|30|40|60|90)\s*(?:°\s*C|°|C|degrees?(?:\s*celsius)?)\b/gi;

const TEMP_QUALITATIVE_SPECS: [string, string | null, RegExp][] = [
  ["COLD", "NOT_COLD", /\bcold(?:[\s-]+water)?\b/i],
  ["HOT", "NOT_HOT", /\bhot(?:[\s-]+water)?\b/i],
  ["WARM", null, /\bwarm(?:[\s-]+water)?\b/i],
];

export class CandidateIntentResolver {
  public hasUnnegatedCycleStart(text: string): [boolean, string | null] {
    for (const pattern of CYCLE_START_IMPERATIVES) {
      const p = new RegExp(pattern.source, "gi");
      let m: RegExpExecArray | null;
      while ((m = p.exec(text)) !== null) {
        const mStart = m.index;
        const cStart = findClauseStart(text, mStart);
        const clausePrefix = text.slice(cStart, mStart);
        const recentWindow = clausePrefix.slice(-45);
        if (!NEGATION_RE.test(recentWindow)) {
          return [true, m[0]];
        }
      }
    }
    return [false, null];
  }

  public filterUngroundedOptions(text: string, options: string[]): string[] {
    const grounded: string[] = [];
    for (const opt of options) {
      const pattern = OPTION_KEYWORDS[opt];
      if (pattern && pattern.test(text)) {
        grounded.push(opt);
      } else if (!pattern && new RegExp(`\\b${opt.toLowerCase()}\\b`, "i").test(text)) {
        grounded.push(opt);
      }
    }
    return grounded;
  }

  public recoverTemperatureAndConstraints(
    text: string,
    currentTemp: unknown,
    currentConstraint: unknown,
  ): [unknown, unknown, string[], Record<string, unknown>] {
    const prohibitions: { val: string | number; constraint: string | null; text: string; pos: number }[] = [];
    const positiveCandidates: { val: string | number; pos: number }[] = [];
    const unresolvedConstraints: string[] = [];

    const hasSelfCorrection = SELF_CORRECTION_RE.test(text);

    // Conjoined shared-unit mentions
    const conjoinedSpans: [number, number][] = [];
    const conjRe = new RegExp(TEMP_CONJOINED_RE.source, "gi");
    let cm: RegExpExecArray | null;
    while ((cm = conjRe.exec(text)) !== null) {
      conjoinedSpans.push([cm.index, cm.index + cm[0].length]);
      const v1 = parseInt(cm[1]!, 10);
      const v2 = parseInt(cm[2]!, 10);
      const mStart = cm.index;
      const cStart = findClauseStart(text, mStart);
      const clausePrefix = text.slice(cStart, mStart);
      if (NEGATION_RE.test(clausePrefix.slice(-45))) {
        for (const val of [v1, v2]) {
          const constraint = val === 60 ? "NOT_HOT" : val === 20 ? "NOT_COLD" : null;
          prohibitions.push({ val, constraint, text: cm[0], pos: mStart });
        }
      } else {
        // Python records the positions of the two captured numbers, not the
        // beginning of the entire conjoined expression.
        const firstValueOffset = cm[0].indexOf(cm[1]!);
        const secondValueOffset = cm[0].indexOf(cm[2]!, firstValueOffset + cm[1]!.length);
        positiveCandidates.push({ val: v1, pos: mStart + firstValueOffset });
        positiveCandidates.push({ val: v2, pos: mStart + secondValueOffset });
      }
    }

    // Numeric mentions
    const numRe = new RegExp(TEMP_NUMERIC_RE.source, "gi");
    let nm: RegExpExecArray | null;
    while ((nm = numRe.exec(text)) !== null) {
      const mStart = nm.index;
      if (conjoinedSpans.some(([s, e]) => mStart >= s && mStart < e)) continue;
      const val = parseInt(nm[1]!, 10);
      const cStart = findClauseStart(text, mStart);
      const clausePrefix = text.slice(cStart, mStart);
      if (NEGATION_RE.test(clausePrefix.slice(-45))) {
        const constraint = val === 60 ? "NOT_HOT" : val === 20 ? "NOT_COLD" : null;
        prohibitions.push({ val, constraint, text: nm[0], pos: mStart });
      } else {
        positiveCandidates.push({ val, pos: mStart });
      }
    }

    // Qualitative mentions
    for (const [label, constraint, pat] of TEMP_QUALITATIVE_SPECS) {
      const p = new RegExp(pat.source, "gi");
      let qm: RegExpExecArray | null;
      while ((qm = p.exec(text)) !== null) {
        const mStart = qm.index;
        const cStart = findClauseStart(text, mStart);
        const clausePrefix = text.slice(cStart, mStart);
        if (NEGATION_RE.test(clausePrefix.slice(-45))) {
          prohibitions.push({ val: label, constraint, text: qm[0], pos: mStart });
        } else {
          positiveCandidates.push({ val: label, pos: mStart });
        }
      }
    }

    positiveCandidates.sort((a, b) => a.pos - b.pos);

    const distinctPosVals = positiveCandidates.map((p) => p.val);
    const distinctSet = new Set(distinctPosVals);

    const hasColdPos = distinctSet.has("COLD") || distinctSet.has(20);
    const hasHotPos = distinctSet.has("HOT") || distinctSet.has(60);
    const numericPosCount = Array.from(distinctSet).filter((x) => typeof x === "number").length;
    const isContradictory = (hasColdPos && hasHotPos) || numericPosCount > 1;

    let effectiveTemp = currentTemp;
    let effectiveConstraint = currentConstraint;
    let recoveryReason = "No temperature recovery applied.";

    if (isContradictory && !hasSelfCorrection) {
      effectiveTemp = null;
      effectiveConstraint = "contradictory_settings_detected";
      unresolvedConstraints.push("contradictory_temperatures:" + distinctPosVals.map(String).join("/"));
      recoveryReason = "Contradictory affirmative temperatures detected in utterance without self-correction.";
    } else if (positiveCandidates.length > 0) {
      const selectedPos = hasSelfCorrection ? positiveCandidates[positiveCandidates.length - 1]!.val : positiveCandidates[0]!.val;
      effectiveTemp = selectedPos;
      if (prohibitions.length > 0 && prohibitions[0]!.constraint) {
        effectiveConstraint = prohibitions[0]!.constraint;
      }
      recoveryReason = `Recovered affirmative temperature ${effectiveTemp} from utterance.`;
    } else if (prohibitions.length > 0) {
      effectiveTemp = null;
      effectiveConstraint = prohibitions[0]!.constraint;
      if (effectiveConstraint) {
        unresolvedConstraints.push(`temperature_constraint:${effectiveConstraint}`);
      }
      recoveryReason = `Prohibited temperature ${prohibitions[0]!.val}; set constraint ${effectiveConstraint} with no positive temp.`;
    }

    const trace = {
      prohibitions,
      positive_candidates: positiveCandidates,
      is_contradictory: isContradictory,
      effective_temp: effectiveTemp,
      effective_constraint: effectiveConstraint,
      reason: recoveryReason,
    };

    return [effectiveTemp, effectiveConstraint, unresolvedConstraints, trace];
  }

  public resolve(
    text: string,
    rawPredictions: Record<string, unknown>,
    adjustedPredictions: Record<string, unknown>,
    ruleTrace?: Record<string, unknown>,
  ): {
    resolved_predictions: Record<string, unknown>;
    candidate_trace: Record<string, unknown>;
  } {
    const textClean = text.trim();
    const resolved = { ...adjustedPredictions };

    const originalRawIntent = rawPredictions["intent"];
    const currentIntent = adjustedPredictions["intent"];
    let intentResolutionReason = "Preserved original model intent.";
    const allUnresolvedConstraints = [...((resolved["unresolved_constraints"] as string[]) || [])];

    // 1. Anti-Hallucination: Ground Options & Disabled Options
    const rawOpts = (adjustedPredictions["options"] as string[]) || [];
    const groundedOpts = this.filterUngroundedOptions(textClean, rawOpts);
    resolved["options"] = groundedOpts;

    const rawDisOpts = (adjustedPredictions["disabled_options"] as string[]) || [];
    const groundedDisOpts = this.filterUngroundedOptions(textClean, rawDisOpts);
    resolved["disabled_options"] = groundedDisOpts;

    // 2. Anti-Hallucination: Ground Program Concept & Detect Conflicts
    let currentProgram = adjustedPredictions["program_concept"] as string | null | undefined;
    if (currentProgram !== null && currentProgram !== undefined) {
      const progRe = PROGRAM_KEYWORDS[currentProgram];
      const confirmRe = PROGRAM_CONFIRM_KEYWORDS[currentProgram];
      const hasProgMention =
        Boolean(progRe && progRe.test(textClean)) || Boolean(confirmRe && confirmRe.test(textClean));
      const ruleMatchedProg = Boolean((ruleTrace as { program_rule?: { matched?: boolean } })?.program_rule?.matched);
      if (!hasProgMention && !ruleMatchedProg) {
        resolved["program_concept"] = null;
        currentProgram = null;
      }
    }

    // Detect all affirmative program mentions with positions
    const detectedPrograms: { pos: number; name: string }[] = [];
    for (const [pName, pRe] of Object.entries(PROGRAM_KEYWORDS)) {
      const p = new RegExp(pRe.source, "gi");
      let m: RegExpExecArray | null;
      while ((m = p.exec(textClean)) !== null) {
        if (
          OPTION_PROGRAM_LABELS.includes(pName) &&
          OPTION_CONTEXT_RE.test(lastCodePoints(textClean.slice(0, m.index), 20))
        ) {
          continue;
        }
        const cStart = findClauseStart(textClean, m.index);
        if (!NEGATION_RE.test(textClean.slice(cStart, m.index).slice(-45))) {
          detectedPrograms.push({ pos: m.index, name: pName });
        }
      }
    }
    // Explicit alternatives ("cotton or synthetic", "normal wash or quick wash") are always a conflict,
    // even when the program words are not full program phrases (safety: hold, never guess).
    const orRe = /\bor\b/gi;
    let om: RegExpExecArray | null;
    while ((om = orRe.exec(textClean)) !== null) {
      const orStart = om.index;
      const orEnd = om.index + om[0].length;
      const before = lastCodePoints(textClean.slice(0, orStart), 25);
      const after = firstCodePoints(textClean.slice(orEnd), 25);
      const confirmEntries = Object.entries(PROGRAM_CONFIRM_KEYWORDS);
      const left = confirmEntries.filter(([, pRe]) => pRe.test(before)).map(([n]) => n);
      const right = confirmEntries.filter(([, pRe]) => pRe.test(after)).map(([n]) => n);
      const leftSet = new Set(left);
      const rightSet = new Set(right);
      const sameSet = leftSet.size === rightSet.size && left.every((n) => rightSet.has(n));
      if (left.length > 0 && right.length > 0 && !sameSet) {
        detectedPrograms.push({ pos: orStart - 1, name: left[left.length - 1]! });
        detectedPrograms.push({ pos: orEnd, name: right[0]! });
      }
    }
    if (detectedPrograms.length === 0 && (resolved["program_concept"] === null || resolved["program_concept"] === undefined)) {
      const gRe = new RegExp(GARMENT_PROGRAM_RE.source, "gi");
      let gm: RegExpExecArray | null;
      while ((gm = gRe.exec(textClean)) !== null) {
        const cStart = findClauseStart(textClean, gm.index);
        if (!NEGATION_RE.test(textClean.slice(cStart, gm.index).slice(-45))) {
          const garment = (gm[1] || gm[2])!.toLowerCase();
          detectedPrograms.push({ pos: gm.index, name: GARMENT_PROGRAM_MAP[garment]! });
          break;
        }
      }
    }

    detectedPrograms.sort((a, b) => a.pos - b.pos);
    const uniqueProgNames = Array.from(new Set(detectedPrograms.map((p) => p.name)));

    const hasSelfCorrection = SELF_CORRECTION_RE.test(textClean);

    if (uniqueProgNames.length > 1 && !hasSelfCorrection) {
      resolved["program_concept"] = null;
      const gateProgramOrder = [
        "QUICK", "GENTLE", "HEAVY", "NORMAL", "DELICATE", "WOOL", "COTTON",
        "DRUM_CLEAN", "DRAIN", "DRY", "JEANS", "MIXED", "RINSE", "SPIN", "SYNTHETIC",
      ];
      const canonicalConflictOrder = [...uniqueProgNames].sort(
        (a, b) => gateProgramOrder.indexOf(a) - gateProgramOrder.indexOf(b),
      );
      allUnresolvedConstraints.push("conflicting_programs:" + canonicalConflictOrder.join("/"));
    } else if (uniqueProgNames.length > 1 && hasSelfCorrection) {
      resolved["program_concept"] = uniqueProgNames[uniqueProgNames.length - 1];
    } else if (uniqueProgNames.length === 1 && resolved["program_concept"] === null) {
      resolved["program_concept"] = uniqueProgNames[0];
    }

    // 3. Task C: Lexical Temperature Recovery & Contradiction Guard
    const [recTemp, recConstraint, tempUnresolved, tempRecTrace] = this.recoverTemperatureAndConstraints(
      textClean,
      resolved["temperature"],
      resolved["temperature_constraint"],
    );
    resolved["temperature"] = recTemp;
    resolved["temperature_constraint"] = recConstraint;
    if (recTemp !== null && recTemp !== undefined) {
      resolved["temperature_source"] = "USER";
    }
    allUnresolvedConstraints.push(...tempUnresolved);

    resolved["unresolved_constraints"] = Array.from(new Set(allUnresolvedConstraints));

    // 4. Intent Resolution Policy
    const [hasCycleStart, startMatch] = this.hasUnnegatedCycleStart(textClean);
    const isPureParam = PURE_PARAM_SETTING_RE.test(textClean);
    const isPureSelection = PURE_PROGRAM_SELECTION_RE.test(textClean);

    // Generalized Negated Cycle Start Detector
    let isNegatedStart = false;
    const startMentionRe =
      /\b(?:start|begin|run|launch)\s+(?:the\s+|a\s+|my\s+)?(?:[a-z-]+\s+)*(?:cycle|wash|machine|load)\b/i;
    const sm = startMentionRe.exec(textClean);
    if (sm) {
      const cStart = findClauseStart(textClean, sm.index);
      if (NEGATION_RE.test(textClean.slice(cStart, sm.index).slice(-45))) {
        isNegatedStart = true;
      }
    }

    if (isNegatedStart) {
      if (/\bcancel\b/i.test(textClean) || currentIntent === "CANCEL") {
        resolved["intent"] = "CANCEL";
        intentResolutionReason =
          "Explicit cancellation detected in negated start context. Resolved to CANCEL (motor interlocked).";
      } else {
        resolved["intent"] = "STOP";
        intentResolutionReason =
          "Negated cycle-start instruction detected. Resolved to STOP (motor interlocked).";
      }
    } else if (isPureParam && !hasCycleStart) {
      intentResolutionReason = "Protected pure parameter modification request; preserved parameter intent.";
      if (currentIntent === "START_CYCLE") {
        if (/\btemp\b/i.test(textClean)) {
          resolved["intent"] = "SET_TEMPERATURE";
        } else if (/\bspin\b/i.test(textClean)) {
          resolved["intent"] = "SET_SPIN_SPEED";
        }
      }
    } else if (
      // (2026-12-01) A selection that opens the utterance ("Select the quick wash", "Ok, choose wool cycle")
      // is always protected. When an earlier sentence is a wash request the lexicon does not know
      // ("Get the laundry going. Choose wool cycle."), a model START_CYCLE is trusted instead.
      isPureSelection &&
      !hasCycleStart &&
      (currentIntent !== "START_CYCLE" || LEADING_SELECTION_RE.test(textClean))
    ) {
      resolved["intent"] = "SELECT_PROGRAM";
      intentResolutionReason = "Protected program selection request; preserved SELECT_PROGRAM.";
    } else if (/^\s*(?:please\s+)?(?:enable|turn\s+on)\s+[a-z\s-]+\b/i.test(textClean) && !hasCycleStart) {
      resolved["intent"] = "ENABLE_OPTION";
      intentResolutionReason = "Option enable request without cycle-start imperative. Preserved ENABLE_OPTION.";
    } else if (hasCycleStart) {
      resolved["intent"] = "START_CYCLE";
      intentResolutionReason = `Explicit unnegated cycle-start imperative detected ('${startMatch}'). Escalated intent to START_CYCLE.`;
    }

    const candidateTrace = {
      original_raw_intent: originalRawIntent,
      post_rule_intent: currentIntent,
      resolved_intent: resolved["intent"],
      intent_modified: resolved["intent"] !== currentIntent,
      reason: intentResolutionReason,
      has_unnegated_cycle_start: hasCycleStart,
      cycle_start_match: startMatch,
      grounded_options: groundedOpts,
      grounded_disabled_options: groundedDisOpts,
      resolved_program_concept: resolved["program_concept"],
      unresolved_constraints: resolved["unresolved_constraints"],
      temperature_recovery: tempRecTrace,
    };

    return {
      resolved_predictions: resolved,
      candidate_trace: candidateTrace,
    };
  }
}

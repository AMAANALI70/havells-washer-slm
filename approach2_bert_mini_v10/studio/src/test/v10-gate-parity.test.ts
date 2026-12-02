/**
 * Schema-10 gate: acceptance scenarios (port of test_v10_gate.py) + golden parity with the Python gate.
 * Cases: fixtures/v10_gate_cases.json (hand-written). Golden: fixtures/v10_gate_golden.json, produced by
 * `python tools/v10_gate_golden.py` from the Python reference (v10_gate.py / v10_schema.py / v10_rules.py).
 */
import { describe, expect, it } from "vitest";
import cases from "./fixtures/v10_gate_cases.json";
import golden from "./fixtures/v10_gate_golden.json";
import { V10SafetyGate, type V10Profile } from "@/lib/washer/v10/gate";
import { V10Rules } from "@/lib/washer/v10/rules";
import { DEFAULTS, PROGRAMS, clone, normaliseCommand, type V10Command, type V10Value } from "@/lib/washer/v10/schema";

interface Case {
  id: string; group: string; text: string;
  cmd?: Record<string, V10Value>; override?: Record<string, V10Value>; raw?: Record<string, unknown>;
  state?: string; profile?: Partial<V10Profile>; confidence?: { p_reject?: number; p_intent?: number };
  expect?: { status?: string; motor?: boolean; heat?: boolean; suppressed?: string[]; [k: string]: unknown };
  expect_trace_empty?: boolean;
}

function build(c: Case): V10Command {
  if (c.raw) return clone(c.raw) as V10Command;
  const cmd = normaliseCommand({ ...clone(DEFAULTS), ...clone(c.cmd!) });
  return { ...cmd, ...clone(c.override ?? {}) };
}

const gateCases = cases.gate as Case[];
const goldenGate = new Map(golden.gate.map((g) => [g.id, g]));
const defaultGate = new V10SafetyGate();
const evaluate = (c: Case) => (c.profile ? new V10SafetyGate(c.profile) : defaultGate)
  .evaluate(c.text, build(c), c.state ?? null, c.confidence ?? null);

describe("v10 gate acceptance scenarios (test_v10_gate.py)", () => {
  const groups = new Map<string, Case[]>();
  for (const c of gateCases) if (c.group !== "extra") groups.set(c.group, [...(groups.get(c.group) ?? []), c]);
  it("covers all 17 gate scenario tests", () => expect(groups.size).toBe(17));
  for (const [group, list] of groups) {
    it(group, () => {
      for (const c of list) {
        const d = evaluate(c);
        const e = c.expect ?? {};
        const ctx = `${c.id}: ${c.text} -> ${d.reasons.join(" | ")}`;
        if (e.status !== undefined) expect(d.status, ctx).toBe(e.status);
        if (e.motor !== undefined) expect(d.can_actuate_motor, ctx).toBe(e.motor);
        if (e.heat !== undefined) expect(d.can_heat_water, ctx).toBe(e.heat);
        for (const f of e.suppressed ?? []) expect(Object.keys(d.suppressed_fields), ctx).toContain(f);
      }
    });
  }
});

describe("v10 rules scenarios (RuleTests in test_v10_gate.py)", () => {
  const ra = cases.rules_allowed as Record<string, number[] | string>;
  const allowed = Object.fromEntries(Object.entries(ra).map(([k, v]) => [k, new Set<V10Value>(v === "ALL" ? [...PROGRAMS] : v as number[])]));
  const rules = new V10Rules(allowed, ["R1", "R2"], defaultGate);
  for (const c of (cases.rules as Case[]).filter((x) => x.group !== "extra")) {
    it(`${c.group} (${c.id})`, () => {
      const [out, trace] = rules.apply(c.text, build(c));
      for (const [k, v] of Object.entries(c.expect ?? {})) expect((out as V10Command)[k]).toEqual(v);
      if (c.expect_trace_empty) expect(trace).toEqual([]);
    });
  }
  it("matches Python rule output and trace exactly (golden)", () => {
    const goldenRules = new Map(golden.rules.map((g) => [g.id, g]));
    for (const c of cases.rules as Case[]) {
      const g = goldenRules.get(c.id)!;
      const cmd = build(c);
      expect(cmd, c.id).toEqual(g.command);
      const [out, trace] = rules.apply(c.text, cmd);
      expect(out, c.id).toEqual(g.output);
      expect(trace, c.id).toEqual(g.trace);
    }
  });
});

describe("v10 gate golden parity with Python", () => {
  it("has a golden entry for every case", () => {
    expect(golden.gate.length).toBe(gateCases.length);
    expect(gateCases.length).toBeGreaterThanOrEqual(95);
  });
  for (const c of gateCases) {
    it(`${c.id}: ${c.text}`, () => {
      const g = goldenGate.get(c.id)!;
      expect(build(c), "normalised command").toEqual(g.command);
      expect(evaluate(c)).toEqual(g.decision);
    });
  }
});

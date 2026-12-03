// Device defaults: TypeScript port of experiment_v10_1_bert_mini/v10_defaults.py (apply_device_defaults), with golden
// parity (src/test/v10-defaults-parity.test.ts, fixture from tools/generate_v10_defaults.py in the embedded core).
//
// Runs after the safety gate and fills only the settings the user did not mention, for an accepted cycle start:
// no programme -> default_programme; per-programme values from device_defaults.json (a copy of
// device_defaults_v10.json, PLACEHOLDER values to verify with Havells); a set field is never changed; a restricted
// field is never defaulted; a default never heats (warm -> COLD unless the gate authorised heating); values outside
// the machine profile are skipped. Defaulted fields get the source "DEFAULT".

import table from "./device_defaults.json";
import type { V10Decision, V10Profile } from "./gate";
import { clone, type V10Command, type V10Value } from "./schema";

export interface V10DeviceDefaults {
  name: string;
  default_programme: string;
  fields: string[];
  fallback: Record<string, string | number>;
  no_defaults: string[];
  programmes: Record<string, Record<string, string | number>>;
}

export const DEVICE_DEFAULTS = table as unknown as V10DeviceDefaults;

export interface V10DecisionWithDefaults extends V10Decision {
  device_command: V10Command | null;
  defaulted_fields: Record<string, V10Value>;
}

const START_INTENTS = ["START_CYCLE", "START_NEW_CYCLE"];
const DEFAULT_FIELDS = ["temperature", "spin_speed", "water_level", "wash_duration", "rinse_count"];
const CONSTRAINT_FIELD: Record<string, string> = {
  temperature: "temperature_constraint", spin_speed: "spin_speed_constraint", water_level: "water_level_constraint" };
const SOURCE_FIELD: Record<string, string> = {
  program_concept: "program_source", temperature: "temperature_source", spin_speed: "spin_speed_source",
  water_level: "water_level_source", wash_duration: "wash_duration_source" };
const DEFAULT_SOURCE = "DEFAULT";

function inProfile(field: string, v: string | number, p: V10Profile): boolean {
  if (field === "temperature") return p.temperatures.includes(v);
  if (field === "spin_speed") return p.spin_speeds.includes(v);
  if (field === "wash_duration") {
    const limit = p.max_minutes?.["wash_duration"];
    return limit == null || (v as number) <= limit;
  }
  return true;
}

export function applyDeviceDefaults(decision: V10Decision, profile: V10Profile,
                                    defaults: V10DeviceDefaults = DEVICE_DEFAULTS): V10DecisionWithDefaults {
  const d: V10DecisionWithDefaults = { ...clone(decision), device_command: null, defaulted_fields: {} };
  const cmd = d.dispatched_command as Record<string, V10Value>;
  if (!(d.status === "ACCEPTED" && d.action === "EXECUTE_CYCLE" && d.can_actuate_motor
        && START_INTENTS.includes(cmd?.["intent"] as string))) return d;
  const dev = clone(cmd) as V10Command;
  const filled: Record<string, V10Value> = {};
  let prog = dev["program_concept"] as string | null;
  if (prog == null) {
    prog = defaults.default_programme;
    if (!profile.programmes?.length || profile.programmes.includes(prog)) {
      dev["program_concept"] = prog;
      dev["program_source"] = DEFAULT_SOURCE;
      filled["program_concept"] = prog;
    } else {
      prog = null;
    }
  }
  const entry = prog == null || defaults.no_defaults.includes(prog) ? {}
    : (defaults.programmes[prog] ?? defaults.fallback);
  let keptCold = false;
  for (const f of DEFAULT_FIELDS) {
    if (!(f in entry) || dev[f] != null) continue;
    if (CONSTRAINT_FIELD[f] && dev[CONSTRAINT_FIELD[f]!] != null) continue;
    let v = (entry as Record<string, string | number>)[f]!;
    let cold = false;
    if (f === "temperature" && v !== "COLD" && v !== 20 && !d.can_heat_water) { v = "COLD"; cold = true; }
    if (!inProfile(f, v, profile)) continue;
    keptCold ||= cold;
    dev[f] = v;
    if (SOURCE_FIELD[f]) dev[SOURCE_FIELD[f]!] = DEFAULT_SOURCE;
    filled[f] = v;
  }
  d.device_command = dev;
  d.defaulted_fields = filled;
  const parts = Object.entries(filled).map(([k, v]) => `${k}=${v}`);
  if (parts.length) d.reasons.push(`Device defaults filled: ${parts.join(", ")}.`);
  if (keptCold) d.reasons.push("Programme default would heat; kept COLD because no heat was requested.");
  return d;
}

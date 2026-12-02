// Schema-10 (v10) washer command: 40 canonical fields + the separate {"reject": true} output.
//
// TypeScript port of the v10 command contract (command_contract_v10 -> v8 -> v7 -> v6 validators) and of
// `normalise_command` / `canonical` from experiment_v10_1_bert_mini/v10_schema.py. Only the contract's vocabulary
// (field names, allowed values, programme/option IDs) is ported here; no dataset rows.
//
// Validation error messages match the Python ValueError text exactly: the safety gate quotes them in its reasons
// and the golden-parity test compares reasons verbatim.

export type V10Value = string | number | boolean | null | string[] | Record<string, string>;
export const FIELD_NAMES = [
  "intent", "program_concept", "program_source", "load_type", "load_type_source", "soil_level", "soil_level_source",
  "stain_type", "stain_type_source", "temperature", "temperature_source", "temperature_constraint", "spin_speed",
  "spin_speed_source", "spin_speed_constraint", "water_level", "water_level_source", "water_level_constraint",
  "wash_duration", "wash_duration_source", "soak", "soak_source", "soak_duration", "rinse_count", "dry", "dry_source",
  "dry_duration", "options", "disabled_options", "constraints", "spin_duration", "spin_duration_source",
  "delay_duration", "delay_duration_source", "dry_mode", "dry_mode_source", "heater_mode", "heater_mode_source",
  "custom_wash_mode", "custom_wash_mode_source",
] as const;
/** The 40-field command (named keys for dot access; indexable for generic field loops). */
export type V10Command = Record<string, V10Value> & { [K in (typeof FIELD_NAMES)[number]]: V10Value };
export type V10Output = V10Command | { reject: true };

export const SCHEMA_VERSION = 10;

// Programme vocabulary (61 IDs) and named options (20 IDs), in contract order.
export const PROGRAMS = [
  "MY_CYCLE", "COTTON", "SYNTHETIC", "MIXED", "BABY_CARE", "SPORTS", "JEANS",
  "QUICK_45_15", "STEAM_TREAT", "ECO_40_60", "TWENTY_C", "WOOL", "SPIN",
  "DRUM_CLEAN", "BED_LINEN", "SWIFT_15", "RINSE_SPIN", "SELF_CLEAN",
  "INTENSIVE", "NORMAL", "ECO_WASH", "STAIN_WASH", "ANTI_BACTERIAL",
  "QUICK", "DELICATE", "TUB_CLEAN", "DOWNLOADED", "FAVOURITE", "WHITES",
  "ACTIVE_PRO", "REGULAR", "POWER", "STAIN_REMOVER", "WHITE_CLOTHS",
  "ENERGY_SAVER", "WRINKLE_FREE", "AQUA_SAVER", "DRUM_HYGIENE", "HEAVY",
  "POWER_SAVER", "WATER_SAVER", "SWIFT_WASH", "SOFT_WASH", "SMART_SELECT",
  "SYNTHETIC_SARI", "COTTON_30", "AIR_DRY_SPIN", "GENTLE", "BABY_WEAR",
  "STRONG_WASH", "INTENSE", "ULTRA_PLUS", "STRONG", "STRONGEST", "WARM_MIX",
  "HOT_WASH", "STAIN_FREE", "GERM_FREE", "RINSE", "DRAIN", "DRY",
] as const;

export const OPTIONS = [
  "STEAM", "EXTRA_RINSE", "PREWASH", "STAIN_REMOVAL", "SOAK", "DRUM_CLEAN",
  "CHILD_LOCK", "STEAM_HYGIENE", "INTELLI_STEAM", "AUTO_DOSE",
  "STAIN_MASTER", "BOOST_WASH", "INSTA_WASH", "SHOWER_RINSE",
  "SPECIAL_DETERGENT_MIX", "WATER_SHOWER_360", "SELF_STERILIZATION_90",
  "AQUA_SAVE_WASH", "ANTI_TANGLE", "ACTIVE_SOAK",
] as const;

export const INTENTS = [
  "START_CYCLE", "SELECT_PROGRAM", "SET_TEMPERATURE", "SET_SPIN_SPEED",
  "SET_WATER_LEVEL", "SET_WASH_DURATION", "SET_SOAK", "SET_RINSE", "SET_DRY",
  "ENABLE_OPTION", "DISABLE_OPTION", "RESUME", "STOP", "CANCEL",
  "QUERY_STATUS", "QUERY_REMAINING_TIME", "QUERY_PROGRAM",
  "REQUEST_RELOAD", "SAVE_FAVOURITE", "SET_DELAY", "SET_SPIN_DURATION",
  "SET_HEATER_MODE", "SET_CUSTOM_WASH_MODE", "START_NEW_CYCLE",
] as const;

// v8 validates with its own intent list (v10 maps START_NEW_CYCLE -> START_CYCLE before delegating).
const V8_INTENTS = [
  "START_CYCLE", "SELECT_PROGRAM", "SET_TEMPERATURE", "SET_SPIN_SPEED",
  "SET_WATER_LEVEL", "SET_WASH_DURATION", "SET_SOAK", "SET_RINSE", "SET_DRY",
  "ENABLE_OPTION", "DISABLE_OPTION", "PAUSE", "RESUME", "STOP", "CANCEL",
  "QUERY_STATUS", "QUERY_REMAINING_TIME", "QUERY_PROGRAM", "POWER_ON",
  "POWER_OFF", "REQUEST_RELOAD", "SAVE_FAVOURITE", "SET_DELAY", "SET_SPIN_DURATION",
  "SET_HEATER_MODE", "SET_CUSTOM_WASH_MODE",
];

export const DEFAULTS: V10Command = {
  intent: null, program_concept: null, program_source: "UNSPECIFIED",
  load_type: null, load_type_source: "UNSPECIFIED", soil_level: null, soil_level_source: "UNSPECIFIED",
  stain_type: null, stain_type_source: "UNSPECIFIED", temperature: null, temperature_source: "UNSPECIFIED",
  temperature_constraint: null, spin_speed: null, spin_speed_source: "UNSPECIFIED", spin_speed_constraint: null,
  water_level: null, water_level_source: "UNSPECIFIED", water_level_constraint: null,
  wash_duration: null, wash_duration_source: "UNSPECIFIED", soak: null, soak_source: "UNSPECIFIED",
  soak_duration: null, rinse_count: null, dry: null, dry_source: "UNSPECIFIED", dry_duration: null,
  options: [], disabled_options: [], constraints: {},
  spin_duration: null, spin_duration_source: "UNSPECIFIED",
  delay_duration: null, delay_duration_source: "UNSPECIFIED",
  dry_mode: null, dry_mode_source: "UNSPECIFIED",
  heater_mode: null, heater_mode_source: "UNSPECIFIED",
  custom_wash_mode: null, custom_wash_mode_source: "UNSPECIFIED",
};
export const FIELDS: string[] = [...FIELD_NAMES];

export const SOURCES: Record<string, string> = {
  program_concept: "program_source", load_type: "load_type_source", soil_level: "soil_level_source",
  stain_type: "stain_type_source", temperature: "temperature_source", spin_speed: "spin_speed_source",
  water_level: "water_level_source", wash_duration: "wash_duration_source", soak: "soak_source", dry: "dry_source",
  spin_duration: "spin_duration_source", delay_duration: "delay_duration_source", dry_mode: "dry_mode_source",
  heater_mode: "heater_mode_source", custom_wash_mode: "custom_wash_mode_source",
};

// Python dict order matters: the first failing field decides the error message.
const ALLOWED: [string, readonly (string | number | boolean | null)[]][] = [
  ["intent", V8_INTENTS],
  ["program_concept", [null, ...PROGRAMS]],
  ["load_type", [null, "COTTON", "SYNTHETIC", "DELICATE", "WOOL", "JEANS", "MIXED", "BABY_CLOTHES"]],
  ["soil_level", [null, "LIGHT", "NORMAL", "HEAVY"]],
  ["stain_type", [null, "OIL", "FOOD", "DIRT", "SWEAT"]],
  ["temperature", [null, "COLD", "WARM", "HOT", 20, 30, 40, 60, 90]],
  ["temperature_constraint", [null, "NOT_HOT", "NOT_COLD"]],
  ["spin_speed", [null, "LOW", "MEDIUM", "HIGH", 0, 400, 600, 800, 1000, 1200, 1400, 1500]],
  ["spin_speed_constraint", [null, "NOT_HIGH", "NOT_LOW"]],
  ["water_level", [null, "LOW", "MEDIUM", "HIGH", "AUTO"]],
  ["water_level_constraint", [null]],
  ["soak", [null, true, false]],
  ["dry", [null, true, false]],
  ["rinse_count", [null, 1, 2, 3]],
  ["dry_mode", [null, "AIR_DRY_SPIN", "SWIFT_DRY", "VENTED_DRY"]],
  ["heater_mode", [null, "STEAM", "GERM_FREE", "HOT", "WARM"]],
  ["custom_wash_mode", [null, "MAX_DRY", "EXTRA", "MEDIUM", "GENTLE"]],
];

export const CONTROL_ONLY = ["STOP", "RESUME", "CANCEL"];
const CONSTRAINT_KEYS = ["cleaning_priority", "fabric_care_priority", "time_priority"];

// ── small Python-compat helpers ─────────────────────────────────────────────
export const isInt = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v);
export const isPlainObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

/** Python repr() of the values that appear in contract/gate messages. */
export function pyRepr(v: unknown): string {
  if (v === null || v === undefined) return "None";
  if (v === true) return "True";
  if (v === false) return "False";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : String(v);
  if (typeof v === "string") return v.includes("'") && !v.includes('"') ? `"${v}"` : `'${v.replace(/\\/g, "\\\\").replace(/'/g, "\\'")}'`;
  if (Array.isArray(v)) return `[${v.map(pyRepr).join(", ")}]`;
  if (isPlainObject(v)) return `{${Object.entries(v).map(([k, x]) => `${pyRepr(k)}: ${pyRepr(x)}`).join(", ")}}`;
  return String(v);
}

/** Python str() (f-string interpolation) of a value. */
export function pyStr(v: unknown): string {
  return typeof v === "string" ? v : pyRepr(v);
}

/** Python == for JSON-like values (bool and int are distinct here, as the contract checks types first). */
export function deepEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((x, i) => deepEqual(x, b[i]));
  if (isPlainObject(a) && isPlainObject(b)) {
    const ka = Object.keys(a), kb = Object.keys(b);
    return ka.length === kb.length && ka.every((k) => k in b && deepEqual(a[k], b[k]));
  }
  return false;
}

export function clone<T>(v: T): T {
  return v === undefined ? v : JSON.parse(JSON.stringify(v));
}

function sameTypeEqual(v: unknown, allowed: string | number | boolean | null): boolean {
  if (allowed === null) return v === null;
  if (typeof allowed === "number") return isInt(v) && v === allowed;
  return typeof v === typeof allowed && v === allowed;
}

export class ContractError extends Error {}

function validateV8(command: Record<string, unknown>): void {
  const keys = Object.keys(command);
  if (keys.length !== FIELDS.length || !FIELDS.every((f) => f in command)) {
    throw new ContractError("Expected exactly 40 canonical v8 fields");
  }
  for (const [field, allowed] of ALLOWED) {
    if (!allowed.some((a) => sameTypeEqual(command[field], a))) {
      throw new ContractError(`Invalid ${field}: ${pyRepr(command[field])}`);
    }
  }
  for (const [field, source] of Object.entries(SOURCES)) {
    if (!["USER", "INFERRED", "UNSPECIFIED"].includes(command[source] as string)) throw new ContractError(`Invalid ${source}`);
    if ((command[field] === null) !== (command[source] === "UNSPECIFIED")) throw new ContractError(`Inconsistent ${field}/${source}`);
  }
  for (const field of ["wash_duration", "soak_duration", "dry_duration", "spin_duration", "delay_duration"]) {
    const value = command[field];
    if (value !== null && (!isInt(value) || !(0 < value && value <= 1440))) {
      throw new ContractError(`Invalid ${field}; minutes must be 1..1440 under this representation`);
    }
  }
  for (const state of ["soak", "dry"]) {
    if (command[state + "_duration"] !== null && command[state] !== true) {
      throw new ContractError(`${state} duration without enabled ${state}`);
    }
  }
  if (command["dry_mode"] !== null && command["dry"] !== true) throw new ContractError("Dry mode requires an explicit drying request");
  for (const field of ["options", "disabled_options"]) {
    const value = command[field];
    if (!Array.isArray(value) || value.some((x) => typeof x !== "string") || value.length !== new Set(value).size ||
        value.some((x) => !(OPTIONS as readonly string[]).includes(x))) {
      throw new ContractError(`Invalid ${field}`);
    }
  }
  const dis = new Set(command["disabled_options"] as string[]);
  if ((command["options"] as string[]).some((o) => dis.has(o))) throw new ContractError("Same function enabled and disabled");
  const cons = command["constraints"];
  if (!isPlainObject(cons) || Object.entries(cons).some(([k, v]) => !CONSTRAINT_KEYS.includes(k) || v !== "HIGH")) {
    throw new ContractError("Invalid constraints");
  }
  for (const field of ["temperature", "spin_speed"]) {
    if (command[field] !== null && command[field + "_constraint"] !== null) {
      throw new ContractError(`${field} has a value and a negative constraint`);
    }
  }
  if (["POWER_ON", "POWER_OFF", "REQUEST_RELOAD"].includes(command["intent"] as string) &&
      FIELDS.some((f) => f !== "intent" && !deepEqual(command[f], DEFAULTS[f]))) {
    throw new ContractError("Power/reload goals cannot carry extra wash operations");
  }
  if (command["intent"] === "SET_DELAY" && command["delay_duration"] === null) throw new ContractError("SET_DELAY requires a duration");
  if (command["intent"] === "SET_SPIN_DURATION" && command["spin_duration"] === null) throw new ContractError("SET_SPIN_DURATION requires a duration");
  for (const [intent, field] of [["SET_HEATER_MODE", "heater_mode"], ["SET_CUSTOM_WASH_MODE", "custom_wash_mode"]] as const) {
    if (command["intent"] === intent && command[field] === null) throw new ContractError(intent + " requires its mode");
  }
}

export function validateCommand(command: unknown): void {
  if (!isPlainObject(command) || !(INTENTS as readonly string[]).includes(command["intent"] as string)) {
    throw new ContractError("Unsupported schema-10 intent");
  }
  const proxy = clone(command);
  if (proxy["intent"] === "START_NEW_CYCLE") proxy["intent"] = "START_CYCLE";
  validateV8(proxy);
  if (CONTROL_ONLY.includes(command["intent"] as string) &&
      Object.entries(DEFAULTS).some(([k, d]) => k !== "intent" && !deepEqual(command[k], d))) {
    throw new ContractError("A pure cycle control cannot carry extra wash settings");
  }
}

export function isReject(o: unknown): o is { reject: true } {
  return isPlainObject(o) && o["reject"] === true;
}

export function validateOutput(command: unknown): void {
  if (isPlainObject(command) && Object.keys(command).length === 1 && "reject" in command && command["reject"] === true) return;
  validateCommand(command);
}

/** Deterministic consistency rules (v10_schema.normalise_command): sources follow their values, durations imply
 * their stage, pure controls carry no settings, an option cannot be both enabled and disabled. */
export function normaliseCommand(input: V10Command): V10Command {
  let cmd = clone(input);
  for (const [field, src] of Object.entries(SOURCES)) {
    if (cmd[field] === null || cmd[field] === undefined) cmd[src] = "UNSPECIFIED";
    else if (cmd[src] === null || cmd[src] === undefined || cmd[src] === "UNSPECIFIED") cmd[src] = "USER";
  }
  for (const stage of ["soak", "dry"]) {
    const dur = cmd[stage + "_duration"];
    if (dur !== null && dur !== undefined && cmd[stage] !== true) {
      cmd[stage] = true;
      const s = cmd[stage + "_source"];
      if (s === null || s === undefined || s === "UNSPECIFIED") cmd[stage + "_source"] = "USER";
    }
  }
  if (CONTROL_ONLY.includes(cmd.intent as string)) cmd = { ...clone(DEFAULTS), intent: cmd.intent };
  const opts = new Set((cmd.options as string[] | undefined) ?? []);
  const dis = (cmd.disabled_options as string[] | undefined) ?? [];
  if (dis.some((x) => opts.has(x))) cmd.disabled_options = dis.filter((x) => !opts.has(x));
  return cmd;
}

/** Build a normalised command from the defaults plus the given fields (the tests' `cmd()` helper). */
export function makeCommand(intent: string, fields: Record<string, V10Value> = {}): V10Command {
  return normaliseCommand({ ...clone(DEFAULTS), ...clone(fields), intent });
}

/** Order-insensitive comparable form (option lists are sets). */
export function canonical(o: V10Output): V10Output {
  if (isReject(o)) return { reject: true };
  const c = { ...(o as V10Command) };
  for (const k of ["options", "disabled_options"]) c[k] = [...((c[k] as string[] | null) ?? [])].sort();
  c.constraints = Object.fromEntries(Object.entries((c.constraints as Record<string, string> | null) ?? {}).sort());
  return c;
}

/** Fields that differ from the defaults (what the UI shows). Source fields are folded into their value. */
export function nonDefaultFields(cmd: V10Command): { field: string; value: V10Value; source?: string }[] {
  const srcFields = new Set(Object.values(SOURCES));
  const out: { field: string; value: V10Value; source?: string }[] = [];
  for (const f of FIELDS) {
    if (f === "intent" || srcFields.has(f)) continue;
    if (deepEqual(cmd[f], DEFAULTS[f])) continue;
    const src = SOURCES[f];
    out.push({ field: f, value: cmd[f] ?? null, ...(src ? { source: String(cmd[src]) } : {}) });
  }
  return out;
}

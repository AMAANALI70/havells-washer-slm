// Schema-10 result panel: decoded 40-field command, REJECT, gate status/action, motor/heater, suppressed fields.
import { Fragment, type ReactNode } from "react";
import { ChevronRight, Flame, Ban, Fan } from "lucide-react";
import { cn } from "@/lib/utils";
import type { V10Result } from "@/lib/washer/v10/runtime";
import { isReject, nonDefaultFields, pyRepr, type V10Command, type V10Value } from "@/lib/washer/v10/schema";
import type { WasherSettings, Program } from "@/lib/washer/schema";
import { DEFAULT_SETTINGS } from "@/lib/washer/schema";

// One-click demo sentences (outcomes with V10.5, verified in the browser, are listed in DEMO.md).
export const V10_DEMOS: { label: string; text: string }[] = [
  { label: "Start · °C + rpm", text: "Wash my cotton clothes at 40°C with 1200 rpm spin" },
  { label: "Cold quick wash", text: "Start a quick wash in cold water" },
  { label: "Select only", text: "Just select the wool programme and leave it ready" },
  { label: "Pause", text: "Pause the wash" },
  { label: "Resume", text: "Resume the paused wash" },
  { label: "Out of scope", text: "Turn on the living room lights" },
  { label: "Negated value", text: "Wash my clothes on delicate without high spin" },
  { label: "Negated °C", text: "Start normal wash, but do not use 60°C" },
  { label: "Unsupported value", text: "Spin at 700 rpm" },
  { label: "Two programmes", text: "Run heavy duty wash or maybe normal wash" },
  { label: "Start + stop", text: "Start a wool wash and then stop it" },
  { label: "Question", text: "Should I run wool for the rug?" },
  { label: "Polite request", text: "Can you run the wool programme?" },
];

export const V10_STATES = ["", "IDLE", "RUNNING", "PAUSED"] as const;

const LABEL: Record<string, string> = {
  program_concept: "Programme", load_type: "Load", soil_level: "Soil", stain_type: "Stain",
  temperature: "Temperature", temperature_constraint: "Temperature restriction", spin_speed: "Spin speed",
  spin_speed_constraint: "Spin restriction", water_level: "Water level", water_level_constraint: "Water restriction",
  wash_duration: "Wash time", soak: "Soak", soak_duration: "Soak time", rinse_count: "Rinses", dry: "Dry",
  dry_duration: "Dry time", options: "Enable", disabled_options: "Disable", constraints: "Priorities",
  spin_duration: "Spin time", delay_duration: "Delay", dry_mode: "Dry mode", heater_mode: "Heater mode",
  custom_wash_mode: "Custom mode",
};
const MINUTES = new Set(["wash_duration", "soak_duration", "dry_duration", "spin_duration", "delay_duration"]);

function fmtValue(field: string, v: V10Value): string {
  if (v === null) return "—";
  if (field === "temperature" && typeof v === "number") return `${v} °C`;
  if (field === "spin_speed" && typeof v === "number") return v === 0 ? "no spin" : `${v} rpm`;
  if (MINUTES.has(field) && typeof v === "number") return `${v} min`;
  if (typeof v === "boolean") return v ? "on" : "off";
  if (Array.isArray(v)) return v.join(", ");
  if (typeof v === "object") return Object.keys(v).map((k) => k.replace(/_priority$/, "")).join(", ");
  return String(v);
}

const STATUS_STYLE: Record<string, string> = {
  ACCEPTED: "bg-success/15 text-success border-success/30",
  HELD_FOR_CLARIFICATION: "bg-warning/15 text-warning border-warning/40",
  REJECTED: "bg-destructive/10 text-destructive border-destructive/30",
};
const STATUS_TEXT: Record<string, string> = {
  ACCEPTED: "Accepted", HELD_FOR_CLARIFICATION: "Held for clarification", REJECTED: "Rejected",
};

/** Map a dispatched v10 command to the 3D preview settings (visual only). */
export function v10ToSettings(cmd: Partial<V10Command>): WasherSettings {
  const p = String(cmd.program_concept ?? cmd.load_type ?? "").toLowerCase();
  const prog: Program = p.includes("cotton") ? "cotton" : p.includes("synth") ? "synthetics" : p.includes("wool") ? "wool"
    : p.includes("delicate") || p.includes("gentle") ? "delicates" : p.includes("quick") || p.includes("swift") ? "quick"
    : p.includes("eco") ? "eco" : "mixed";
  const t = cmd.temperature;
  const temperature = typeof t === "number" ? t : t === "COLD" ? 0 : t === "WARM" ? 40 : t === "HOT" ? 60 : DEFAULT_SETTINGS.temperature;
  const s = cmd.spin_speed;
  const spin = typeof s === "number" ? Math.min(s, 1400) : s === "LOW" ? 400 : s === "MEDIUM" ? 800 : s === "HIGH" ? 1200 : DEFAULT_SETTINGS.spin;
  const opts = (cmd.options as string[] | undefined) ?? [];
  return {
    program: prog, temperature, spin,
    intensity: cmd.soil_level === "HEAVY" ? "intensive" : cmd.soil_level === "LIGHT" ? "gentle" : "normal",
    prewash: opts.includes("PREWASH"), extraRinse: opts.includes("EXTRA_RINSE"),
  };
}

function Flag({ on, icon, onText, offText }: { on: boolean; icon: ReactNode; onText: string; offText: string }) {
  return (
    <span className={cn("inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[12px] font-medium",
      on ? "border-success/30 bg-success/15 text-success" : "border-border bg-muted text-muted-foreground")}>
      {icon}{on ? onText : offText}
    </span>
  );
}

export function V10ResultView({ r, deviceState }: { r: V10Result; deviceState: string }) {
  const d = r.decision;
  const reject = isReject(r.command);
  const cmd = reject ? null : (r.command as V10Command);
  const fields = cmd ? nonDefaultFields(cmd) : [];
  const suppressed = Object.entries(d.suppressed_fields);
  const dispatched = d.dispatched_command as V10Command;
  const restrictionsAdded = cmd ? ["temperature_constraint", "spin_speed_constraint"].filter(
    (k) => dispatched?.[k] != null && cmd[k] == null) : [];
  return (
    <div className="space-y-4">
      {/* Gate verdict */}
      <div className={cn("rounded-2xl border p-4", STATUS_STYLE[d.status])}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-[16px] font-semibold tracking-tight">{STATUS_TEXT[d.status] ?? d.status}</span>
          <span className="rounded-md bg-background/70 px-2 py-0.5 font-mono text-[12px] text-foreground">{d.action}</span>
        </div>
        <div className="mt-3 flex flex-wrap gap-2">
          <Flag on={d.can_actuate_motor} icon={<Fan className="size-3.5" />} onText="Motor: may run" offText="Motor: blocked" />
          <Flag on={d.can_heat_water} icon={<Flame className="size-3.5" />} onText="Heater: may heat" offText="Heater: off" />
          {deviceState && <span className="inline-flex items-center rounded-lg border bg-background/70 px-2.5 py-1 text-[12px] text-foreground">Machine state: {deviceState}</span>}
        </div>
        <ul className="mt-3 space-y-1 text-[12.5px] text-foreground">
          {d.reasons.map((x, i) => <li key={i} className="flex gap-2"><span className="mt-[7px] size-1 shrink-0 rounded-full bg-current opacity-60" />{x}</li>)}
        </ul>
        {d.unresolved.length > 0 && (
          <p className="mt-2 font-mono text-[11.5px] text-foreground/80">unresolved: {d.unresolved.join(", ")}</p>
        )}
      </div>

      {/* Model output */}
      <div>
        <h3 className="mb-2 flex items-baseline justify-between text-[13px] font-medium">
          <span>Model output · schema 10</span>
          <span className="font-mono text-[11px] font-normal text-muted-foreground">
            {reject ? "REJECT" : String(cmd!.intent)} · p={(r.decoded.pIntent * 100).toFixed(1)}%
          </span>
        </h3>
        {reject ? (
          <div className="flex items-center gap-3 rounded-xl border border-destructive/30 bg-destructive/5 px-4 py-3">
            <Ban className="size-5 shrink-0 text-destructive" />
            <div>
              <p className="text-[14px] font-semibold text-destructive">REJECT</p>
              <p className="text-[12px] text-muted-foreground">The model classed this request as outside what a washing machine does. Output: <code className="font-mono">{'{"reject": true}'}</code></p>
            </div>
          </div>
        ) : (
          <div className="overflow-hidden rounded-xl border">
            <div className="flex items-center justify-between bg-secondary px-3 py-2 text-[13px]">
              <span className="text-muted-foreground">Intent</span>
              <span className="font-mono font-medium">{String(cmd!.intent)}</span>
            </div>
            {fields.length === 0 ? (
              <p className="px-3 py-2 text-[12px] text-muted-foreground">No other fields set (all 39 others at their defaults).</p>
            ) : (
              <dl className="divide-y">
                {fields.map(({ field, value, source }) => {
                  const sup = field in d.suppressed_fields;
                  return (
                    <div key={field} className="flex items-center justify-between gap-3 px-3 py-2 text-[13px]">
                      <dt className="text-muted-foreground">{LABEL[field] ?? field} <span className="font-mono text-[10.5px] opacity-60">{field}</span></dt>
                      <dd className="flex items-center gap-2 text-right">
                        <span className={cn("font-medium", sup && "text-muted-foreground line-through")}>{fmtValue(field, value)}</span>
                        {source && source !== "USER" && <span className="rounded bg-muted px-1 text-[10.5px] text-muted-foreground">{source.toLowerCase()}</span>}
                        {sup && <span className="rounded bg-warning/15 px-1 text-[10.5px] font-medium text-warning">suppressed</span>}
                      </dd>
                    </div>
                  );
                })}
              </dl>
            )}
          </div>
        )}
      </div>

      {(suppressed.length > 0 || restrictionsAdded.length > 0) && (
        <div className="rounded-xl border border-warning/40 bg-warning/5 p-3 text-[12.5px]">
          <p className="mb-1 font-medium">Gate corrections</p>
          <ul className="space-y-0.5">
            {suppressed.map(([k, v]) => <li key={k}><span className="font-mono">{k}</span> = {pyRepr(v)} suppressed (not dispatched)</li>)}
            {restrictionsAdded.map((k) => <li key={k}><span className="font-mono">{k}</span> → {String(dispatched[k])} (kept as a restriction)</li>)}
          </ul>
        </div>
      )}

      {Object.keys(d.defaulted_fields ?? {}).length > 0 && (
        <div className="rounded-xl border p-3 text-[12.5px]">
          <p className="mb-1 font-medium">Device defaults filled (not mentioned by the user)</p>
          <ul className="space-y-0.5">
            {Object.entries(d.defaulted_fields).map(([k, v]) => (
              <li key={k}>{LABEL[k] ?? k} <span className="font-mono text-[10.5px] opacity-60">{k}</span> = <span className="font-medium">{fmtValue(k, v)}</span></li>
            ))}
          </ul>
          <p className="mt-1 text-[11px] text-muted-foreground">Placeholder table; a default never turns the heater on.</p>
        </div>
      )}

      <div className="space-y-1 text-[12px]">
        {!reject && <Expand title="Full 40-field command (model, after normalise)"><pre className="font-mono">{JSON.stringify(cmd, null, 2)}</pre></Expand>}
        <Expand title="Dispatched to the controller (after the gate)"><pre className="font-mono">{JSON.stringify(d.dispatched_command, null, 2)}</pre></Expand>
        {d.device_command && <Expand title="Sent to the washer (after device defaults)"><pre className="font-mono">{JSON.stringify(d.device_command, null, 2)}</pre></Expand>}
        <Expand title="Intent probabilities (top 5)">
          <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-0.5 font-mono">
            {r.decoded.intentTop.slice(0, 5).map((x) => <Fragment key={x.label}><dt>{x.label}</dt><dd className="text-right">{(x.p * 100).toFixed(2)}%</dd></Fragment>)}
          </dl>
        </Expand>
        <Expand title="WordPiece tokens"><p className="font-mono leading-relaxed">{r.tokens.join(" ")}</p></Expand>
        <Expand title="Diagnostics">
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 font-mono">
            <dt className="text-muted-foreground">model</dt><dd>{r.model.name}{r.model.epoch != null ? ` (epoch ${r.model.epoch})` : ""}</dd>
            <dt className="text-muted-foreground">heads</dt><dd>{Object.keys(r.model.spec.scalar_vocab).length} scalar + {Object.keys(r.model.spec.multilabel_vocab).length} multi-label</dd>
            <dt className="text-muted-foreground">inference</dt><dd>{r.latencyMs.toFixed(1)} ms · ONNX Runtime Web (WASM)</dd>
            <dt className="text-muted-foreground">gate</dt><dd>{r.gateMs.toFixed(2)} ms</dd>
            <dt className="text-muted-foreground">tokens</dt><dd>{r.tokenIds.length} / {r.model.maxLen}</dd>
          </dl>
        </Expand>
      </div>
    </div>
  );
}

function Expand({ title, children }: { title: string; children: ReactNode }) {
  return (
    <details className="group rounded-lg">
      <summary className="flex cursor-pointer list-none items-center gap-1 py-1 text-muted-foreground"><ChevronRight className="size-3 transition-transform group-open:rotate-90" />{title}</summary>
      <div className="mt-1 overflow-auto rounded-lg bg-muted p-3 text-[11px]">{children}</div>
    </details>
  );
}

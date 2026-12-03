/**
 * Schema-10 end-to-end (host-native Vitest, onnxruntime WASM in Node — not the browser):
 * metadata spec -> WordPiece tokenizer -> v10 ONNX -> decode -> normalise -> V10SafetyGate,
 * compared with the Python reference pipeline (tools/v10_model_golden.py: HF tokenizer + onnxruntime +
 * train_v10.decode + v10_gate). Skipped when the model file is not on this machine.
 *
 * If the ONNX file was replaced by a different V10.x checkpoint (its v10_model metadata differs from the golden),
 * only the model-independent checks run; regenerate the golden with `python tools/v10_model_golden.py`.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import golden from "./fixtures/v10_model_golden.json";
import { setVocab } from "@/lib/washer/tokenizer";
import { readOnnxMetadata } from "@/lib/washer/v10/onnx-meta";
import { parseV10Metadata, runV10, type V10ModelInfo } from "@/lib/washer/v10/runtime";
import { validateOutput } from "@/lib/washer/v10/schema";
import { V10SafetyGate } from "@/lib/washer/v10/gate";

const plainGate = new V10SafetyGate();

const EXPORT = path.resolve(__dirname, "../../../SLM/experiments/experiment_v10_1_bert_mini/export");
// deployment model V10.5; falls back to V10.4 (exact checks then skip unless the golden was made from it)
const MODEL = ["washer_bert_v10_5.onnx", "washer_bert_v10_4.onnx"].map((f) => path.join(EXPORT, f)).find((f) => fs.existsSync(f)) ?? "";
const VOCAB = path.resolve(__dirname, "../../public/tokenizer.json");
const have = MODEL !== "" && fs.existsSync(MODEL);

function nodeFile(p: string): File {
  const buf = fs.readFileSync(p);
  const file = new File([new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength)], path.basename(p));
  Object.defineProperty(file, "arrayBuffer", {
    value: () => Promise.resolve(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)),
  });
  // jsdom's Blob has no arrayBuffer(); the metadata reader only needs slice(a, b).arrayBuffer()
  Object.defineProperty(file, "slice", {
    value: (a: number, b: number) => ({ arrayBuffer: () => Promise.resolve(buf.buffer.slice(buf.byteOffset + a, buf.byteOffset + Math.min(b, buf.byteLength))) }),
  });
  return file;
}

describe.skipIf(!have)("v10 ONNX end-to-end parity with the Python pipeline", () => {
  let file: File;
  let info: V10ModelInfo;
  let sameModel = false;

  beforeAll(async () => {
    setVocab(JSON.parse(fs.readFileSync(VOCAB, "utf-8")).model.vocab);
    file = nodeFile(MODEL);
    info = parseV10Metadata(await readOnnxMetadata(file))!;
    const g = golden.model as { name?: string; epoch?: number; source?: string };
    sameModel = info.name === g.name && info.epoch === g.epoch && info.source === g.source;
  }, 120_000);

  it("reads the v10 spec from ONNX metadata", () => {
    expect(info).toBeTruthy();
    expect(info.maxLen).toBe(64);
    expect(Object.keys(info.spec.scalar_vocab)).toContain("intent");
    expect(info.spec.multilabel_vocab["options"]).toHaveLength(20);
    expect(info.outputOrder.length).toBe(Object.keys(info.spec.scalar_vocab).length + 3);
  });

  it("golden was produced from this checkpoint (else exact checks are skipped)", (ctx) => {
    if (!sameModel) ctx.skip();
    expect(sameModel).toBe(true);
  });

  for (const [i, g] of golden.cases.entries()) {
    it(`${i + 1}. ${g.text}`, async () => {
      // The golden holds the Python gate decision with the default profile; device defaults (device_command,
      // defaulted_fields) are checked by v10-defaults-parity.test.ts, so compare the gate part here.
      const r = await runV10("v10-e2e", file, g.text, { gate: plainGate });
      expect(r.tokenIds).toEqual(g.input_ids);
      expect(() => validateOutput(r.command)).not.toThrow();
      if (r.decision.can_heat_water) expect(r.decision.can_actuate_motor).toBe(true);
      if (sameModel) {
        expect(r.command).toEqual(g.command);
        const { device_command: _dev, defaulted_fields: _filled, ...gateDecision } = r.decision;
        const defaultsNote = /^(Device defaults filled|Programme default would heat)/;
        expect({ ...gateDecision, reasons: gateDecision.reasons.filter((s) => !defaultsNote.test(s)) }).toEqual(g.decision);
      }
    }, 60_000);
  }
});

// Schema-10 pipeline in the browser: WordPiece tokenizer -> v10 ONNX (onnxruntime-web, WASM) -> decode ->
// normalise -> V10SafetyGate. The head spec (label vocabularies) is read from the ONNX metadata at load time, so any
// V10.x checkpoint exported by export_onnx_v10.py works without code changes.

import * as ort from "onnxruntime-web";
import { loadVocab, tokenize } from "../tokenizer";
import { decodeV10, type V10Decoded } from "./decoder";
import { V10SafetyGate } from "./gate";
import { applyDeviceDefaults, type V10DecisionWithDefaults } from "./defaults";
import { parseV10Metadata, readOnnxMetadata, type V10ModelInfo } from "./onnx-meta";
export { parseV10Metadata, inspectV10, type V10ModelInfo } from "./onnx-meta";
import type { V10Output } from "./schema";

let session: ort.InferenceSession | null = null;
let sessionId: string | null = null;
let sessionInfo: V10ModelInfo | null = null;

async function ensureSession(id: string, file: File, onProgress?: (m: string) => void) {
  if (session && sessionId === id && sessionInfo) return { sess: session, info: sessionInfo };
  session = null; sessionId = null; sessionInfo = null;
  onProgress?.("Reading v10 head spec from ONNX metadata…");
  const info = parseV10Metadata(await readOnnxMetadata(file));
  if (!info) throw new Error("This ONNX file has no v10_spec metadata; it is not a schema-10 model.");
  onProgress?.("Loading v10 ONNX model into WASM runtime…");
  const buf = new Uint8Array(await file.arrayBuffer());
  const s = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  if (!s.inputNames.includes("input_ids") || !s.inputNames.includes("attention_mask")) {
    throw new Error(`v10 ONNX inputs must be input_ids and attention_mask (got ${s.inputNames.join(", ")}).`);
  }
  const missing = [...Object.keys(info.spec.scalar_vocab), ...Object.keys(info.spec.multilabel_vocab)].filter((h) => !s.outputNames.includes(h));
  if (missing.length) throw new Error(`v10 ONNX is missing output heads: ${missing.join(", ")}`);
  session = s; sessionId = id; sessionInfo = info;
  return { sess: s, info };
}

export interface V10RunOptions {
  onProgress?: (m: string) => void;
  deviceState?: string | null;
  gate?: V10SafetyGate;
}

export interface V10Result {
  model: V10ModelInfo;
  decoded: V10Decoded;
  command: V10Output;
  decision: V10DecisionWithDefaults;   // gate decision + device_command (settings the user did not mention filled from device defaults)
  tokens: string[];
  tokenIds: number[];
  latencyMs: number;
  gateMs: number;
}

// Device defaults are on: a start with no programme runs the default programme, and unmentioned settings are
// filled after the gate (see defaults.ts). The gate itself still never adds a setting.
const defaultGate = new V10SafetyGate({ allow_device_default_start: true });

export async function runV10(id: string, file: File, text: string, opts: V10RunOptions = {}): Promise<V10Result> {
  const [vocab, { sess, info }] = await Promise.all([loadVocab(), ensureSession(id, file, opts.onProgress)]);
  opts.onProgress?.("Tokenizing…");
  const { inputIds, attentionMask, tokenIds } = tokenize(text, vocab, info.maxLen);
  // Feed only the active tokens ([CLS] … [SEP]), exactly like the Python single-sentence path.
  const L = tokenIds.length;
  const feeds = {
    input_ids: new ort.Tensor("int64", inputIds.slice(0, L), [1, L]),
    attention_mask: new ort.Tensor("int64", attentionMask.slice(0, L), [1, L]),
  };
  opts.onProgress?.("Running v10 model…");
  const t0 = performance.now();
  const out = await sess.run(feeds);
  const latencyMs = performance.now() - t0;
  const logits: Record<string, Float32Array> = {};
  for (const name of info.outputOrder) if (out[name]) logits[name] = out[name]!.data as Float32Array;
  const decoded = decodeV10(info.spec, logits);
  const t1 = performance.now();
  const gate = opts.gate ?? defaultGate;
  const decision = applyDeviceDefaults(gate.evaluate(text, decoded.command, opts.deviceState ?? null), gate.profile);
  const gateMs = performance.now() - t1;
  const inv: string[] = [];
  for (const [piece, i] of Object.entries(vocab)) inv[i] = piece;
  return {
    model: info, decoded, command: decoded.command, decision,
    tokens: tokenIds.map((i) => inv[i] ?? "[UNK]"), tokenIds, latencyMs, gateMs,
  };
}

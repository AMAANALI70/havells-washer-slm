// Reads ModelProto.metadata_props (field 14) from an .onnx file without loading the graph.
// onnxruntime-web does not expose custom metadata, so we walk the top-level protobuf fields and only read the
// small ones (the 40+ MB graph, field 7, is skipped by its length prefix).

import type { V10Spec } from "./decoder";

export type OnnxMetadata = Record<string, string>;

interface BlobLike { size: number; slice(start: number, end: number): { arrayBuffer(): Promise<ArrayBuffer> } }

function readVarint(b: Uint8Array, off: number): [number, number] {
  let result = 0, mul = 1, i = off;
  for (; i < b.length; i++) {
    const x = b[i]!;
    result += (x & 0x7f) * mul;
    mul *= 128;
    if (!(x & 0x80)) return [result, i + 1];
  }
  throw new Error("truncated varint");
}

function decodeEntry(b: Uint8Array): [string, string] {
  const dec = new TextDecoder();
  let off = 0, key = "", value = "";
  while (off < b.length) {
    const [tag, o1] = readVarint(b, off);
    const field = Math.floor(tag / 8), wire = tag & 7;
    if (wire !== 2) throw new Error("unexpected wire type in metadata entry");
    const [len, o2] = readVarint(b, o1);
    const s = dec.decode(b.subarray(o2, o2 + len));
    if (field === 1) key = s;
    else if (field === 2) value = s;
    off = o2 + len;
  }
  return [key, value];
}

export async function readOnnxMetadata(file: BlobLike): Promise<OnnxMetadata> {
  const out: OnnxMetadata = {};
  let off = 0;
  const read = async (start: number, end: number) => new Uint8Array(await file.slice(start, Math.min(end, file.size)).arrayBuffer());
  while (off < file.size) {
    const head = await read(off, off + 20);
    const [tag, o1] = readVarint(head, 0);
    const field = Math.floor(tag / 8), wire = tag & 7;
    let next: number;
    if (wire === 0) next = off + readVarint(head, o1)[1];
    else if (wire === 1) next = off + o1 + 8;
    else if (wire === 5) next = off + o1 + 4;
    else if (wire === 2) {
      const [len, o2] = readVarint(head, o1);
      const start = off + o2;
      next = start + len;
      if (field === 14) {
        const [k, v] = decodeEntry(await read(start, next));
        out[k] = v;
      }
    } else throw new Error(`unsupported protobuf wire type ${wire}`);
    if (next <= off || next > file.size) throw new Error("malformed ONNX protobuf");
    off = next;
  }
  return out;
}

export const V10_DEFAULT_MAX_LEN = 64;

export interface V10ModelInfo {
  name: string;
  epoch?: number | null;
  maxLen: number;
  source?: string | undefined;
  spec: V10Spec;
  outputOrder: string[];
}

/** Returns the v10 model description when the ONNX carries `v10_spec` metadata, else null. */
export function parseV10Metadata(meta: OnnxMetadata): V10ModelInfo | null {
  if (!meta["v10_spec"]) return null;
  const spec = JSON.parse(meta["v10_spec"]) as V10Spec;
  if (!spec.scalar_vocab?.["intent"] || !spec.multilabel_vocab) throw new Error("v10_spec metadata is missing scalar_vocab.intent / multilabel_vocab");
  const model = meta["v10_model"] ? JSON.parse(meta["v10_model"]) as { name?: string; epoch?: number; max_len?: number; source?: string } : {};
  const outputOrder = meta["v10_output_order"] ? JSON.parse(meta["v10_output_order"]) as string[]
    : [...Object.keys(spec.scalar_vocab), ...Object.keys(spec.multilabel_vocab)];
  return {
    name: model.name ?? "V10", epoch: model.epoch ?? null, source: model.source,
    maxLen: model.max_len ?? spec.max_len ?? V10_DEFAULT_MAX_LEN, spec, outputOrder,
  };
}

export async function inspectV10(file: BlobLike): Promise<V10ModelInfo | null> {
  try {
    return parseV10Metadata(await readOnnxMetadata(file));
  } catch {
    return null;
  }
}


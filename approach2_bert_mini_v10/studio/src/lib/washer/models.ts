// Local model registry: inspects real files by their magic bytes.
import { inspectV10, type V10ModelInfo } from "./v10/onnx-meta";

export type ModelFormat = "gguf" | "onnx" | "tflite" | "safetensors" | "pytorch" | "unknown";

/** True when the ONNX file is a washer-BERT model (31 heads, ~21–45 MB). */
export function isWasherOnnx(file: File): boolean {
  const name = file.name.toLowerCase();
  return (
    name.includes("washer") ||
    name.includes("bert") ||
    name.includes("washer_bert")
  );
}

export interface GgufInfo {
  version: number;
  tensors: number;
  kv: number;
  architecture?: string;
  name?: string;
  fileType?: number;
}

export interface RegisteredModel {
  id: string;
  file: File;
  name: string;
  size: number;
  format: ModelFormat;
  gguf?: GgufInfo | undefined;
  onnxOk?: boolean;
  /** set when the ONNX carries schema-10 (v10_spec) metadata */
  v10?: V10ModelInfo | null;
  pcSupported: boolean;
  pcNote: string;
  esp32Note: string;
}

export function formatBytes(n: number) {
  if (n < 1024) return `${n} B`;
  const u = ["KB", "MB", "GB"];
  let i = -1;
  do { n /= 1024; i++; } while (n >= 1024 && i < u.length - 1);
  return `${n.toFixed(n < 10 ? 1 : 0)} ${u[i]}`;
}

function readGguf(buf: ArrayBuffer): GgufInfo | undefined {
  const dv = new DataView(buf);
  try {
    const version = dv.getUint32(4, true);
    const tensors = Number(dv.getBigUint64(8, true));
    const kv = Number(dv.getBigUint64(16, true));
    const info: GgufInfo = { version, tensors, kv };
    let off = 24;
    const dec = new TextDecoder();
    const str = () => {
      const len = Number(dv.getBigUint64(off, true)); off += 8;
      const s = dec.decode(new Uint8Array(buf, off, len)); off += len; return s;
    };
    const sizes: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
    const skip = (t: number): unknown => {
      if (t === 8) return str();
      if (t === 9) {
        const at = dv.getUint32(off, true); off += 4;
        const n = Number(dv.getBigUint64(off, true)); off += 8;
        for (let i = 0; i < n; i++) skip(at);
        return undefined;
      }
      const sz = sizes[t]; if (!sz) throw new Error("bad type");
      const v = t === 4 ? dv.getUint32(off, true) : undefined; off += sz; return v;
    };
    for (let i = 0; i < Math.min(kv, 64); i++) {
      const key = str();
      const t = dv.getUint32(off, true); off += 4;
      const v = skip(t);
      if (key === "general.architecture") info.architecture = v as string;
      if (key === "general.name") info.name = v as string;
      if (key === "general.file_type") info.fileType = v as number;
    }
    return info;
  } catch {
    return undefined; // header longer than our read window, partial info is fine
  }
}

export async function inspectModel(file: File): Promise<RegisteredModel> {
  const head = await file.slice(0, 256 * 1024).arrayBuffer();
  const b = new Uint8Array(head);
  const ascii = (o: number, n: number) => String.fromCharCode(...b.slice(o, o + n));
  const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
  let format: ModelFormat = "unknown";
  if (ascii(0, 4) === "GGUF") format = "gguf";
  else if (ascii(4, 4) === "TFL3") format = "tflite";
  else if (ext === "safetensors") format = "safetensors";
  else if (b[0] === 0x50 && b[1] === 0x4b && ["pt", "pth", "bin"].includes(ext)) format = "pytorch";
  else if (ext === "onnx" && b[0] === 0x08) format = "onnx";
  else if (ext === "onnx") format = "onnx";

  const gguf = format === "gguf" ? readGguf(head) : undefined;
  const v10 = format === "onnx" ? await inspectV10(file) : null;
  const onnxOk = format === "onnx" && (!!v10 || isWasherOnnx(file));
  const pcSupported = format === "gguf" || onnxOk;
  const pcNote = v10
    ? `Schema-10 washer model ${v10.name} (40-field command + REJECT, ${Object.keys(v10.spec.scalar_vocab).length + Object.keys(v10.spec.multilabel_vocab).length} heads) — runs locally with ONNX Runtime Web (WASM); v10 safety gate in this browser.`
    : format === "gguf"
    ? "Runs locally in this browser with llama.cpp (WebAssembly)."
    : onnxOk
      ? "Washer-BERT ONNX model — runs locally in this browser with ONNX Runtime Web (WASM). No data leaves your machine."
      : format === "onnx"
        ? "ONNX detected but not recognised as a washer-BERT model. Rename to include 'washer' or 'bert' in the filename."
        : format === "pytorch"
          ? "PyTorch checkpoint — no in-browser inference runtime available. Export as washer-BERT ONNX or convert to GGUF to run on PC."
          : format === "unknown"
            ? "Unrecognised file. No runtime available."
            : `${format.toUpperCase()} has no in-browser runtime here. Convert to GGUF or export as ONNX.`;

  // A file size check is not evidence of a runtime, operator, memory or timing
  // compatible model. Keep compatibility explicitly unverified until firmware
  // and hardware tests exist.
  const esp32Note = v10
    ? "NOT VERIFIED — the v10 C++ gate port exists, but no ESP32-S3 firmware runs this v10 model yet."
    : "NOT VERIFIED — no compatible 3D.6 ESP-DL firmware or target validation is available.";

  return {
    id: crypto.randomUUID(),
    file,
    name: gguf?.name || (v10 ? `${v10.name} · ${file.name}` : file.name),
    size: file.size,
    format,
    gguf,
    onnxOk,
    v10,
    pcSupported,
    pcNote,
    esp32Note,
  };
}

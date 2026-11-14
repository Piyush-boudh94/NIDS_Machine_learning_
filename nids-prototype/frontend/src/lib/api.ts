// Typed client for the Flask backend (backend/app.py)

export const CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"] as const;
export type ClassName = (typeof CLASSES)[number];
export type Votes = Record<ClassName, number>;
export type RawRecord = Record<string, string | number>;

// Class colours: validated as a categorical palette on the dark surface (adjacent CVD ΔE ≥ 8.7).
// Identity is never colour-only: every coloured mark sits next to the class name.
export const CLASS_META: Record<ClassName, { hex: string; rgb: string; desc: string }> = {
  Normal: { hex: "#199e70", rgb: "25, 158, 112", desc: "Ordinary, legitimate traffic" },
  DoS: { hex: "#d95926", rgb: "217, 89, 38", desc: "Denial of service: floods a host so it cannot serve users" },
  Probe: { hex: "#3987e5", rgb: "57, 135, 229", desc: "Scanning: maps hosts, ports and services" },
  R2L: { hex: "#c98500", rgb: "201, 133, 0", desc: "Remote-to-local: gains access from outside, e.g. password guessing" },
  U2R: { hex: "#d55181", rgb: "213, 81, 129", desc: "User-to-root: a local user escalates to root, e.g. buffer overflow" },
};

export interface ModelInfo {
  model: string;
  file: string;
  size_bytes: number;
  sha256: string;
  sha_verified: boolean;
  created_utc: string;
  source_notebook: string;
  member_svm: { kernel: string; C: number; gamma: number; class_weight: string | null };
  members: number;
  support_vectors_total: number;
  training_data: string;
  preprocessing: string;
  metrics: { validation_accuracy: number; validation_macro_f1: number; kddtest_accuracy: number; kddtest_macro_f1: number };
  versions: Record<string, string>;
  classes: ClassName[];
  raw_columns: string[];
  numeric: string[];
  categorical: string[];
  categories: Record<string, string[]>;
  derived_features: { name: string; formula: string }[];
  model_input_features: string[];
  device: string;
  load_seconds: number;
  test_rows: number;
  test_class_counts: Record<ClassName, number>;
}

export interface Sample {
  index: number;
  record: RawRecord;
  true_class: ClassName;
  attack: string;
  unseen: boolean;
  difficulty: number;
}

export interface Prediction {
  predicted: ClassName;
  votes: Votes;
  agreement: number;
  derived: Record<string, number>;
  unknown_categories: string[];
}

export interface StreamRow {
  protocol_type: string;
  service: string;
  flag: string;
  src_bytes: number;
  dst_bytes: number;
  predicted: ClassName;
  votes: Votes;
  agreement: number;
  true_class?: ClassName | null;
  attack?: string;
  unseen?: boolean;
}

export interface StreamBatch {
  rows: StreamRow[];
  ms: number;
  device: string;
  t: number;
}

export interface Summary {
  n: number;
  accuracy: number;
  macro_f1: number;
  per_class: { cls: ClassName; precision: number; recall: number; f1: number; support: number }[];
  confusion: number[][];
  binary: { accuracy: number; detection_rate: number | null; false_alarm_rate: number | null };
  seen_vs_unseen?: { seen_attacks: number; seen_flagged: number | null; unseen_attacks: number; unseen_flagged: number | null };
}

export type Evaluation =
  | { status: "running" }
  | { status: "error"; error: string }
  | ({ status: "ready"; seconds: number; device: string; from_cache: boolean } & Summary);

export interface BatchResult {
  n: number;
  ms: number;
  device: string;
  filename: string;
  predicted_counts: Votes;
  rows: StreamRow[];
  has_labels: boolean;
  unknown_labels?: number;
  summary?: Summary;
  csv: string | null;
}

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error((body as { error?: string }).error ?? `${res.status} ${res.statusText}`);
  return body as T;
}

export const api = {
  model: () => call<ModelInfo>("/api/model"),
  sample: (cls?: ClassName) => call<Sample>(`/api/sample${cls ? `?cls=${cls}` : ""}`),
  predict: (records: RawRecord[]) =>
    call<{ results: Prediction[]; ms: number; device: string }>("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ records }),
    }),
  stream: (n = 24) => call<StreamBatch>(`/api/stream?n=${n}`),
  evaluation: () => call<Evaluation>("/api/evaluation"),
  predictCsv: (file: File | Blob, name = "upload.csv") => {
    const form = new FormData();
    form.append("file", file, name);
    return call<BatchResult>("/api/predict-csv", { method: "POST", body: form });
  },
  sampleCsv: async () => {
    const res = await fetch("/api/sample-csv");
    if (!res.ok) throw new Error("could not download sample_records.csv");
    return res.blob();
  },
};

export const pct = (v: number | null | undefined, digits = 1) => (v == null ? "–" : `${(v * 100).toFixed(digits)}%`);

// Batch scoring: upload a CSV (headed, or the raw headerless NSL-KDD .txt) and get every row classified.

import { useRef, useState } from "react";
import type { DragEvent } from "react";
import { CircleAlert, Download, FileSpreadsheet, Loader2, Upload } from "lucide-react";
import { api, CLASS_META, CLASSES, pct } from "@/lib/api";
import type { BatchResult } from "@/lib/api";
import { CardTitle, ClassDot, GlowCard, cx } from "@/components/ui/interactive-tech-stack-bento-grid-with-hover-effects";
import { ConfusionMatrix, PerClassTable, StatTile } from "@/components/metrics-view";

export default function BatchPanel() {
  const [res, setRes] = useState<BatchResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const run = async (file: File | Blob, name: string) => {
    setBusy(true);
    setError(null);
    try {
      setRes(await api.predictCsv(file, name));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDrag(false);
    const f = e.dataTransfer.files[0];
    if (f) run(f, f.name);
  };

  const download = () => {
    if (!res?.csv) return;
    const url = URL.createObjectURL(new Blob([res.csv], { type: "text/csv" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `${res.filename.replace(/\.[^.]+$/, "")}_predictions.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const maxCount = res ? Math.max(1, ...CLASSES.map((c) => res.predicted_counts[c])) : 1;

  return (
    <section id="batch" className="w-full scroll-mt-20 px-4 py-12 sm:px-8">
      <div className="mx-auto max-w-6xl">
        <div className="mb-8 max-w-2xl">
          <p className="mb-3 text-xs font-medium uppercase tracking-[0.2em] text-emerald-300">Batch scoring</p>
          <h2 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">Classify a whole file</h2>
          <p className="mt-3 text-slate-400">
            Drop a CSV with the 41 NSL-KDD columns, or the raw <span className="font-mono text-slate-300">KDDTest+.txt</span> itself. If a
            label column is present the page scores the predictions too.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-5">
          <GlowCard accent="emerald" className="lg:col-span-2">
            <CardTitle>Upload</CardTitle>
            <div
              role="button"
              tabIndex={0}
              onClick={() => input.current?.click()}
              onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
              onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
              onDragLeave={() => setDrag(false)}
              onDrop={onDrop}
              className={cx(
                "flex flex-1 cursor-pointer flex-col items-center justify-center gap-2 rounded-2xl border-2 border-dashed px-4 py-10 text-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-300",
                drag ? "border-emerald-300/70 bg-emerald-400/10" : "border-white/10 hover:border-white/25 hover:bg-white/[0.03]"
              )}
            >
              {busy ? <Loader2 size={28} className="animate-spin text-emerald-300" aria-hidden="true" /> : <Upload size={28} className="text-emerald-300" aria-hidden="true" />}
              <span className="text-sm text-slate-200">{busy ? "Classifying…" : "Drop a file here or click to browse"}</span>
              <span className="text-xs text-slate-500">.csv or .txt · up to 50,000 rows · 25 MB</span>
            </div>
            <input
              ref={input}
              type="file"
              accept=".csv,.txt"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) run(f, f.name);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              disabled={busy}
              onClick={async () => {
                try {
                  run(await api.sampleCsv(), "sample_records.csv");
                } catch (e) {
                  setError((e as Error).message);
                }
              }}
              className="mt-4 flex items-center justify-center gap-2 rounded-xl border border-white/10 bg-white/[0.04] px-4 py-2 text-sm text-slate-200 transition hover:bg-white/[0.08] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-300 disabled:opacity-50"
            >
              <FileSpreadsheet size={16} aria-hidden="true" /> Use artifacts/sample_records.csv (20 labelled rows)
            </button>
            {error && (
              <div className="mt-4 flex items-start gap-2 rounded-xl border border-rose-400/30 bg-rose-400/10 px-3 py-2 text-sm text-rose-200">
                <CircleAlert size={16} className="mt-0.5 shrink-0" aria-hidden="true" /> {error}
              </div>
            )}
          </GlowCard>

          <GlowCard accent="cyan" className="lg:col-span-3">
            <CardTitle
              right={
                res?.csv && (
                  <button type="button" onClick={download} className="flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] px-2 py-1 text-xs text-slate-300 transition hover:bg-white/[0.08]">
                    <Download size={12} aria-hidden="true" /> predictions.csv
                  </button>
                )
              }
            >
              {res ? res.filename : "Results"}
            </CardTitle>
            {res ? (
              <div className="tb-fade space-y-5">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <StatTile label="Rows" value={res.n.toLocaleString("en-US")} />
                  <StatTile label="Time" value={`${(res.ms / 1000).toFixed(2)} s`} note={res.device.split(" · ")[0]} />
                  <StatTile label="Rows / sec" value={Math.round(res.n / Math.max(res.ms / 1000, 1e-3)).toLocaleString("en-US")} />
                  <StatTile label="Accuracy" value={res.summary ? pct(res.summary.accuracy, 2) : "no labels"} note={res.summary ? `macro-F1 ${res.summary.macro_f1.toFixed(3)}` : undefined} />
                </div>
                <div>
                  <div className="mb-2 text-xs text-slate-500">Predicted class counts</div>
                  <ul className="space-y-1.5">
                    {CLASSES.map((c) => (
                      <li key={c} className="flex items-center gap-2 text-sm" title={CLASS_META[c].desc}>
                        <span className="flex w-16 items-center gap-1.5 text-slate-300"><ClassDot cls={c} />{c}</span>
                        <span className="relative h-2.5 flex-1 overflow-hidden rounded-full bg-white/[0.06]">
                          <span className="tb-grow absolute inset-y-0 left-0 rounded-full" style={{ width: `${(res.predicted_counts[c] / maxCount) * 100}%`, background: CLASS_META[c].hex }} />
                        </span>
                        <span className="w-14 text-right text-xs text-slate-300 [font-variant-numeric:tabular-nums]">{res.predicted_counts[c].toLocaleString("en-US")}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            ) : (
              <div className="flex flex-1 items-center justify-center py-12 text-sm text-slate-500">Upload a file to see results here.</div>
            )}
          </GlowCard>

          {res?.summary && (
            <>
              <GlowCard accent="indigo" className="lg:col-span-3">
                <CardTitle>Confusion matrix for this file</CardTitle>
                <ConfusionMatrix summary={res.summary} />
              </GlowCard>
              <GlowCard accent="emerald" className="lg:col-span-2">
                <CardTitle>Per class</CardTitle>
                <PerClassTable summary={res.summary} />
                {!!res.unknown_labels && <p className="mt-3 text-xs text-amber-300">{res.unknown_labels} rows had an unknown label and were not scored.</p>}
              </GlowCard>
            </>
          )}

          {res && (
            <GlowCard accent="fuchsia" className="lg:col-span-5">
              <CardTitle right={<span className="text-[11px] text-slate-500">first {res.rows.length} of {res.n.toLocaleString("en-US")} rows</span>}>Row-level predictions</CardTitle>
              <div className="max-h-[420px] overflow-auto rounded-xl border border-white/5">
                <table className="w-full min-w-[640px] text-xs">
                  <thead className="sticky top-0 bg-[#10121b] text-left text-slate-500">
                    <tr>
                      <th className="px-3 py-2 font-medium">#</th>
                      <th className="px-3 py-2 font-medium">Connection</th>
                      <th className="px-3 py-2 text-right font-medium">src → dst bytes</th>
                      <th className="px-3 py-2 font-medium">Predicted</th>
                      <th className="px-3 py-2 font-medium">Votes</th>
                      {res.has_labels && <th className="px-3 py-2 font-medium">True</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {res.rows.map((r, i) => {
                      const ok = r.true_class ? r.true_class === r.predicted : null;
                      return (
                        <tr key={i} className="border-t border-white/5 hover:bg-white/[0.03]">
                          <td className="px-3 py-1.5 text-slate-500">{i + 1}</td>
                          <td className="px-3 py-1.5 font-mono text-slate-300">{r.protocol_type}/{r.service} {r.flag}</td>
                          <td className="px-3 py-1.5 text-right font-mono text-slate-400 [font-variant-numeric:tabular-nums]">{r.src_bytes.toLocaleString("en-US")} → {r.dst_bytes.toLocaleString("en-US")}</td>
                          <td className="px-3 py-1.5"><span className="inline-flex items-center gap-1.5 text-slate-100"><ClassDot cls={r.predicted} />{r.predicted}</span></td>
                          <td className="px-3 py-1.5 text-slate-400">{r.agreement}/10</td>
                          {res.has_labels && (
                            <td className={cx("px-3 py-1.5", ok === null ? "text-slate-500" : ok ? "text-emerald-300" : "text-rose-300")}>
                              {ok === null ? "–" : `${ok ? "✓" : "✗"} ${r.true_class}`}
                              {r.attack && <span className="ml-1 text-slate-500">({r.attack}{r.unseen ? ", new" : ""})</span>}
                            </td>
                          )}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </GlowCard>
          )}
        </div>
      </div>
    </section>
  );
}

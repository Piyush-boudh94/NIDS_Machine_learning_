// "Classify a connection": load a real KDDTest+ record (or edit one), send it to /api/predict,
// and show the ensemble's vote, the true label and the 8 derived features the model computed.

import { useCallback, useEffect, useState } from "react";
import { CircleAlert, Loader2, RotateCcw, Shuffle, ShieldAlert, ShieldCheck, Zap } from "lucide-react";
import { api, CLASS_META, CLASSES } from "@/lib/api";
import type { ClassName, ModelInfo, Prediction, RawRecord, Sample } from "@/lib/api";
import { CardTitle, ClassDot, GlowCard, cx } from "@/components/ui/interactive-tech-stack-bento-grid-with-hover-effects";

const GROUPS: { title: string; hint: string; fields: string[] }[] = [
  {
    title: "Basic connection",
    hint: "one TCP/UDP/ICMP connection",
    fields: ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent"],
  },
  {
    title: "Content (host activity)",
    hint: "what happened inside the session",
    fields: ["hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
      "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login"],
  },
  {
    title: "Time-based traffic",
    hint: "same host / service in the last 2 seconds",
    fields: ["count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
      "diff_srv_rate", "srv_diff_host_rate"],
  },
  {
    title: "Host-based traffic",
    hint: "last 100 connections to the same host",
    fields: ["dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
      "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
      "dst_host_rerror_rate", "dst_host_srv_rerror_rate"],
  },
];

// The fields that matter most for the model (Step 10 permutation importance) are shown by default
const KEY_FIELDS = new Set([
  "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "hot", "num_failed_logins", "logged_in",
  "root_shell", "num_compromised", "count", "srv_count", "serror_rate", "rerror_rate", "diff_srv_rate",
  "dst_host_count", "dst_host_srv_count", "dst_host_same_src_port_rate", "dst_host_serror_rate",
]);
const CATEGORICAL = new Set(["protocol_type", "service", "flag"]);

type FormState = Record<string, string>;

const toForm = (r: RawRecord): FormState => Object.fromEntries(Object.entries(r).map(([k, v]) => [k, String(v)]));

export default function Predictor({ model }: { model: ModelInfo | null }) {
  const [form, setForm] = useState<FormState | null>(null);
  const [sample, setSample] = useState<Sample | null>(null);
  const [edited, setEdited] = useState(false);
  const [showAll, setShowAll] = useState(false);
  const [result, setResult] = useState<{ p: Prediction; ms: number; device: string } | null>(null);
  const [busy, setBusy] = useState<"sample" | "predict" | null>(null);
  const [error, setError] = useState<string | null>(null);

  const classify = useCallback(async (f: FormState) => {
    setBusy("predict");
    setError(null);
    try {
      const record: RawRecord = {};
      for (const [k, v] of Object.entries(f)) {
        if (CATEGORICAL.has(k)) record[k] = v;
        else {
          const n = Number(v);
          if (v.trim() === "" || Number.isNaN(n)) throw new Error(`"${k}" must be a number`);
          record[k] = n;
        }
      }
      const res = await api.predict([record]);
      setResult({ p: res.results[0], ms: res.ms, device: res.device });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }, []);

  const loadSample = useCallback(
    async (cls?: ClassName) => {
      setBusy("sample");
      setError(null);
      try {
        const s = await api.sample(cls);
        const f = toForm(s.record);
        setSample(s);
        setForm(f);
        setEdited(false);
        await classify(f);
      } catch (e) {
        setError((e as Error).message);
        setBusy(null);
      }
    },
    [classify]
  );

  useEffect(() => {
    loadSample("DoS");
  }, [loadSample]);

  const setField = (k: string, v: string) => {
    setForm((f) => (f ? { ...f, [k]: v } : f));
    setEdited(true);
  };

  const p = result?.p;
  const isAttack = p && p.predicted !== "Normal";
  const correct = p && sample && !edited ? p.predicted === sample.true_class : null;

  return (
    <section id="predict" className="w-full scroll-mt-20 px-4 py-12 sm:px-8">
      <div className="mx-auto max-w-6xl">
        <div className="mb-8 max-w-2xl">
          <p className="mb-3 text-xs font-medium uppercase tracking-[0.2em] text-fuchsia-300">Try it</p>
          <h2 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">Classify a single connection</h2>
          <p className="mt-3 text-slate-400">
            Pull a real record of any class from KDDTest+, or change its values and watch the ten SVMs change their vote.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-5">
          {/* ---------------- form ---------------- */}
          <GlowCard accent="fuchsia" className="lg:col-span-3">
            <CardTitle
              right={
                <button
                  type="button"
                  onClick={() => setShowAll((s) => !s)}
                  className="rounded-lg border border-white/10 bg-white/[0.04] px-2 py-1 text-xs text-slate-300 transition hover:bg-white/[0.08] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-fuchsia-300"
                >
                  {showAll ? "Show key fields" : "Show all 41 fields"}
                </button>
              }
            >
              Connection record
            </CardTitle>

            <div className="mb-5 flex flex-wrap items-center gap-2">
              <span className="mr-1 text-xs text-slate-500">Random test record:</span>
              {CLASSES.map((c) => (
                <button
                  key={c}
                  type="button"
                  disabled={busy !== null}
                  onClick={() => loadSample(c)}
                  className="flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.03] px-3 py-1 text-xs text-slate-200 transition hover:-translate-y-0.5 hover:bg-white/[0.07] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-fuchsia-300 disabled:opacity-50"
                  title={CLASS_META[c].desc}
                >
                  <ClassDot cls={c} />
                  {c}
                </button>
              ))}
              <button
                type="button"
                disabled={busy !== null}
                onClick={() => loadSample()}
                className="flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.03] px-3 py-1 text-xs text-slate-200 transition hover:-translate-y-0.5 hover:bg-white/[0.07] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-fuchsia-300 disabled:opacity-50"
              >
                <Shuffle size={12} aria-hidden="true" /> Any
              </button>
            </div>

            {sample && (
              <div className="mb-4 flex flex-wrap items-center gap-x-4 gap-y-1 rounded-xl border border-white/5 bg-black/20 px-3 py-2 text-xs text-slate-400">
                <span>
                  KDDTest+ row <b className="font-medium text-slate-200">#{sample.index + 1}</b>
                </span>
                <span>
                  attack name <b className="font-mono font-medium text-slate-200">{sample.attack}</b>
                </span>
                <span>difficulty {sample.difficulty}/21</span>
                {sample.unseen && <span className="rounded bg-amber-400/10 px-1.5 py-0.5 text-amber-300">type never seen in training</span>}
                {edited && (
                  <button type="button" onClick={() => { setForm(toForm(sample.record)); setEdited(false); classify(toForm(sample.record)); }} className="ml-auto flex items-center gap-1 text-fuchsia-300 hover:text-fuchsia-200">
                    <RotateCcw size={12} aria-hidden="true" /> reset edits
                  </button>
                )}
              </div>
            )}

            {form ? (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  classify(form);
                }}
                className="flex flex-1 flex-col"
              >
                <div className="space-y-5">
                  {GROUPS.map((g) => {
                    const fields = g.fields.filter((f) => showAll || KEY_FIELDS.has(f));
                    if (!fields.length) return null;
                    return (
                      <fieldset key={g.title}>
                        <legend className="mb-2 text-xs text-slate-500">
                          <span className="font-medium text-slate-300">{g.title}</span> · {g.hint}
                        </legend>
                        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                          {fields.map((f) => (
                            <label key={f} className="flex flex-col gap-1">
                              <span className="truncate font-mono text-[10px] text-slate-500" title={f}>{f}</span>
                              {CATEGORICAL.has(f) ? (
                                <select
                                  value={form[f]}
                                  onChange={(e) => setField(f, e.target.value)}
                                  className="rounded-lg border border-white/10 bg-[#11131d] px-2 py-1.5 text-sm text-slate-100 focus:border-fuchsia-300/60 focus:outline-none"
                                >
                                  {(model?.categories[f] ?? [form[f]]).map((o) => (
                                    <option key={o} value={o}>{o}</option>
                                  ))}
                                </select>
                              ) : (
                                <input
                                  type="number"
                                  step="any"
                                  value={form[f]}
                                  onChange={(e) => setField(f, e.target.value)}
                                  className="rounded-lg border border-white/10 bg-[#11131d] px-2 py-1.5 font-mono text-sm text-slate-100 [font-variant-numeric:tabular-nums] focus:border-fuchsia-300/60 focus:outline-none"
                                />
                              )}
                            </label>
                          ))}
                        </div>
                      </fieldset>
                    );
                  })}
                </div>
                {!showAll && (
                  <p className="mt-3 text-[11px] text-slate-500">
                    The other {41 - KEY_FIELDS.size} fields keep the loaded record's values and are still sent to the model.
                  </p>
                )}
                <button
                  type="submit"
                  disabled={busy !== null}
                  className="mt-5 flex items-center justify-center gap-2 rounded-xl bg-fuchsia-500/90 px-4 py-2.5 text-sm font-medium text-white shadow-[0_10px_30px_-10px_rgba(232,121,249,0.7)] transition hover:bg-fuchsia-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-fuchsia-200 disabled:opacity-60"
                >
                  {busy === "predict" ? <Loader2 size={16} className="animate-spin" aria-hidden="true" /> : <Zap size={16} aria-hidden="true" />}
                  Classify connection
                </button>
              </form>
            ) : (
              <div className="flex flex-1 items-center justify-center py-20 text-sm text-slate-500">
                <Loader2 size={16} className="mr-2 animate-spin" aria-hidden="true" /> Loading a record…
              </div>
            )}
          </GlowCard>

          {/* ---------------- result ---------------- */}
          <GlowCard accent={isAttack ? "rose" : "emerald"} className="lg:col-span-2">
            <CardTitle right={result && <span className="text-[11px] text-slate-500">{result.ms.toFixed(0)} ms · {result.device.split(" · ")[0]}</span>}>
              Model decision
            </CardTitle>

            {error && (
              <div className="mb-4 flex items-start gap-2 rounded-xl border border-rose-400/30 bg-rose-400/10 px-3 py-2 text-sm text-rose-200">
                <CircleAlert size={16} className="mt-0.5 shrink-0" aria-hidden="true" /> {error}
              </div>
            )}

            {p ? (
              <div key={`${p.predicted}-${p.agreement}-${result?.ms}`} className="tb-fade flex flex-col">
                <div className="flex items-center gap-3">
                  <div
                    className="flex h-14 w-14 items-center justify-center rounded-2xl"
                    style={{ background: `rgba(${CLASS_META[p.predicted].rgb}, 0.15)`, color: CLASS_META[p.predicted].hex }}
                  >
                    {isAttack ? <ShieldAlert size={30} aria-hidden="true" /> : <ShieldCheck size={30} aria-hidden="true" />}
                  </div>
                  <div>
                    <div className="text-xs uppercase tracking-[0.15em] text-slate-500">{isAttack ? "Attack detected" : "Looks normal"}</div>
                    <div className="text-4xl font-semibold tracking-tight text-white">{p.predicted}</div>
                  </div>
                </div>
                <p className="mt-2 text-sm text-slate-400">{CLASS_META[p.predicted].desc}</p>

                {correct !== null && sample && (
                  <div className={cx("mt-4 rounded-xl px-3 py-2 text-sm", correct ? "bg-emerald-400/10 text-emerald-200" : "bg-rose-400/10 text-rose-200")}>
                    {correct ? "✓ Correct" : "✗ Wrong"} · true label <b>{sample.true_class}</b> ({sample.attack})
                  </div>
                )}
                {edited && <div className="mt-4 rounded-xl bg-white/[0.04] px-3 py-2 text-sm text-slate-400">Edited record: no true label to compare with.</div>}
                {p.unknown_categories.length > 0 && (
                  <div className="mt-2 text-xs text-amber-300">Unknown category in {p.unknown_categories.join(", ")}: ignored by the one-hot encoder.</div>
                )}

                <div className="mt-5">
                  <div className="mb-2 flex justify-between text-xs text-slate-500">
                    <span>Votes from the 10 SVM members</span>
                    <span className="text-slate-300">{p.agreement}/10 agree</span>
                  </div>
                  <ul className="space-y-2">
                    {CLASSES.map((c) => (
                      <li key={c} className="flex items-center gap-2 text-sm">
                        <span className="flex w-16 items-center gap-1.5 text-slate-300"><ClassDot cls={c} />{c}</span>
                        <span className="relative h-2.5 flex-1 overflow-hidden rounded-full bg-white/[0.06]">
                          <span
                            className="tb-grow absolute inset-y-0 left-0 rounded-full"
                            style={{ width: `${p.votes[c] * 10}%`, background: CLASS_META[c].hex }}
                          />
                        </span>
                        <span className="w-6 text-right text-xs text-slate-300 [font-variant-numeric:tabular-nums]">{p.votes[c]}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="mt-6">
                  <div className="mb-2 text-xs text-slate-500">Derived features computed by the loader (Step 4)</div>
                  <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5">
                    {Object.entries(p.derived).map(([k, v]) => (
                      <div key={k} className="flex justify-between gap-2 border-b border-white/5 pb-1" title={model?.derived_features.find((d) => d.name === k)?.formula}>
                        <dt className="truncate font-mono text-[10px] text-slate-500">{k}</dt>
                        <dd className="font-mono text-[11px] text-slate-200 [font-variant-numeric:tabular-nums]">
                          {Number.isInteger(v) ? v.toLocaleString("en-US") : v.toFixed(3)}
                        </dd>
                      </div>
                    ))}
                  </dl>
                </div>
              </div>
            ) : (
              <div className="flex flex-1 items-center justify-center text-sm text-slate-500">
                {busy ? <Loader2 size={16} className="mr-2 animate-spin" aria-hidden="true" /> : null}
                {busy ? "Classifying…" : "No prediction yet"}
              </div>
            )}
          </GlowCard>
        </div>
      </div>
    </section>
  );
}

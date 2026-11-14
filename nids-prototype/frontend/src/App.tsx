import { useEffect, useState } from "react";
import { BadgeCheck, Cpu, FileCode2, Layers, ShieldCheck } from "lucide-react";
import { api, CLASS_META, CLASSES, pct } from "@/lib/api";
import type { ModelInfo } from "@/lib/api";
import NidsBento, { CardTitle, ClassDot, GlowCard } from "@/components/ui/interactive-tech-stack-bento-grid-with-hover-effects";
import Predictor from "@/components/predictor";
import EvaluationPanel from "@/components/evaluation-panel";
import BatchPanel from "@/components/batch-panel";

const NAV = [
  { href: "#live", label: "Live monitor" },
  { href: "#predict", label: "Try it" },
  { href: "#evaluation", label: "Evaluation" },
  { href: "#batch", label: "Batch" },
  { href: "#model", label: "Model card" },
];

function Chip({ icon, children }: { icon: React.ReactNode; children: React.ReactNode }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.03] px-3 py-1 text-xs text-slate-300">
      {icon}
      {children}
    </span>
  );
}

export default function App() {
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.model().then(setModel).catch((e: Error) => setError(e.message));
  }, []);

  return (
    <div className="min-h-screen bg-[#07080d] text-slate-200">
      {/* ---------- top bar ---------- */}
      <header className="sticky top-0 z-50 border-b border-white/5 bg-[#07080d]/80 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl items-center gap-4 px-4 py-3 sm:px-8">
          <a href="#top" className="flex items-center gap-2 font-semibold text-white">
            <ShieldCheck size={20} className="text-indigo-300" aria-hidden="true" />
            NIDS<span className="font-normal text-slate-500">· 5-class SVM</span>
          </a>
          <nav className="ml-auto hidden gap-1 md:flex">
            {NAV.map((n) => (
              <a key={n.href} href={n.href} className="rounded-lg px-3 py-1.5 text-sm text-slate-400 transition hover:bg-white/[0.05] hover:text-white">
                {n.label}
              </a>
            ))}
          </nav>
          <span className="ml-auto flex items-center gap-1.5 text-xs md:ml-2">
            <span className={`h-2 w-2 rounded-full ${model ? "tb-pulse bg-emerald-400" : error ? "bg-rose-400" : "bg-amber-400"}`} />
            <span className="text-slate-400">{model ? "model online" : error ? "backend offline" : "connecting…"}</span>
          </span>
        </div>
      </header>

      {/* ---------- hero ---------- */}
      <section id="top" className="relative overflow-hidden px-4 pb-6 pt-16 sm:px-8 sm:pt-20">
        <div aria-hidden="true" className="pointer-events-none absolute -top-40 left-1/2 h-[480px] w-[900px] -translate-x-1/2 rounded-full bg-indigo-500/10 blur-3xl" />
        <div className="relative mx-auto max-w-6xl">
          <p className="mb-4 text-xs font-medium uppercase tracking-[0.2em] text-indigo-300">Network intrusion detection · NSL-KDD</p>
          <h1 className="max-w-3xl text-4xl font-semibold tracking-tight text-white sm:text-6xl">
            Five kinds of traffic, one ensemble of ten SVMs.
          </h1>
          <p className="mt-5 max-w-2xl text-lg text-slate-400">
            A working prototype of the final model from the notebook: a rare-preserving bagged RBF-SVM that labels each network
            connection as{" "}
            {CLASSES.map((c, i) => (
              <span key={c} className="whitespace-nowrap">
                <span className="inline-flex items-center gap-1 text-slate-200"><ClassDot cls={c} className="h-1.5 w-1.5" />{c}</span>
                {i < CLASSES.length - 2 ? ", " : i === CLASSES.length - 2 ? " or " : "."}
              </span>
            ))}
          </p>

          {error && (
            <div className="mt-6 max-w-2xl rounded-xl border border-rose-400/30 bg-rose-400/10 px-4 py-3 text-sm text-rose-200">
              Cannot reach the backend ({error}). Start it with <span className="font-mono">python backend/app.py</span> from the
              nids-prototype folder.
            </div>
          )}

          <div className="mt-8 flex flex-wrap gap-2">
            <Chip icon={<BadgeCheck size={14} className="text-emerald-300" aria-hidden="true" />}>
              {model ? <>SHA-256 verified · <span className="font-mono">{model.sha256.slice(0, 12)}…</span></> : "verifying pickle…"}
            </Chip>
            <Chip icon={<Layers size={14} className="text-fuchsia-300" aria-hidden="true" />}>
              {model ? `${model.members} RBF-SVMs · ${model.support_vectors_total.toLocaleString("en-US")} support vectors` : "…"}
            </Chip>
            <Chip icon={<Cpu size={14} className="text-cyan-300" aria-hidden="true" />}>{model ? model.device : "…"}</Chip>
            <Chip icon={<FileCode2 size={14} className="text-amber-300" aria-hidden="true" />}>{model ? model.file : "…"}</Chip>
          </div>
        </div>
      </section>

      <NidsBento model={model} />
      <Predictor model={model} />
      <EvaluationPanel model={model} />
      <BatchPanel />

      {/* ---------- model card ---------- */}
      <section id="model" className="w-full scroll-mt-20 px-4 py-12 sm:px-8">
        <div className="mx-auto max-w-6xl">
          <div className="mb-8 max-w-2xl">
            <p className="mb-3 text-xs font-medium uppercase tracking-[0.2em] text-indigo-300">Model card</p>
            <h2 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">What is inside the pickle</h2>
            <p className="mt-3 text-slate-400">Read live from artifacts/svm_5class_bagged_ensemble.json.</p>
          </div>
          {model && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
              <GlowCard accent="indigo" className="lg:col-span-2">
                <CardTitle>Training and settings</CardTitle>
                <dl className="grid grid-cols-1 gap-x-6 gap-y-3 text-sm sm:grid-cols-[160px_1fr]">
                  <dt className="text-slate-500">Model</dt><dd className="text-slate-200">{model.model}</dd>
                  <dt className="text-slate-500">Member SVM</dt>
                  <dd className="font-mono text-slate-200">kernel={model.member_svm.kernel}, C={model.member_svm.C}, γ={model.member_svm.gamma}, class_weight={String(model.member_svm.class_weight)}</dd>
                  <dt className="text-slate-500">Training data</dt><dd className="text-slate-300">{model.training_data}</dd>
                  <dt className="text-slate-500">Preprocessing</dt><dd className="text-slate-300">{model.preprocessing}</dd>
                  <dt className="text-slate-500">Inputs</dt>
                  <dd className="text-slate-300">41 raw columns + {model.derived_features.length} derived → {model.model_input_features.length} selected features</dd>
                  <dt className="text-slate-500">Source</dt><dd className="text-slate-300">{model.source_notebook}</dd>
                  <dt className="text-slate-500">Saved</dt><dd className="text-slate-300">{new Date(model.created_utc).toLocaleString()} · {(model.size_bytes / 1e6).toFixed(1)} MB</dd>
                  <dt className="text-slate-500">SHA-256</dt><dd className="break-all font-mono text-xs text-slate-400">{model.sha256}</dd>
                  <dt className="text-slate-500">Libraries</dt>
                  <dd className="font-mono text-xs text-slate-400">{Object.entries(model.versions).map(([k, v]) => `${k} ${v}`).join(" · ")}</dd>
                </dl>
              </GlowCard>
              <GlowCard accent="amber">
                <CardTitle>Saved metrics</CardTitle>
                <ul className="space-y-3 text-sm">
                  <li className="flex justify-between"><span className="text-slate-400">Validation accuracy</span><b className="font-medium text-white">{pct(model.metrics.validation_accuracy, 2)}</b></li>
                  <li className="flex justify-between"><span className="text-slate-400">Validation macro-F1</span><b className="font-medium text-white">{model.metrics.validation_macro_f1.toFixed(4)}</b></li>
                  <li className="flex justify-between"><span className="text-slate-400">KDDTest+ accuracy</span><b className="font-medium text-white">{pct(model.metrics.kddtest_accuracy, 2)}</b></li>
                  <li className="flex justify-between"><span className="text-slate-400">KDDTest+ macro-F1</span><b className="font-medium text-white">{model.metrics.kddtest_macro_f1.toFixed(4)}</b></li>
                </ul>
                <div className="mt-6 mb-2 text-xs text-slate-500">KDDTest+ rows per class</div>
                <ul className="space-y-1.5 text-sm">
                  {CLASSES.map((c) => (
                    <li key={c} className="flex items-center gap-2" title={CLASS_META[c].desc}>
                      <ClassDot cls={c} />
                      <span className="flex-1 text-slate-300">{c}</span>
                      <span className="text-xs text-slate-400 [font-variant-numeric:tabular-nums]">{model.test_class_counts[c].toLocaleString("en-US")}</span>
                    </li>
                  ))}
                </ul>
              </GlowCard>
            </div>
          )}
        </div>
      </section>

      <footer className="border-t border-white/5 px-4 py-8 text-center text-xs text-slate-500 sm:px-8">
        Prototype for the BMU Machine Learning project · NSL-KDD (Tavallaee et al., 2009) · local use only
      </footer>
    </div>
  );
}

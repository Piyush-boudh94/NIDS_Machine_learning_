// Full KDDTest+ evaluation, recomputed by the backend from the pickle at start-up (cached on disk).

import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { api, pct } from "@/lib/api";
import type { Evaluation, ModelInfo } from "@/lib/api";
import { CardTitle, GlowCard } from "@/components/ui/interactive-tech-stack-bento-grid-with-hover-effects";
import { ConfusionMatrix, PerClassTable, StatTile } from "@/components/metrics-view";

function Bar({ label, value, note }: { label: string; value: number | null; note: string }) {
  return (
    <div>
      <div className="mb-1 flex justify-between text-sm">
        <span className="text-slate-300">{label}</span>
        <span className="font-medium text-white [font-variant-numeric:tabular-nums]">{pct(value)}</span>
      </div>
      <div className="relative h-2.5 overflow-hidden rounded-full bg-white/[0.06]">
        <span className="tb-grow absolute inset-y-0 left-0 rounded-full bg-indigo-300" style={{ width: `${(value ?? 0) * 100}%` }} />
      </div>
      <div className="mt-1 text-[11px] text-slate-500">{note}</div>
    </div>
  );
}

export default function EvaluationPanel({ model }: { model: ModelInfo | null }) {
  const [ev, setEv] = useState<Evaluation | null>(null);

  useEffect(() => {
    let alive = true;
    let timer = 0;
    const poll = async () => {
      try {
        const e = await api.evaluation();
        if (!alive) return;
        setEv(e);
        if (e.status === "running") timer = window.setTimeout(poll, 1000);
      } catch {
        if (alive) timer = window.setTimeout(poll, 2000);
      }
    };
    poll();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, []);

  const ready = ev?.status === "ready" ? ev : null;
  const sv = ready?.seen_vs_unseen;

  return (
    <section id="evaluation" className="w-full scroll-mt-20 px-4 py-12 sm:px-8">
      <div className="mx-auto max-w-6xl">
        <div className="mb-8 max-w-2xl">
          <p className="mb-3 text-xs font-medium uppercase tracking-[0.2em] text-cyan-300">Evaluation</p>
          <h2 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">All 22,544 KDDTest+ connections</h2>
          <p className="mt-3 text-slate-400">
            Recomputed by this server from the pickle, not copied from the notebook
            {ready ? ` (${ready.seconds}s on ${ready.device.split(" · ")[0]}${ready.from_cache ? ", cached" : ""})` : ""}.
            {model && ready && Math.abs(ready.accuracy - model.metrics.kddtest_accuracy) < 1e-4 && " It matches the saved metadata exactly."}
          </p>
        </div>

        {!ready ? (
          <GlowCard accent="cyan">
            <div className="flex items-center justify-center gap-2 py-16 text-sm text-slate-400">
              {ev?.status === "error" ? (
                <span className="text-rose-300">Evaluation failed: {ev.error}</span>
              ) : (
                <>
                  <Loader2 size={16} className="animate-spin" aria-hidden="true" /> Scoring the full test set…
                </>
              )}
            </div>
          </GlowCard>
        ) : (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-5">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:col-span-5">
              <StatTile label="Accuracy (5-class)" value={pct(ready.accuracy, 2)} note={model ? `validation ${pct(model.metrics.validation_accuracy, 2)}` : undefined} />
              <StatTile label="Macro-F1" value={ready.macro_f1.toFixed(3)} note={model ? `validation ${model.metrics.validation_macro_f1.toFixed(3)}` : undefined} />
              <StatTile label="Attack vs normal accuracy" value={pct(ready.binary.accuracy, 2)} note="SVM in Tavallaee et al. 2009: 69.52%" />
              <StatTile label="False-alarm rate" value={pct(ready.binary.false_alarm_rate, 1)} note="normal traffic flagged as attack" />
            </div>

            <GlowCard accent="cyan" className="lg:col-span-3">
              <CardTitle>Where the model is right and wrong</CardTitle>
              <ConfusionMatrix summary={ready} />
            </GlowCard>

            <GlowCard accent="indigo" className="lg:col-span-2">
              <CardTitle>Why test accuracy is lower than validation</CardTitle>
              <div className="space-y-5">
                {sv && (
                  <>
                    <Bar label="Attack types seen in training" value={sv.seen_flagged} note={`${sv.seen_attacks.toLocaleString("en-US")} attacks flagged as attacks`} />
                    <Bar label="17 types never seen in training" value={sv.unseen_flagged} note={`${sv.unseen_attacks.toLocaleString("en-US")} attacks (e.g. mscan, apache2, snmpguess) flagged as attacks`} />
                  </>
                )}
                <Bar label="Overall detection rate" value={ready.binary.detection_rate} note="share of all test attacks flagged" />
              </div>
              <p className="mt-5 text-xs leading-relaxed text-slate-500">
                On data like its training set the model reaches {model ? pct(model.metrics.validation_accuracy, 2) : "99.6%"}. KDDTest+ was built to be
                harder: it adds new attack types and shifts the R2L mix, which a supervised model cannot know about.
              </p>
            </GlowCard>

            <GlowCard accent="emerald" className="lg:col-span-5">
              <CardTitle>Per-class precision, recall and F1</CardTitle>
              <PerClassTable summary={ready} />
            </GlowCard>
          </div>
        )}
      </div>
    </section>
  );
}

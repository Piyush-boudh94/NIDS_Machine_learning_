// Shared result views: stat tiles, confusion matrix heatmap and the per-class table.

import { useState } from "react";
import { CLASS_META, CLASSES, pct } from "@/lib/api";
import type { Summary } from "@/lib/api";
import { ClassDot, cx } from "@/components/ui/interactive-tech-stack-bento-grid-with-hover-effects";

export function StatTile({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="rounded-2xl border border-white/[0.06] bg-white/[0.02] px-4 py-3">
      <div className="text-xs text-slate-500">{label}</div>
      <div className="mt-1 text-2xl font-semibold tracking-tight text-white [font-variant-numeric:tabular-nums]">{value}</div>
      {note && <div className="mt-0.5 text-[11px] text-slate-500">{note}</div>}
    </div>
  );
}

// Rows = true class, columns = predicted class. Shading = share of the row (recall), one hue.
export function ConfusionMatrix({ summary }: { summary: Summary }) {
  const [hover, setHover] = useState<[number, number] | null>(null);
  const m = summary.confusion;
  return (
    <div>
      <div className="mb-2 flex justify-between text-xs text-slate-500">
        <span>Confusion matrix · rows = true class, columns = predicted</span>
        <span className="text-slate-400">
          {hover
            ? `${CLASSES[hover[0]]} → ${CLASSES[hover[1]]}: ${m[hover[0]][hover[1]].toLocaleString("en-US")} (${pct(
                m[hover[0]][hover[1]] / Math.max(1, m[hover[0]].reduce((a, b) => a + b, 0))
              )} of ${CLASSES[hover[0]]})`
            : "hover a cell"}
        </span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[420px] border-separate border-spacing-[3px] text-xs">
          <thead>
            <tr>
              <th className="w-16" />
              {CLASSES.map((c) => (
                <th key={c} className="pb-1 font-medium text-slate-400">
                  <span className="inline-flex items-center gap-1"><ClassDot cls={c} className="h-1.5 w-1.5" />{c}</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {m.map((row, i) => {
              const total = Math.max(1, row.reduce((a, b) => a + b, 0));
              return (
                <tr key={CLASSES[i]}>
                  <th className="pr-2 text-left font-medium text-slate-400">
                    <span className="inline-flex items-center gap-1"><ClassDot cls={CLASSES[i]} className="h-1.5 w-1.5" />{CLASSES[i]}</span>
                  </th>
                  {row.map((v, j) => {
                    const share = v / total;
                    return (
                      <td
                        key={j}
                        onMouseEnter={() => setHover([i, j])}
                        onMouseLeave={() => setHover(null)}
                        className={cx(
                          "h-11 rounded-md text-center transition [font-variant-numeric:tabular-nums]",
                          hover && hover[0] === i && hover[1] === j && "ring-2 ring-white/70",
                          i === j ? "font-semibold" : ""
                        )}
                        style={{
                          background: `rgba(57, 135, 229, ${0.06 + share * 0.84})`,
                          color: share > 0.45 ? "#ffffff" : "#cbd5e1",
                        }}
                      >
                        {v.toLocaleString("en-US")}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="mt-2 flex items-center gap-2 text-[10px] text-slate-500">
        <span>0%</span>
        <span className="h-1.5 w-28 rounded-full" style={{ background: "linear-gradient(90deg, rgba(57,135,229,0.06), rgba(57,135,229,0.9))" }} />
        <span>100% of the true class</span>
      </div>
    </div>
  );
}

export function PerClassTable({ summary }: { summary: Summary }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[420px] text-sm">
        <thead>
          <tr className="text-left text-xs text-slate-500">
            <th className="pb-2 font-medium">Class</th>
            <th className="pb-2 font-medium">Precision</th>
            <th className="pb-2 font-medium">Recall</th>
            <th className="pb-2 font-medium">F1</th>
            <th className="pb-2 text-right font-medium">Support</th>
          </tr>
        </thead>
        <tbody>
          {summary.per_class.map((r) => (
            <tr key={r.cls} className="border-t border-white/5" title={CLASS_META[r.cls].desc}>
              <td className="py-2"><span className="inline-flex items-center gap-1.5 text-slate-200"><ClassDot cls={r.cls} />{r.cls}</span></td>
              {[r.precision, r.recall, r.f1].map((v, k) => (
                <td key={k} className="py-2 pr-3">
                  <div className="flex items-center gap-2">
                    <span className="w-10 text-xs text-slate-200 [font-variant-numeric:tabular-nums]">{r.support ? v.toFixed(2) : "–"}</span>
                    <span className="relative h-1.5 w-16 overflow-hidden rounded-full bg-white/[0.06]">
                      <span className="absolute inset-y-0 left-0 rounded-full bg-slate-300/70" style={{ width: `${v * 100}%` }} />
                    </span>
                  </div>
                </td>
              ))}
              <td className="py-2 text-right text-xs text-slate-400 [font-variant-numeric:tabular-nums]">{r.support.toLocaleString("en-US")}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

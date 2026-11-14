// Interactive bento grid with hover effects — adapted for the NIDS prototype.
// Original: "TechStackBento" (latency chart, deploy terminal, Lighthouse rings, requests/sec, tech stack).
// Here every card shows the real model: random KDDTest+ connections are classified live by the
// pickled 5-class SVM ensemble (Flask /api/stream), and the stack card shows the model pipeline.

import { useCallback, useEffect, useRef, useState } from "react";
import type { CSSProperties, MouseEvent, ReactNode, TouchEvent } from "react";
import { Binary, Cpu, Database, Filter, Layers, Orbit, Pause, Play, SlidersHorizontal, Sparkles, Vote } from "lucide-react";
import { api, CLASS_META, CLASSES, pct } from "@/lib/api";
import type { ClassName, ModelInfo, StreamBatch, StreamRow } from "@/lib/api";

/* ==========================================================================
   Types
   ========================================================================== */

export type Accent = "indigo" | "cyan" | "emerald" | "fuchsia" | "amber" | "rose";

interface Stage {
  id: string;
  name: string;
  tag: string;
  desc: string;
  rgb: string;
  icon: ReactNode;
}

interface TickPoint {
  flagged: number; // % of the batch the model flagged as an attack
  actual: number; // % of the batch that really is an attack
}

/* ==========================================================================
   Constants
   ========================================================================== */

const ACCENTS: Record<Accent, string> = {
  indigo: "129, 140, 248",
  cyan: "34, 211, 238",
  emerald: "52, 211, 153",
  fuchsia: "232, 121, 249",
  amber: "251, 191, 36",
  rose: "251, 113, 133",
};

const GRID_IMAGE =
  "linear-gradient(rgba(255,255,255,0.08) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.08) 1px, transparent 1px)";

const SERIES_LENGTH = 40; // batches kept in the traffic chart
const TICK_MS = 1500; // pause between live batches
const BATCH_SIZE = 24; // connections classified per batch
const TERM_VISIBLE = 11; // log lines shown at once

const ICON_PROPS = { size: 26, strokeWidth: 1.7, "aria-hidden": true } as const;

const STAGES: Stage[] = [
  {
    id: "data", name: "NSL-KDD", tag: "41 features",
    desc: "KDDTrain+ (125,973 rows) for training, KDDTest+ (22,544 rows, 17 unseen attack types) used once for testing",
    rgb: "129, 140, 248", icon: <Database {...ICON_PROPS} />,
  },
  {
    id: "derive", name: "Derived", tag: "+8 features",
    desc: "total_bytes, src_dst_log_ratio, zero_payload, serror/rerror means, content_activity, two service/host ratios",
    rgb: "232, 121, 249", icon: <Sparkles {...ICON_PROPS} />,
  },
  {
    id: "select", name: "Selection", tag: "49 → 35",
    desc: "Drop features with mutual information < 0.001; keep the highest-MI member of each |r| > 0.95 group",
    rgb: "251, 191, 36", icon: <Filter {...ICON_PROPS} />,
  },
  {
    id: "scale", name: "log1p + Scaler", tag: "StandardScaler",
    desc: "log1p tames heavy-tailed byte/count columns, then StandardScaler; fitted on training rows only, inside the pipeline",
    rgb: "52, 211, 153", icon: <SlidersHorizontal {...ICON_PROPS} />,
  },
  {
    id: "onehot", name: "One-hot", tag: "116 inputs",
    desc: "protocol_type, service and flag become indicator columns (unknown categories are ignored safely)",
    rgb: "34, 211, 238", icon: <Binary {...ICON_PROPS} />,
  },
  {
    id: "svm", name: "RBF SVM", tag: "C=3 · γ=0.03",
    desc: "Grid-searched with 5-fold stratified CV on macro-F1; one-vs-one multi-class, soft margin C acts as regularisation",
    rgb: "96, 165, 250", icon: <Orbit {...ICON_PROPS} />,
  },
  {
    id: "bag", name: "Under-bagging", tag: "10 members",
    desc: "Each member sees ALL rare R2L/U2R rows plus a different 1/10 slice of Normal/DoS/Probe; together they use every row",
    rgb: "251, 113, 133", icon: <Layers {...ICON_PROPS} />,
  },
  {
    id: "vote", name: "Majority vote", tag: "5 classes",
    desc: "The 10 members vote; the most-voted class wins. Vote share doubles as a confidence signal in this prototype",
    rgb: "226, 232, 240", icon: <Vote {...ICON_PROPS} />,
  },
];

/* ==========================================================================
   Helpers
   ========================================================================== */

export function cx(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(" ");
}

const clamp = (n: number, min: number, max: number) => Math.min(Math.max(n, min), max);

export function useAnimatedNumber(target: number, duration = 700): number {
  const [value, setValue] = useState(target);
  const current = useRef(target);

  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      current.current = target;
      setValue(target);
      return;
    }
    const from = current.current;
    const start = performance.now();
    let frame = 0;
    const tick = (now: number) => {
      const t = clamp((now - start) / duration, 0, 1); // clamp both ends: rAF time can precede start
      const eased = 1 - Math.pow(1 - t, 3);
      current.current = from + (target - from) * eased;
      setValue(current.current);
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target, duration]);

  return value;
}

function toSmoothPath(points: Array<{ x: number; y: number }>): string {
  return points.reduce((d, p, i) => {
    if (i === 0) return `M ${p.x} ${p.y}`;
    const prev = points[i - 1];
    const mid = (prev.x + p.x) / 2;
    return `${d} C ${mid} ${prev.y}, ${mid} ${p.y}, ${p.x} ${p.y}`;
  }, "");
}


/* ==========================================================================
   GlowCard: the shell every box uses (unchanged behaviour from the original)
   ========================================================================== */

export function GlowCard({
  accent,
  className = "",
  children,
  id,
}: {
  accent: Accent;
  className?: string;
  children: ReactNode;
  id?: string;
}) {
  const [pos, setPos] = useState({ x: 0, y: 0 });
  const [active, setActive] = useState(false);
  const rgb = ACCENTS[accent];

  const moveTo = (clientX: number, clientY: number, el: HTMLElement) => {
    const rect = el.getBoundingClientRect();
    setPos({ x: clientX - rect.left, y: clientY - rect.top });
  };
  const handleMouseMove = (e: MouseEvent<HTMLDivElement>) => moveTo(e.clientX, e.clientY, e.currentTarget);
  const handleTouch = (e: TouchEvent<HTMLDivElement>) => {
    const touch = e.touches[0];
    if (touch) {
      moveTo(touch.clientX, touch.clientY, e.currentTarget);
      setActive(true);
    }
  };
  const gridMask = `radial-gradient(220px circle at ${pos.x}px ${pos.y}px, black, transparent 75%)`;

  return (
    <div
      id={id}
      onMouseMove={handleMouseMove}
      onMouseEnter={() => setActive(true)}
      onMouseLeave={() => setActive(false)}
      onTouchStart={handleTouch}
      onTouchMove={handleTouch}
      onTouchEnd={() => setActive(false)}
      onFocus={() => setActive(true)}
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setActive(false);
      }}
      className={cx("relative rounded-3xl", className)}
    >
      <div aria-hidden="true" className="absolute inset-0 rounded-3xl bg-white/10" />
      <div
        aria-hidden="true"
        className={cx("absolute inset-0 rounded-3xl transition-opacity duration-500", active ? "opacity-100" : "opacity-0")}
        style={{ background: `radial-gradient(240px circle at ${pos.x}px ${pos.y}px, rgba(${rgb}, 0.95), transparent 70%)` }}
      />
      <div aria-hidden="true" className="absolute inset-px overflow-hidden rounded-[23px] bg-[#0b0d15]">
        <div
          className={cx("absolute inset-0 transition-opacity duration-500", active ? "opacity-100" : "opacity-0")}
          style={{ background: `radial-gradient(380px circle at ${pos.x}px ${pos.y}px, rgba(${rgb}, 0.14), transparent 65%)` }}
        />
        <div
          className={cx("absolute inset-0 transition-opacity duration-500", active ? "opacity-100" : "opacity-0")}
          style={{ backgroundImage: GRID_IMAGE, backgroundSize: "26px 26px", maskImage: gridMask, WebkitMaskImage: gridMask }}
        />
      </div>
      <div className="relative z-10 flex h-full flex-col p-5 sm:p-6">{children}</div>
    </div>
  );
}

export function CardTitle({ children, right }: { children: ReactNode; right?: ReactNode }) {
  return (
    <div className="mb-4 flex items-center justify-between gap-3">
      <h3 className="text-sm font-medium text-slate-300">{children}</h3>
      {right}
    </div>
  );
}

export function LiveBadge({ paused = false }: { paused?: boolean }) {
  return (
    <span className={cx("flex items-center gap-1.5 text-xs", paused ? "text-slate-500" : "text-emerald-300")}>
      <span className={cx("h-1.5 w-1.5 rounded-full", paused ? "bg-slate-500" : "tb-pulse bg-emerald-400")} />
      {paused ? "Paused" : "Live"}
    </span>
  );
}

export function ClassDot({ cls, className = "h-2 w-2" }: { cls: ClassName; className?: string }) {
  return <span aria-hidden="true" className={cx("shrink-0 rounded-full", className)} style={{ background: CLASS_META[cls].hex }} />;
}

/* ==========================================================================
   Live stream state (one poller feeds all the live cards)
   ========================================================================== */

interface LiveState {
  series: TickPoint[];
  log: StreamRow[];
  predicted: Record<ClassName, number>;
  actual: Record<ClassName, number>;
  correct: number;
  total: number;
  rates: number[]; // connections per second for each batch
  lastMs: number;
  device: string;
  error: string | null;
}

const zeroCounts = () => Object.fromEntries(CLASSES.map((c) => [c, 0])) as Record<ClassName, number>;

function useLiveStream(paused: boolean) {
  const [state, setState] = useState<LiveState>({
    series: [], log: [], predicted: zeroCounts(), actual: zeroCounts(), correct: 0, total: 0,
    rates: [], lastMs: 0, device: "", error: null,
  });

  const absorb = useCallback((b: StreamBatch) => {
    setState((s) => {
      const predicted = { ...s.predicted };
      const actual = { ...s.actual };
      let correct = 0, flagged = 0, attacks = 0;
      for (const r of b.rows) {
        predicted[r.predicted] += 1;
        if (r.true_class) actual[r.true_class] += 1;
        if (r.true_class === r.predicted) correct += 1;
        if (r.predicted !== "Normal") flagged += 1;
        if (r.true_class && r.true_class !== "Normal") attacks += 1;
      }
      const n = b.rows.length;
      return {
        series: [...s.series, { flagged: (100 * flagged) / n, actual: (100 * attacks) / n }].slice(-SERIES_LENGTH),
        log: [...s.log, ...b.rows].slice(-60),
        predicted, actual,
        correct: s.correct + correct,
        total: s.total + n,
        rates: [...s.rates, n / Math.max(b.ms / 1000, 1e-3)].slice(-16),
        lastMs: b.ms,
        device: b.device,
        error: null,
      };
    });
  }, []);

  useEffect(() => {
    if (paused) return;
    let alive = true;
    let timer = 0;
    const loop = async () => {
      try {
        const b = await api.stream(BATCH_SIZE);
        if (alive) absorb(b);
      } catch (e) {
        if (alive) setState((s) => ({ ...s, error: (e as Error).message }));
      }
      if (alive) timer = window.setTimeout(loop, TICK_MS);
    };
    loop();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [paused, absorb]);

  return state;
}

/* ==========================================================================
   Card 1: Live traffic (large) — was "Server latency"
   ========================================================================== */

function TrafficCard({ live, paused, onToggle }: { live: LiveState; paused: boolean; onToggle: () => void }) {
  const [hover, setHover] = useState<number | null>(null);
  const series = live.series;
  const latest = series.length ? series[series.length - 1].flagged : 0;
  const animatedLatest = useAnimatedNumber(latest, 500);
  const avgFlagged = series.length ? series.reduce((a, p) => a + p.flagged, 0) / series.length : 0;
  const liveAcc = live.total ? live.correct / live.total : 0;

  const toPoints = (key: keyof TickPoint) =>
    series.map((p, i) => ({ x: series.length > 1 ? (i / (series.length - 1)) * 100 : 50, y: 95 - (p[key] / 100) * 85 }));
  const flaggedPts = toPoints("flagged");
  const actualPts = toPoints("actual");
  const ready = series.length >= 2;
  const line = ready ? toSmoothPath(flaggedPts) : "";
  const area = ready ? `${line} L 100 100 L 0 100 Z` : "";
  const actualLine = ready ? toSmoothPath(actualPts) : "";
  const shown = hover ?? series.length - 1;

  const handleChartMove = (e: MouseEvent<HTMLDivElement>) => {
    if (!ready) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = clamp((e.clientX - rect.left) / rect.width, 0, 1);
    setHover(Math.round(ratio * (series.length - 1)));
  };

  return (
    <GlowCard accent="indigo" className="min-h-[440px] sm:col-span-2 lg:row-span-2">
      <CardTitle
        right={
          <div className="flex items-center gap-3">
            <LiveBadge paused={paused} />
            <button
              type="button"
              onClick={onToggle}
              className="flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] px-2 py-1 text-xs text-slate-300 transition hover:bg-white/[0.08] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-300"
            >
              {paused ? <Play size={12} aria-hidden="true" /> : <Pause size={12} aria-hidden="true" />}
              {paused ? "Resume" : "Pause"}
            </button>
          </div>
        }
      >
        Live traffic · KDDTest+ connections
      </CardTitle>

      <div className="mb-3 flex flex-wrap items-end gap-x-5 gap-y-2">
        <div className="flex items-end gap-1.5">
          <span className="text-5xl font-semibold leading-none tracking-tight text-white [font-variant-numeric:tabular-nums]">
            {Math.round(animatedLatest)}
          </span>
          <span className="mb-1 text-sm text-slate-500">% flagged as attack</span>
        </div>
        <div className="mb-1 flex gap-4 text-xs text-slate-400">
          <span>
            avg <b className="font-medium text-slate-200">{avgFlagged.toFixed(0)}%</b>
          </span>
          <span>
            live accuracy <b className="font-medium text-slate-200">{pct(liveAcc)}</b>
          </span>
          <span>
            seen <b className="font-medium text-slate-200">{live.total.toLocaleString("en-US")}</b>
          </span>
        </div>
      </div>

      <div className="mb-1 flex gap-4 text-[11px] text-slate-400">
        <span className="flex items-center gap-1.5">
          <span className="h-0.5 w-4 rounded bg-indigo-300" aria-hidden="true" /> Flagged by model
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-0 w-4 border-t-2 border-dashed border-slate-400" aria-hidden="true" /> Actually attacks
        </span>
      </div>

      <div className="relative min-h-[130px] flex-1 cursor-crosshair" onMouseMove={handleChartMove} onMouseLeave={() => setHover(null)}>
        {!ready && (
          <div className="absolute inset-0 flex items-center justify-center text-xs text-slate-500">
            {live.error ? `Backend not reachable: ${live.error}` : "Waiting for the first batches…"}
          </div>
        )}
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 h-full w-full overflow-visible" role="img" aria-label="Share of each batch flagged as attack versus the true share">
          <defs>
            <linearGradient id="tb-lat-fill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#818cf8" stopOpacity="0.32" />
              <stop offset="100%" stopColor="#818cf8" stopOpacity="0" />
            </linearGradient>
          </defs>
          {[25, 50, 75].map((y) => (
            <line key={y} x1="0" x2="100" y1={y} y2={y} stroke="rgba(255,255,255,0.06)" strokeDasharray="3 4" vectorEffect="non-scaling-stroke" />
          ))}
          {ready && (
            <>
              <path d={area} fill="url(#tb-lat-fill)" />
              <path d={actualLine} fill="none" stroke="#94a3b8" strokeWidth="1.5" strokeDasharray="4 4" vectorEffect="non-scaling-stroke" />
              <path d={line} fill="none" stroke="#a5b4fc" strokeWidth="2" strokeLinecap="round" vectorEffect="non-scaling-stroke" style={{ filter: "drop-shadow(0 0 6px rgba(129,140,248,0.7))" }} />
            </>
          )}
          {ready && hover !== null && (
            <line x1={flaggedPts[hover].x} x2={flaggedPts[hover].x} y1="0" y2="100" stroke="rgba(165,180,252,0.45)" strokeDasharray="3 3" vectorEffect="non-scaling-stroke" />
          )}
        </svg>
        {ready && (
          <span
            aria-hidden="true"
            className="pointer-events-none absolute h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-indigo-200 bg-indigo-500 shadow-[0_0_12px_rgba(129,140,248,0.9)]"
            style={{ left: `${flaggedPts[shown].x}%`, top: `${flaggedPts[shown].y}%` }}
          />
        )}
        {ready && hover !== null && (
          <div
            aria-hidden="true"
            className="pointer-events-none absolute -translate-x-1/2 -translate-y-full whitespace-nowrap rounded-lg border border-white/10 bg-[#161a2b]/95 px-2.5 py-1.5 text-xs shadow-xl backdrop-blur-md"
            style={{ left: `clamp(60px, ${flaggedPts[hover].x}%, calc(100% - 60px))`, top: `calc(${flaggedPts[hover].y}% - 14px)` }}
          >
            <div className="text-slate-400">batch {series.length - hover === 1 ? "now" : `${series.length - 1 - hover} ago`}</div>
            <div className="font-medium text-white">flagged {series[hover].flagged.toFixed(0)}%</div>
            <div className="text-slate-300">actual {series[hover].actual.toFixed(0)}%</div>
          </div>
        )}
      </div>

      <div className="mt-2 flex justify-between text-[11px] text-slate-500">
        <span>{SERIES_LENGTH} batches ago</span>
        <span>now · {BATCH_SIZE} connections / batch</span>
      </div>

      {/* Session totals per class (was: region pings) */}
      <ul className="mt-4 grid grid-cols-1 gap-x-6 gap-y-1 sm:grid-cols-2">
        {CLASSES.map((c) => (
          <li key={c} className="flex items-center gap-3 rounded-lg px-2 py-1.5 text-sm transition-colors duration-200 hover:bg-white/[0.05]" title={CLASS_META[c].desc}>
            <ClassDot cls={c} />
            <span className="flex-1 text-slate-300">{c}</span>
            <span className="text-xs text-slate-400 [font-variant-numeric:tabular-nums]">
              <b className="font-medium text-slate-100">{live.predicted[c]}</b> predicted · {live.actual[c]} actual
            </span>
          </li>
        ))}
      </ul>
    </GlowCard>
  );
}

/* ==========================================================================
   Card 2: Detection log (tall) — was the deploy terminal
   ========================================================================== */

function DetectionLogCard({ live }: { live: LiveState }) {
  const visible = live.log.slice(-TERM_VISIBLE);
  const firstKey = live.total - visible.length;

  return (
    <GlowCard accent="fuchsia" className="min-h-[360px] sm:col-span-2 lg:col-span-1 lg:row-span-2">
      <CardTitle
        right={
          <span className="flex items-center gap-1.5" aria-hidden="true">
            <span className="h-2.5 w-2.5 rounded-full bg-rose-400/80" />
            <span className="h-2.5 w-2.5 rounded-full bg-amber-400/80" />
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-400/80" />
          </span>
        }
      >
        ids.log
      </CardTitle>

      <div
        className="flex flex-1 flex-col justify-end gap-1.5 overflow-hidden rounded-xl border border-white/5 bg-black/30 p-3 font-mono text-[11px] leading-relaxed"
        aria-label="Detection log"
        role="log"
      >
        {visible.length === 0 && <span className="text-slate-500">$ waiting for traffic…</span>}
        {visible.map((r, i) => {
          const ok = r.true_class === r.predicted;
          return (
            <div key={firstKey + i} className="tb-slide flex gap-2">
              <span className={cx("w-3 shrink-0 text-center", ok ? "text-emerald-300" : "text-rose-300")} aria-label={ok ? "correct" : "wrong"}>
                {ok ? "✓" : "✗"}
              </span>
              <span className="min-w-0 flex-1 truncate text-slate-400" title={`${r.protocol_type}/${r.service} ${r.flag}`}>
                {r.service}
              </span>
              <span className="flex shrink-0 items-center gap-1 text-slate-100">
                <ClassDot cls={r.predicted} className="h-1.5 w-1.5" />
                {r.predicted}
              </span>
              <span className="w-[80px] shrink-0 truncate text-right text-slate-500" title={r.attack}>
                {r.unseen ? <span className="text-amber-300">new·</span> : null}
                {r.attack}
              </span>
            </div>
          );
        })}
      </div>
      <p className="mt-3 text-[11px] text-slate-500">
        ✓/✗ = prediction vs. true label · <span className="text-amber-300">new·</span> = attack type never seen in training
      </p>
    </GlowCard>
  );
}

/* ==========================================================================
   Card 3: Model scores (small) — was Lighthouse
   ========================================================================== */

function ScoresCard({ model }: { model: ModelInfo | null }) {
  const radius = 20;
  const circumference = 2 * Math.PI * radius;
  const m = model?.metrics;
  const items = m
    ? [
        { label: "Val acc", score: m.validation_accuracy },
        { label: "Val F1", score: m.validation_macro_f1 },
        { label: "Test acc", score: m.kddtest_accuracy },
        { label: "Test F1", score: m.kddtest_macro_f1 },
      ]
    : [];

  return (
    <GlowCard accent="emerald" className="min-h-[210px]">
      <CardTitle>Saved model scores</CardTitle>
      <div className="flex flex-1 items-center justify-between gap-1">
        {items.map((item) => (
          <div key={item.label} className="group flex flex-col items-center gap-2" title={`${item.label}: ${(item.score * 100).toFixed(2)}%`}>
            <div className="relative h-14 w-14">
              <svg viewBox="0 0 50 50" className="h-full w-full -rotate-90" aria-hidden="true">
                <circle cx="25" cy="25" r={radius} fill="none" stroke="rgba(255,255,255,0.08)" strokeWidth="4" />
                <circle
                  cx="25" cy="25" r={radius} fill="none" stroke="#34d399" strokeWidth="4" strokeLinecap="round"
                  strokeDasharray={circumference}
                  className="tb-ring transition-[filter] duration-300 group-hover:[filter:drop-shadow(0_0_5px_#34d399)]"
                  style={{ "--from": `${circumference}`, "--to": `${circumference * (1 - item.score)}` } as CSSProperties}
                />
              </svg>
              <span className="absolute inset-0 flex items-center justify-center text-[13px] font-semibold text-white">
                {(item.score * 100).toFixed(item.score > 0.99 ? 1 : 0)}
              </span>
            </div>
            <span className="text-[11px] text-slate-500">{item.label}</span>
          </div>
        ))}
        {!m && <span className="text-xs text-slate-500">Loading metadata…</span>}
      </div>
      <p className="mt-2 text-[11px] text-slate-500">Val = held-out 20% of KDDTrain+ · Test = KDDTest+ (incl. unseen attacks)</p>
    </GlowCard>
  );
}

/* ==========================================================================
   Card 4: Throughput (small) — was Requests / sec
   ========================================================================== */

function ThroughputCard({ live }: { live: LiveState }) {
  const latest = live.rates.length ? live.rates[live.rates.length - 1] : 0;
  const animated = useAnimatedNumber(latest, 600);
  const max = Math.max(1, ...live.rates);
  const isGpu = live.device.startsWith("GPU");

  return (
    <GlowCard accent="cyan" className="min-h-[210px]">
      <CardTitle right={<span className="flex items-center gap-1 text-[11px] text-cyan-300"><Cpu size={12} aria-hidden="true" />{isGpu ? "GPU" : live.device ? "CPU" : "…"}</span>}>
        Connections / sec
      </CardTitle>
      <div className="text-4xl font-semibold leading-none tracking-tight text-white [font-variant-numeric:tabular-nums]">
        {Math.round(animated).toLocaleString("en-US")}
      </div>
      <div className="mt-1 text-[11px] text-slate-500">
        {live.lastMs ? `${live.lastMs.toFixed(0)} ms per batch of ${BATCH_SIZE} · 10 SVMs each` : "measuring…"}
      </div>
      <div className="mt-auto flex h-12 items-end gap-1" aria-hidden="true">
        {live.rates.map((v, i) => (
          <span
            key={i}
            className={cx(
              "flex-1 rounded-sm transition-all duration-700 ease-out",
              i === live.rates.length - 1 ? "bg-cyan-300 shadow-[0_0_10px_rgba(103,232,249,0.8)]" : "bg-cyan-400/30"
            )}
            style={{ height: `${Math.max((v / max) * 100, 8)}%` }}
          />
        ))}
      </div>
    </GlowCard>
  );
}

/* ==========================================================================
   Card 5: Model pipeline (wide) — was the tech stack badges
   ========================================================================== */

function PipelineCard() {
  const [activeId, setActiveId] = useState<string | null>(null);
  const active = STAGES.find((t) => t.id === activeId);

  return (
    <GlowCard accent="amber" className="min-h-[210px] sm:col-span-2 lg:col-span-4">
      <CardTitle>Model pipeline · raw connection → class</CardTitle>
      <ol className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
        {STAGES.map((s, i) => {
          const on = s.id === activeId;
          return (
            <li key={s.id}>
              <button
                type="button"
                onMouseEnter={() => setActiveId(s.id)}
                onMouseLeave={() => setActiveId(null)}
                onFocus={() => setActiveId(s.id)}
                onBlur={() => setActiveId(null)}
                aria-label={`Step ${i + 1}: ${s.name}, ${s.tag}`}
                className="flex w-full flex-col items-center gap-1.5 rounded-2xl border px-2 py-3 transition-all duration-300 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300"
                style={{
                  color: on ? `rgb(${s.rgb})` : "#94a3b8",
                  borderColor: on ? `rgba(${s.rgb}, 0.55)` : "rgba(255,255,255,0.08)",
                  background: on ? `rgba(${s.rgb}, 0.1)` : "rgba(255,255,255,0.03)",
                  transform: on ? "translateY(-3px)" : "translateY(0)",
                  boxShadow: on ? `0 10px 30px -10px rgba(${s.rgb}, 0.5)` : "none",
                }}
              >
                {s.icon}
                <span className={cx("text-xs font-medium transition-colors duration-300", on ? "text-white" : "text-slate-300")}>{s.name}</span>
                <span className="text-[10px] text-slate-500">{s.tag}</span>
              </button>
            </li>
          );
        })}
      </ol>
      <p className="mt-4 min-h-[20px] text-sm text-slate-400" aria-live="polite">
        {active ? (
          <span key={active.id} className="tb-fade">{active.desc}</span>
        ) : (
          "Hover or tab to a stage to see what it does."
        )}
      </p>
    </GlowCard>
  );
}

/* ==========================================================================
   Shared keyframes (component-scoped, no tailwind.config changes needed)
   ========================================================================== */

export function BentoStyles() {
  return (
    <style>{`
      @keyframes tb-pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
      .tb-pulse { animation: tb-pulse 1.6s ease-in-out infinite; }
      @keyframes tb-slide { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
      .tb-slide { animation: tb-slide 0.3s ease both; }
      @keyframes tb-ring { from { stroke-dashoffset: var(--from); } to { stroke-dashoffset: var(--to); } }
      .tb-ring { animation: tb-ring 1.2s cubic-bezier(0.4, 0, 0.2, 1) both; }
      @keyframes tb-fade { from { opacity: 0; transform: translateY(3px); } to { opacity: 1; transform: translateY(0); } }
      .tb-fade { display: inline-block; animation: tb-fade 0.3s ease both; }
      @keyframes tb-grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
      .tb-grow { transform-origin: left; animation: tb-grow 0.6s cubic-bezier(0.4, 0, 0.2, 1) both; }
      @media (prefers-reduced-motion: reduce) {
        .tb-pulse, .tb-slide, .tb-ring, .tb-fade, .tb-grow { animation: none; }
      }
    `}</style>
  );
}

/* ==========================================================================
   Main component
   ========================================================================== */

export default function NidsBento({ model: modelProp }: { model?: ModelInfo | null }) {
  const [paused, setPaused] = useState(false);
  const [ownModel, setOwnModel] = useState<ModelInfo | null>(null);
  const live = useLiveStream(paused);

  // When used on its own (demo.tsx) the component fetches the model metadata itself
  useEffect(() => {
    if (modelProp === undefined) api.model().then(setOwnModel).catch(() => undefined);
  }, [modelProp]);
  const model = modelProp ?? ownModel;

  return (
    <>
      <BentoStyles />
      <section id="live" className="w-full scroll-mt-20 px-4 py-12 text-slate-200 sm:px-8">
        <div className="mx-auto max-w-6xl">
          <div className="mb-8 max-w-2xl">
            <p className="mb-3 text-xs font-medium uppercase tracking-[0.2em] text-amber-300">Live monitor</p>
            <h2 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">The saved model, classifying traffic in real time</h2>
            <p className="mt-3 text-slate-400">
              Every {TICK_MS / 1000}s the backend draws {BATCH_SIZE} random connections from KDDTest+ and runs them through
              the pickled 10-member SVM ensemble. True labels are only used to score the predictions.
            </p>
          </div>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:auto-rows-[minmax(210px,auto)] lg:grid-cols-4">
            <TrafficCard live={live} paused={paused} onToggle={() => setPaused((p) => !p)} />
            <DetectionLogCard live={live} />
            <ScoresCard model={model} />
            <ThroughputCard live={live} />
            <PipelineCard />
          </div>
        </div>
      </section>
    </>
  );
}

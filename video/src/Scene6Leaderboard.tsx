import React from "react";
import { results as timing } from "./cues.json";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { at, C, ease, gradient, italic, line, mono, percent, seed, smooth, type, Wipe } from "./theme";
import { rl, sft, rl_direct as direct, base } from "./evidence.json";

const internal = [
  {
    name: "Kernel-SLM RL",
    mode: "Best@5",
    score: rl,
    detail: `Pass@1 ${rl.l1.pass1} · Compile ${rl.l1.compile}`,
  },
  {
    name: "Kernel-SLM SFT",
    mode: "k=1",
    score: sft,
    detail: `L1 Fast_1.0 ${sft.l1.fast}`,
  },
  {
    name: "Kernel-SLM RL Direct",
    mode: "k=1",
    score: direct,
    detail: `Compile ${direct.l1.compile} · L1 Fast_1.0 ${direct.l1.fast}`,
  },
  {
    name: "Qwen3-8B Base",
    mode: "k=1",
    score: base,
    detail: `Compile ${base.l1.compile} · No kernel to test`,
  },
];

// Keep published anchors outside the A100 ranking. Their L1 metrics differ.
const paper = "2025 paper · L40S Eager · No D1–D4 · k=1";
const anchors = [
  {
    name: "Meta KernelLLM (8B)",
    protocol: "KernelBench-Triton L1 · k=1",
    metric: "Triton L1",
    l1: 20.2,
    l2: null,
  },
  { name: "GPT-4o", protocol: paper, metric: "Fast_1.0", l1: 4, l2: 5 },
  { name: "Llama-3.1-405B", protocol: paper, metric: "Fast_1.0", l1: 3, l2: 0 },
];
const grid = (tracks: string): React.CSSProperties => ({
  display: "grid",
  gridTemplateColumns: tracks,
  alignItems: "center",
  whiteSpace: "nowrap",
});
const rows = grid("451px 148px 550px 177px 196px 198px");
const peers = grid("326px 530px 164px 535px 165px");
// Each protocol keeps its own columns, with the same pixels per L1 percentage point.
const trackWidth = 426;
const barWidth = (value: number) => (trackWidth * value) / 30;
const heading = { ...mono(20, C.dim), letterSpacing: ".015em" };
const right: React.CSSProperties = { textAlign: "right" };
const Bar: React.FC<{ n: number; p: number; ours: boolean }> = ({ n, p, ours }) => (
  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
    <div style={{ width: trackWidth }}>
      {n > 0 && (
        <div
          style={{
            height: ours ? 18 : 13,
            width: barWidth(n) * p,
            background: ours ? gradient : "#66758F",
          }}
        />
      )}
    </div>
    <span style={mono(ours ? 30 : 26, ours ? C.ink : C.secondary)}>{percent(n)}</span>
  </div>
);

const Table: React.FC = () => {
  const f = useCurrentFrame();
  // Preserve the completed chart for 75 frames before the credit sequence.
  const exit = smooth(f, timing.complete + timing.read, timing.exit);
  return (
    <AbsoluteFill style={{ opacity: 1 - exit, transform: `translateY(${-exit * 28}px)` }}>
      <Wipe start={0} duration={27} style={{ ...at(98, 71), ...type(74) }}>
        KernelBench-<span style={italic}>Verified</span>
      </Wipe>
      <Wipe start={6} style={{ ...at(100, 95), width: 1720, ...mono(24, C.light), ...right }}>
        A100 TF32 + D1–D4
      </Wipe>
      <div style={{ ...at(100, 174), width: 1720 }}>
        <div style={{ ...rows, ...heading, opacity: ease(f, 7, 23), marginBottom: 14 }}>
          <span>Model</span>
          <span>Sampling</span>
          <span>L1 Verified</span>
          <span style={right}>L2 Verified</span>
          <span style={right}>L2 Fast_1.0</span>
          <span style={right}>L2 GMSR¹</span>
        </div>
        <div
          style={{
            ...at(599 + barWidth(sft.l1.verified), 42),
            height: 384,
            borderLeft: "2px dotted #A2B6EC",
            opacity: ease(f, 36, 48) * 0.38,
          }}
        />
        {internal.map(({ name, mode, detail, score }, i) => {
          const start = timing.internal[i];
          const p = ease(f, start, 24);
          const ours = score !== base;
          return (
            <div
              key={name}
              style={{
                ...rows,
                height: 96,
                borderTop: line,
                opacity: Math.min(1, p * 1.5),
                transform: `translateY(${(1 - p) * 16}px)`,
              }}
            >
              <div>
                <div style={{ fontSize: 28, fontWeight: 500, letterSpacing: "-.035em", marginBottom: 3 }}>
                  {name} {ours && <span style={{ ...mono(19, C.light), marginLeft: 6 }}>(8B · Ours)</span>}
                </div>
                <div style={mono(20, C.dim)}>{detail}</div>
              </div>
              <span style={mono(23, ours ? C.ink : C.secondary)}>{mode}</span>
              <Bar
                n={score.l1.verified}
                p={ease(f, start + timing.barLead, timing.barDuration)}
                ours={ours}
              />
              {[
                ours ? percent(score.l2.verified) : "—",
                ours ? score.l2.fast : "—",
                ours ? score.l2.gmsr : "—",
              ].map((value, j) => (
                <span key={j} style={{ ...mono(26, value === "—" ? "#737F94" : C.secondary), ...right }}>
                  {value}
                </span>
              ))}
            </div>
          );
        })}
        <div
          style={{
            ...peers,
            ...heading,
            marginTop: 40,
            marginBottom: 14,
            opacity: ease(f, timing.external[0] - 10, 22),
          }}
        >
          <span style={{ color: C.light }}>External results</span>
          <span>Published protocol</span>
          <span>Metric</span>
          <span>L1</span>
          <span style={right}>L2</span>
        </div>
        {anchors.map(({ name, protocol, metric, l1, l2 }, i) => {
          const start = timing.external[i];
          const p = ease(f, start, 22);
          return (
            <div
              key={name}
              style={{
                ...peers,
                borderTop: line,
                height: 70,
                opacity: p,
                transform: `translateY(${14 * (1 - p)}px)`,
              }}
            >
              <span style={{ fontSize: 26, letterSpacing: "-.021em", color: C.secondary }}>{name}</span>
              <span style={mono(21, C.secondary)}>{protocol}</span>
              <span style={mono(22)}>{metric}</span>
              <Bar n={l1} p={ease(f, start + timing.barLead, timing.barDuration)} ours={false} />
              <span style={{ ...mono(25), ...right }}>{l2 === null ? "—" : percent(l2)}</span>
            </div>
          );
        })}
        <div
          style={{
            borderTop: line,
            paddingTop: 27,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            opacity: ease(f, timing.complete - 29, 29),
          }}
        >
          <span style={{ fontSize: 26, color: C.secondary, letterSpacing: "-.022em" }}>
            2026 H200 frontier models score{" "}
            <span style={{ color: C.ink, fontWeight: 500 }}>77%–99% Best@5</span>
          </span>
          <span style={mono(20, C.dim)}>¹ GMSR on solved L2 tasks</span>
        </div>
      </div>
    </AbsoluteFill>
  );
};

const End: React.FC = () => {
  const f = useCurrentFrame();
  const credit = smooth(f, timing.credit, timing.creditFade);
  const end = smooth(f, timing.credit + timing.creditFade + timing.creditHold, timing.fade);
  return (
    <AbsoluteFill
      style={{
        opacity: 1 - end,
        textAlign: "center",
        transform: `translateY(${-53 - 12 * smooth(f, timing.title, 140)}px)`,
      }}
    >
      <svg style={at(0, 0)} width={1920} height={1080} opacity={ease(f, timing.signature, 34)}>
        {Array.from({ length: 210 }, (_, i) => {
          const c = Math.floor(i / 5) - 20.5,
            r = (i % 5) - 2;
          const p = ease(f, timing.signature + 1 + Math.abs(c) * 0.64, 34);
          const wave = c * 0.2 + (f - timing.signature - 26) * 0.035 + r * 0.35;
          const spread = 1 - p;
          return (
            <circle
              key={i}
              cx={960 + c * 15.1 + spread * (seed(i) - 0.5) * 530}
              cy={308 + r * 13 + Math.sin(wave) * 14 - spread * (seed(256 + i) - 0.5) * 370}
              r={2.8 + Math.sin(wave) * 0.65}
              fill={r === 0 ? C.light : C.blue}
              opacity={p * (0.23 + 0.72 * Math.pow(Math.cos(c * 0.071), 2))}
            />
          );
        })}
      </svg>
      <Wipe
        start={timing.title}
        duration={28}
        style={{ ...at(0, 438), width: 1920, ...type(142), letterSpacing: "-.052em" }}
      >
        Kernel-<span style={italic}>SLM</span>
      </Wipe>
      <div
        style={{ ...at(0, 555), width: 1920, ...type(60, C.blue), opacity: ease(f, timing.title + 7, 17) }}
      >
        ·
      </div>
      <Wipe
        start={timing.subtitle}
        duration={21}
        style={{ ...at(0, 625), width: 1920, fontSize: 39, letterSpacing: "-.032em" }}
      >
        Open-weight RLVR CUDA Specialist
      </Wipe>
      <Wipe
        start={timing.hardware}
        duration={21}
        style={{ ...at(0, 702), width: 1920, ...mono(25, C.secondary) }}
      >
        (Qwen3-8B · 1x A100)
      </Wipe>
      <div
        style={{
          ...at(0, 856),
          width: 1920,
          opacity: credit,
          ...type(37, C.secondary),
          letterSpacing: "-.018em",
        }}
      >
        <span style={{ fontStyle: "italic", color: "#B6BECD" }}>Research &amp; Engineering by</span>{" "}
        <span style={{ color: "#E2E6F0" }}>Mohammed Arsalan</span>
      </div>
    </AbsoluteFill>
  );
};

export const Scene6Leaderboard: React.FC = () => {
  const f = useCurrentFrame();
  return (
    <AbsoluteFill>
      {f < timing.complete + timing.read + timing.exit && <Table />}
      {f >= timing.signature && <End />}
    </AbsoluteFill>
  );
};

import React from "react";
import { orbit } from "./cues.json";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { at, C, cap, ease, italic, mono, smooth, type, Wipe } from "./theme";

const stages = ["Emit CUDA C++", "nvcc Compile", "AST Gate", "D1–D4 Profile", "Dr. GRPO"];
const step = (2 * Math.PI) / 5;
const point = (index: number, r: number) => ({
  x: Math.sin(index * step) * r,
  y: -Math.cos(index * step) * r,
});

const Orbit: React.FC<{ f: number }> = ({ f }) => {
  const exit = smooth(f, 229, 39);
  const cx = 1326 - 12 * smooth(f, 0, 205) - exit * 117;
  const cy = 529 + 6 * Math.cos(f * 0.019);
  const radius = 291 + 16 * ease(f, 0, 63) + exit * 87;
  // Dwell at each checkpoint, then ease through the arc to the next.
  const k = stages.reduce((sum, _, i) => sum + smooth(f, orbit.steps[i], orbit.travel), 0);
  const q = point(k, radius);
  const enter = ease(f, 0, 56);
  return (
    <AbsoluteFill style={{ opacity: enter * (1 - exit) }}>
      <svg width={1920} height={1080} style={at(0, 0)}>
        <defs>
          <radialGradient id="node">
            <stop stopColor="#AFC6FF" />
            <stop offset=".28" stopColor={C.blue} stopOpacity=".65" />
            <stop offset="1" stopColor={C.blue} stopOpacity="0" />
          </radialGradient>
          <radialGradient id="iris">
            <stop stopColor="#080B14" stopOpacity=".9" />
            <stop offset="1" stopColor="#080B14" stopOpacity="0" />
          </radialGradient>
        </defs>
        <g transform={`translate(${cx} ${cy})`}>
          <circle r={radius} fill="url(#iris)" />
          <circle
            r={radius}
            pathLength={1}
            strokeDasharray={`${enter} 1`}
            transform="rotate(-90)"
            fill="none"
            stroke="#ADBAE6"
            strokeWidth={1.5}
            opacity={0.62}
          />
          <circle
            r={radius}
            pathLength={1}
            strokeDasharray={`${k / 5} 1`}
            transform="rotate(-90)"
            fill="none"
            stroke={C.blue}
            strokeWidth={2.6}
          />
          <g opacity={enter * 0.62} transform={`rotate(${-f * 0.073})`}>
            {Array.from({ length: 120 }, (_, i) => {
              const a = point(i / 24, radius - 15),
                b = point(i / 24, radius - (i % 5 ? 19 : 25));
              return (
                <line
                  key={i}
                  x1={a.x}
                  y1={a.y}
                  x2={b.x}
                  y2={b.y}
                  stroke="#A0AED2"
                  opacity={i % 5 ? 0.42 : 0.92}
                  strokeWidth={1.4}
                />
              );
            })}
          </g>
          {stages.map((_, i) => {
            const pt = point(i, radius);
            return (
              <g key={i} transform={`translate(${pt.x} ${pt.y})`} opacity={ease(f, orbit.entry + i * 5, 17)}>
                <circle r={10} stroke={i <= k ? C.light : "#909CBB"} strokeWidth={1.6} fill={C.bg} />
                <circle r={4.2} fill={i <= k ? C.light : "#909CBB"} />
              </g>
            );
          })}
          <g transform={`translate(${q.x} ${q.y})`}>
            <circle r={51 + Math.sin(f * 0.16) * 5} fill="url(#node)" />
            <circle r={15 + 1.5 * Math.sin(f * 0.18)} fill="none" stroke={C.light} strokeWidth={1.4} />
            <circle r={7.3} fill="white" />
          </g>
        </g>
      </svg>
      {stages.map((label, i) => {
        const p = point(i, radius + 36);
        const lit = Math.abs(k - i) < 0.34 || (i === 0 && k > 4.66);
        const offsetX = [-50, 0, 0, -100, -100][i];
        const offsetY = [-21, 0, 14, 14, 0][i];
        // Reveal short labels as intact glyphs, even on the first visible frame.
        const appear = ease(f, orbit.entry + 2 + i * 5, 20);
        return (
          <div
            key={label}
            style={{
              ...at(cx + p.x, cy + p.y + offsetY + 7 * (1 - appear)),
              ...mono(25, lit ? "#FFFFFF" : i < k ? C.light : C.secondary),
              transform: `translate(${offsetX}%,-50%)`,
              opacity: appear,
              whiteSpace: "nowrap",
              fontWeight: lit ? 500 : 400,
              textShadow: lit ? "0px 0px 24px #6E8BFF" : "0px 1px 7px #080A12",
            }}
          >
            {label}
          </div>
        );
      })}
      <div style={{ ...at(cx - 213, cy - 56), width: 426, textAlign: "center" }}>
        <Wipe start={20} style={{ ...type(51), fontStyle: "italic" }}>
          until fast
        </Wipe>
        <Wipe start={25} style={{ ...type(56, C.light), fontStyle: "italic" }}>
          &amp; verified
        </Wipe>
      </div>
    </AbsoluteFill>
  );
};

export const Scene2OrbitalLoop: React.FC = () => {
  const f = useCurrentFrame();
  const exit = smooth(f, 218, 38);
  return (
    <AbsoluteFill>
      <div
        style={{
          ...at(130 - 14 * smooth(f, 0, 229) - 105 * exit, 308 - 9 * smooth(f, 0, 222)),
          opacity: 1 - exit,
        }}
      >
        <Wipe start={2} style={{ ...cap, marginBottom: 44 }}>
          Kernel-SLM　<span style={{ color: C.blue }}>/</span>　Training
        </Wipe>
        <Wipe start={5} style={{ ...type(104), fontStyle: "italic" }}>
          Zero-leakage
        </Wipe>
        <Wipe start={11} style={{ ...type(111), ...italic }}>
          RLVR
        </Wipe>
        <div
          style={{
            marginTop: 32,
            fontSize: 30,
            lineHeight: 1.43,
            letterSpacing: "-.025em",
            color: C.secondary,
          }}
        >
          <Wipe start={23}>The model writes CUDA C++.</Wipe>
          <Wipe start={30}>We verify it on an A100 before</Wipe>
          <Wipe start={36}>rewarding speed.</Wipe>
        </div>
      </div>
      <Orbit f={f} />
    </AbsoluteFill>
  );
};

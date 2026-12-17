import React from "react";
import { opening } from "./cues.json";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { at, C, ease, italic, mix, mono, percent, seed, smooth, type, u, Wipe } from "./theme";
import scores from "./evidence.json";

const particles = Array.from({ length: 42 * 5 }, (_, i) => ({
  col: Math.floor(i / 5),
  row: i % 5,
  depth: seed(i + 7),
  s: seed(i + 320),
  r: seed(i + 620),
}));

// The same 210 dots arc upwards, spread in depth, then settle around the rig.
const Matrix: React.FC<{ f: number }> = ({ f }) => (
  <svg width={1920} height={1080} style={at(0, 0)} opacity={1 - smooth(f, 360, 56)}>
    {particles.map(({ col, row, depth, s, r }, i) => {
      const entry = col * 0.94 + row * 1.65 + 16;
      const p = ease(f, entry, 18);
      const scatter = u(f, opening.scatter + 11 * s + row * 1.4 + col * 0.19, 49 + 24 * r);
      const flight = smooth(scatter, 0, 1);
      const theta = 2 * Math.PI * r + f * (0.0018 + 0.0016 * depth);
      const radius = 300 + (s - 0.35) * 293;
      const baseX = 195 + col * 37.25;
      const baseY = 730 + row * 29 + 21 * (1 - p) + Math.sin(f * 0.046 - col * 0.17) * 1.4;
      const x =
        mix(baseX, 1324 + Math.sin(theta) * radius, flight) +
        Math.sin(scatter * Math.PI) * (depth - 0.5) * 430;
      const y =
        mix(baseY, 535 + Math.cos(theta) * radius, flight) -
        4 * scatter * (1 - scatter) * (137 + 390 * depth);
      const wave = Math.exp(-Math.pow((f - opening.sweep - col * 1.25 - row) / 12, 2));
      const opacity = mix(0.32 + 0.45 * depth + wave * 0.3, 0.08 + 0.44 * depth, flight);
      return (
        <circle
          key={i}
          cx={x}
          cy={y}
          r={p * mix(4.55 + 1.85 * wave, 1.1 + depth * 1.35, flight)}
          opacity={p * opacity}
          fill={wave > 0.74 ? "#DCE2FF" : r < 0.17 ? "#99AFFF" : C.blue}
        />
      );
    })}
  </svg>
);

export const Scene1Opener: React.FC = () => {
  const f = useCurrentFrame();
  const out = smooth(f, 110, 32);
  const value =
    Math.round(
      10 * scores.rl.l1.verified * smooth(f, opening.counterStart, opening.counterEnd - opening.counterStart),
    ) / 10;
  const slot = smooth(value, 7.2, 2.8);
  const tx = 192 - 12 * smooth(f, 0, 135);
  return (
    <AbsoluteFill>
      {out < 1 && (
        <AbsoluteFill
          style={{ opacity: 1 - out, transform: `translateY(${-out * 74 - 6 * smooth(f, 0, 119)}px)` }}
        >
          <div style={{ ...at(tx, 193), ...type(126), letterSpacing: "-0.049em", lineHeight: 1.1 }}>
            <Wipe start={opening.lines[0]}>
              Can an <span style={italic}>8B open model</span>
            </Wipe>
            <Wipe start={opening.lines[1]}>
              go from {percent(scores.base.l1.verified)} to{" "}
              <span style={{ ...italic, fontVariantNumeric: "tabular-nums" }}>
                {/* Open the tens column gradually so crossing 10% never displaces the suffix in a single frame. */}
                <span
                  style={{
                    display: "inline-block",
                    width: `${0.505 * slot}em`,
                    opacity: slot,
                    transform: `translateY(${(1 - slot) * 28}px)`,
                  }}
                >
                  {value < 10 ? null : Math.floor(value / 10)}
                </span>
                {percent(value % 10)}
              </span>
            </Wipe>
            <Wipe start={opening.lines[2]}>verified CUDA C++ kernels?</Wipe>
          </div>
          <div style={{ ...at(193, 916), display: "flex", justifyContent: "space-between", width: 1534 }}>
            <Wipe start={39} style={{ ...mono(21), letterSpacing: ".071em" }}>
              KERNELBENCH　/　L1 VERIFIED
            </Wipe>
            <Wipe start={44} style={mono(22, C.secondary)}>
              Qwen3-8B · k=1 <span style={{ color: C.blue }}>　→　</span> Kernel-SLM RL · Best@5
            </Wipe>
          </div>
        </AbsoluteFill>
      )}
      <Matrix f={f} />
    </AbsoluteFill>
  );
};

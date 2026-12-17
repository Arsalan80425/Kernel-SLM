import React from "react";
import { hardware, start as scenes } from "./cues.json";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { at, C, cap, ease, line, mono, smooth, type, Wipe } from "./theme";
import { lens, project, taps } from "./silicon";

const label = [
  { name: "HBM2e 80GB", sub: "1,935 GB/s", x: 114, y: 257, left: true },
  { name: "40 MB L2", sub: "Cache", x: 114, y: 644, left: true },
  { name: "164 KB", sub: "Shared Mem", x: 1520, y: 239, left: false },
  { name: "CUDA / TF32", sub: "Tensor Cores", x: 1520, y: 647, left: false },
];
const stages = ["OOD + Decontaminated", "Stage 1 Verified SFT", "Stage 2 Dr. GRPO", "vLLM Suffix SD"];

export const Scene3Architecture: React.FC = () => {
  const f = useCurrentFrame();
  const camera = lens(f + scenes.hardware);
  const exit = 1 - smooth(f, 208, 24);
  return (
    <AbsoluteFill style={{ opacity: exit }}>
      <Wipe start={0} style={{ ...at(114, 87), ...cap, color: C.secondary }}>
        NVIDIA A100 <span style={{ color: C.blue }}>　/　</span> SM80
      </Wipe>
      {label.map(({ name, sub, x, y, left }, i) => {
        const { x: px, y: py } = project(camera, taps[i]);
        const start = hardware.pins[i];
        const p = ease(f, start, 32);
        const ax = left ? x + 4 : x + 272;
        const ay = y + 99;
        const elbow = left ? Math.min(405, px - 38) : Math.max(1463, px + 48);
        const light = 0.6 + 0.28 * Math.sin(f * 0.17 - i * 2);
        const tint = i === 3 ? C.mint : C.light;
        return (
          <React.Fragment key={name}>
            <svg width={1920} height={1080} style={at(0, 0)} opacity={Math.min(p * 4, 1)}>
              <defs>
                <radialGradient id={`pin${i}`}>
                  <stop stopColor={tint} stopOpacity=".92" />
                  <stop offset="1" stopColor={tint} stopOpacity="0" />
                </radialGradient>
              </defs>
              <path
                d={`M${px},${py} L${elbow},${ay} H${ax}`}
                stroke="rgba(10,12,22,0.6)"
                strokeWidth={3}
                fill="none"
                pathLength={1}
                strokeDasharray={`${p} 1`}
              />
              <path
                d={`M${px},${py} L${elbow},${ay} H${ax}`}
                stroke="#C2D2FF"
                strokeWidth={1.3}
                fill="none"
                pathLength={1}
                strokeDasharray={`${p} 1`}
              />
              <circle cx={px} cy={py} r={40 * light + 9} fill={`url(#pin${i})`} opacity={light} />
              <circle cx={px} cy={py} r={10} fill="none" stroke="#E6EDFF" opacity=".72" />
              <circle cx={px} cy={py} r={4.6} fill="white" />
            </svg>
            <Wipe start={start + 6} style={{ ...at(x, y), ...type(47) }}>
              {name}
            </Wipe>
            <Wipe start={start + 10} style={{ ...at(x, y + 51), ...mono(24, tint) }}>
              {sub}
            </Wipe>
          </React.Fragment>
        );
      })}
      <div
        style={{
          ...at(114, 919),
          width: 1692,
          display: "grid",
          gridTemplateColumns: "1.25fr 1fr 1.09fr .88fr",
        }}
      >
        {stages.map((name, i) => {
          const start = hardware.strip[i];
          const p = ease(f, start, 26);
          return (
            <div key={name} style={{ borderTop: line, paddingTop: 23, opacity: p, position: "relative" }}>
              <div style={{ ...at(0, -1), width: 52 * p, height: 1.5, background: C.blue }} />
              <Wipe start={start} style={{ fontSize: 26, letterSpacing: "-0.03em" }}>
                <span style={{ ...mono(21, C.light), marginRight: 21 }}>0{i + 1}</span>
                {name}
              </Wipe>
            </div>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};

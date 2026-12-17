import React from "react";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { at, C, ease, italic, line, mono, percent, SERIF, smooth, type, u, Wipe } from "./theme";
import data from "./evidence.json";

import { code } from "./cues.json";
import schedule from "./typing.json";

const tokens = data.kernel.split(
  /(\b(?:__global__|void|int|float|const|if|gelu_kernel|tanhf|sqrt|blockIdx|threadIdx|blockDim|M_PI|\d+\.\d+f)\b)/g,
);

const Source: React.FC = () => {
  const f = useCurrentFrame();
  const next = schedule.findIndex((t) => f < t);
  const end = next === -1 ? data.kernel.length : next;
  let start = 0;
  return (
    <pre
      style={{
        ...at(106, 298),
        ...mono(22, C.ink),
        lineHeight: "37px",
        margin: 0,
        whiteSpace: "pre",
        fontVariantLigatures: "none",
      }}
    >
      {tokens.map((token, i) => {
        const visible = token.slice(0, Math.max(0, end - start));
        start += token.length;
        const color =
          i % 2 === 0
            ? C.ink
            : /^(gelu_kernel|sqrt|tanhf)$/.test(token)
              ? C.mint
              : /^(\d|M_PI)/.test(token)
                ? "#FFD4A0"
                : C.light;
        return (
          <span key={i} style={{ color }}>
            {visible}
          </span>
        );
      })}
      <span
        style={{
          display: "inline-block",
          verticalAlign: "-.17em",
          height: 24,
          width: 2,
          background: C.light,
          opacity: f < 10 || f > code.verified ? 0 : 0.58 + 0.42 * Math.cos(f * 0.52),
        }}
      />
    </pre>
  );
};

const values = [data.base.l1.verified, data.sft.l1.verified, data.rl.l1.verified];
const stages = ["Base", "SFT", "RL"];
const points = values.map((value, i) => ({ x: 87 + 225 * i, y: 360 - 9.3 * value }));
const path = `M87 360 C167 360 216 ${points[1].y + 63} 312 ${points[1].y}
  C395 ${points[1].y - 54.46875} 472 ${points[2].y} 537 ${points[2].y}`;

const Lift: React.FC = () => {
  const f = useCurrentFrame();
  const p = smooth(f, code.curveStart, code.curveEnd - code.curveStart);
  const head = points[0].x + 450 * p;
  return (
    <svg width={632} height={486} style={{ ...at(1188, 235), opacity: ease(f, 11, 32) }}>
      <defs>
        <clipPath id="reveal">
          <rect width={head} height={440} />
        </clipPath>
        <linearGradient id="rise" gradientUnits="userSpaceOnUse" x1="87" x2="537">
          <stop stopColor={C.blue} />
          <stop offset=".53" stopColor="#7FA5FF" />
          <stop offset="1" stopColor={C.mint} />
        </linearGradient>
        <linearGradient id="below" x1="0" y1="0" x2="0" y2="1">
          <stop stopColor={C.blue} stopOpacity=".17" />
          <stop offset="1" stopColor={C.blue} stopOpacity=".006" />
        </linearGradient>
      </defs>
      <path d="M12 360 H616" stroke="#505766" strokeWidth="1.3" />
      {points.map((pt, i) => (
        <g key={i} opacity={ease(f, 20 + 7 * i, 18)}>
          <path d={`M${pt.x} ${pt.y + 7} V365`} stroke="#5B6988" strokeDasharray="2 7" />
          <text x={pt.x} y={412} textAnchor="middle" fontFamily="Inter" fontSize={26} fill={C.ink}>
            {stages[i]}
          </text>
          <text x={pt.x} y={450} textAnchor="middle" style={mono(21)} fill={C.secondary}>
            {i === 2 ? "Best@5" : "k=1"}
          </text>
        </g>
      ))}
      <g clipPath="url(#reveal)">
        <path d={path + " L537 360 Z"} fill="url(#below)" />
        <path d={path} stroke="url(#rise)" fill="none" strokeWidth={4.3} />
      </g>
      {points.map(({ x, y }, i) => {
        const hit = code.markers[i];
        const color = [C.secondary, C.light, C.mint][i];
        const op = ease(f, hit, 18);
        return (
          <g key={x} opacity={op}>
            <circle
              cx={x}
              cy={y}
              r={8 + 21 * u(f, hit, 22)}
              fill="none"
              stroke={color}
              opacity={1 - u(f, hit, 22)}
            />
            <circle cx={x} cy={y} r={8} fill={color} stroke={C.bg} strokeWidth={3} />
            <text
              x={x - (i === 1 ? 37 : 0)}
              y={y - [46, 53, 28][i] + 10 * (1 - op)}
              fontFamily={SERIF}
              fontStyle="italic"
              fontSize={54}
              letterSpacing="-1.6"
              textAnchor="middle"
              fill={color}
            >
              {percent(values[i])}
            </text>
          </g>
        );
      })}
    </svg>
  );
};

export const Scene5KernelAndCurve: React.FC = () => {
  const f = useCurrentFrame();
  const exit = smooth(f, 250, 20);
  const checked = ease(f, code.verified, 8);
  return (
    <AbsoluteFill
      style={{ opacity: 1 - exit, transform: `translateY(${12 - 12 * ease(f, 0, 37) - exit * 39}px)` }}
    >
      <Wipe start={0} style={{ ...at(104, 120), ...type(77) }}>
        Generated <span style={italic}>CUDA C++</span>
      </Wipe>
      <Wipe start={5} style={{ ...at(1197, 120), ...type(77) }}>
        <span style={italic}>Held-out</span> L1
      </Wipe>
      <Wipe start={5} style={{ ...at(106, 222), ...mono(24, C.secondary) }}>
        {data.examples[0].name}
      </Wipe>
      <Wipe start={10} style={{ ...at(1201, 222), ...mono(24, C.secondary) }}>
        KernelBench · Verified
      </Wipe>
      <div
        style={{
          ...at(893, 222),
          ...mono(24, C.mint),
          opacity: checked,
          transform: `translateY(${5 * (1 - checked)}px)`,
        }}
      >
        <svg width={28} height={24} style={{ verticalAlign: "middle", marginRight: 10 }}>
          <path
            d="M2 11 L10 19 L26 3"
            stroke={C.mint}
            fill="none"
            strokeWidth={3}
            pathLength="1"
            strokeDasharray={`${checked} 1`}
          />
        </svg>
        D1–D4 PASSED
      </div>
      <Source />
      <Lift />
      <div
        style={{
          ...at(106, 796),
          width: 1708,
          borderTop: line,
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: 100,
        }}
      >
        {data.examples.map((ex, i) => {
          const start = code.examples[i];
          return (
            <div key={ex.name} style={{ paddingTop: 32, position: "relative" }}>
              <Wipe start={start} duration={19} style={mono(24, C.ink)}>
                <span style={{ color: C.light }}>L{i + 1}　</span>
                {ex.name.replace(".py", "")}
              </Wipe>
              <Wipe start={start + 3} duration={20} style={{ ...mono(25), marginTop: 13 }}>
                <span style={{ color: C.mint }}>{ex.time}</span> vs {ex.ref} PyTorch
              </Wipe>
              <Wipe
                start={start + 5}
                duration={20}
                style={{ position: "absolute", right: 0, top: 38, ...type(73, C.mint), fontStyle: "italic" }}
              >
                {ex.gain}
              </Wipe>
            </div>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};

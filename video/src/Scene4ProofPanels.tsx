import React from "react";
import { proof } from "./cues.json";
import { AbsoluteFill, Sequence, useCurrentFrame } from "remotion";
import { at, C, cap, ease, gradient, italic, line, mono, seed, smooth, type, Wipe } from "./theme";
import { audit, serving } from "./evidence.json";

const headings = [
  <>
    Training data <i style={italic}>audit</i>
  </>,
  <>
    The <i style={italic}>anti-hack</i> gate
  </>,
  <>
    vLLM <i style={italic}>serving</i>
  </>,
];
const eyebrow = ["Held-out isolation", "Fallback detection", "Batch=1"];

const Audit: React.FC = () => {
  const f = useCurrentFrame();
  const p = ease(f, 7, 31);
  return (
    <>
      <Wipe
        start={proof.scan}
        duration={21}
        style={{ ...at(146, 384), ...type(205), letterSpacing: "-.061em" }}
      >
        {audit.scanned.toLocaleString("en-US")}
      </Wipe>
      <Wipe
        start={7}
        duration={18}
        style={{ ...at(153, 616), fontSize: 31, color: C.secondary, letterSpacing: "-.027em" }}
      >
        KernelBook + cudaLLM SFT rows scanned
      </Wipe>
      <svg style={at(838, 368)} width={475} height={275}>
        {Array.from({ length: 19 }, (_, i) => {
          const y = 21 + 12.5 * i;
          const d = `M4 ${y} C208 ${y}, 211 134, 424 134 L457 134`;
          const pos = (f * 0.023 + seed(i)) % 1;
          return (
            <g key={i} opacity={p}>
              <path
                d={d}
                fill="none"
                pathLength={1}
                stroke="#809CF2"
                strokeWidth="1.1"
                opacity=".46"
                strokeDasharray={`${p} 1`}
              />
              <path
                d={d}
                fill="none"
                pathLength={1}
                stroke={i % 3 ? C.light : C.ink}
                strokeWidth={3.1}
                strokeDasharray=".018 1"
                strokeDashoffset={-pos}
                opacity={0.84 * Math.sin(Math.PI * pos)}
              />
            </g>
          );
        })}
        <path d="M439 117 L457 134 L439 151" fill="none" stroke={C.light} strokeWidth={2.4} opacity={p} />
      </svg>
      <Wipe start={proof.clones} duration={20} style={{ ...at(1385, 381), ...type(214), ...italic }}>
        {audit.clones}
      </Wipe>
      <Wipe start={14} duration={19} style={{ ...at(1391, 616), fontSize: 31, letterSpacing: "-.027em" }}>
        AST clones remaining
      </Wipe>
      <div
        style={{
          ...at(154, 815),
          width: 1610,
          borderTop: line,
          paddingTop: 24,
          display: "flex",
          justifyContent: "space-between",
        }}
      >
        <Wipe style={mono(25)} start={14} duration={20}>
          {audit.tasks} held-out tasks
        </Wipe>
        <Wipe style={mono(25)} start={16} duration={20}>
          8-gram &lt; {audit.threshold}
        </Wipe>
        <Wipe style={mono(25, C.mint)} start={18} duration={20}>
          16/16 pytest pass
        </Wipe>
      </div>
    </>
  );
};

// Stylized adversarial inputs. Cell intensity is illustrative, not a score.
const Inputs: React.FC = () => {
  const f = useCurrentFrame();
  return (
    <div style={{ ...at(1138, 372), width: 630 }}>
      <Wipe style={{ ...mono(24), letterSpacing: ".01em" }} start={5} duration={16}>
        D1–D4 adversarial tensors
      </Wipe>
      <div style={{ display: "flex", justifyContent: "space-between", marginTop: 52 }}>
        {["Original", "×3 scale", "×0.01 scale", "Negate"].map((name, j) => {
          const p = ease(f, 6 + j * 4, 17);
          return (
            <div key={j} style={{ opacity: p, transform: `translateY(${(1 - p) * 16}px)` }}>
              <svg width={130} height={130}>
                {Array.from({ length: 100 }, (_, i) => {
                  const v = seed(i * 3 + 31);
                  const intensity = [v, Math.min(v * 1.65, 1), v * 0.44, 1 - v][j];
                  const scan = Math.exp(-Math.pow(((i % 10) + 1 - ((f * 0.34 - j * 3) % 21)) / 1.25, 2));
                  return (
                    <rect
                      key={i}
                      x={(i % 10) * 13}
                      y={Math.floor(i / 10) * 13}
                      width={10.4}
                      height={10.4}
                      fill={j === 3 ? "#B5A9FB" : C.light}
                      opacity={Math.min(1, 0.12 + 0.72 * intensity + 0.2 * scan)}
                    />
                  );
                })}
              </svg>
              <div style={{ ...mono(23, C.ink), marginTop: 14 }}>D{j + 1}</div>
              <div style={{ fontSize: 22, color: C.dim, marginTop: 4 }}>{name}</div>
            </div>
          );
        })}
      </div>
      <Wipe style={{ ...mono(23), marginTop: 48 }} start={18} duration={17}>
        rtol=1e-3
      </Wipe>
    </div>
  );
};

const Gate: React.FC = () => {
  const f = useCurrentFrame();
  const blocked = ease(f, proof.reject, 10);
  return (
    <>
      <Wipe style={{ ...at(154, 373), ...mono(24, C.dim) }} start={1} duration={15}>
        verifier/anti_hack.py　/　AST
      </Wipe>
      <div style={{ ...at(154, 473), ...mono(35), lineHeight: 1.7 }}>
        <Wipe start={3} duration={14}>
          <span style={{ color: C.light }}>def</span> forward(self, x):
        </Wipe>
        <Wipe start={7} duration={16} style={{ paddingLeft: 48, color: C.ink }}>
          <span style={{ color: C.light }}>return </span>
          <span style={{ position: "relative" }}>
            torch.nn.functional.silu(x)
            <span
              style={{
                position: "absolute",
                left: 0,
                bottom: -6,
                height: 3,
                width: `${blocked * 100}%`,
                background: C.coral,
              }}
            />
          </span>
        </Wipe>
      </div>
      <Wipe
        start={21}
        duration={12}
        style={{ ...at(154, 681), ...mono(31, C.coral), letterSpacing: ".04em" }}
      >
        BLOCKED · REWARD 0.00
      </Wipe>
      <Inputs />
    </>
  );
};

const Serving: React.FC = () => {
  const f = useCurrentFrame();
  return (
    <>
      <Wipe start={7} duration={25} style={{ ...at(143, 397), ...type(186), ...italic }}>
        {serving.gain}
      </Wipe>
      <Wipe
        start={9}
        duration={22}
        style={{ ...at(154, 607), fontSize: 34, color: C.secondary, letterSpacing: "-.03em" }}
      >
        Mean latency speedup
      </Wipe>
      <Wipe start={11} duration={21} style={{ ...at(154, 673), ...mono(33) }}>
        {serving.time[0]} <span style={{ color: C.blue }}> → </span> {serving.time[1]}
      </Wipe>
      <div style={{ ...at(782, 400), width: 981 }}>
        {["vLLM baseline", `vLLM suffix k=${serving.suffix}`].map((label, i) => {
          const p = ease(f, proof.bars[i], 29 + i * 6);
          const frac = serving.rate[i] / serving.rate[1];
          return (
            <div key={label} style={{ marginBottom: 86 }}>
              <Wipe start={2 + 7 * i} duration={18} style={{ fontSize: 32, letterSpacing: "-.025em" }}>
                {label}
                <span style={{ float: "right", ...mono(32, i ? C.mint : C.secondary) }}>
                  {serving.rate[i]} tok/s
                </span>
              </Wipe>
              <div style={{ marginTop: 26, height: 22, position: "relative" }}>
                <div style={{ ...at(0, 10), height: 1, width: "100%", background: C.line }} />
                <div
                  style={{
                    ...at(0, 0),
                    height: "100%",
                    width: `${100 * frac * p}%`,
                    background: i ? gradient : "#64738A",
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
      <Wipe start={15} duration={19} style={{ ...at(154, 827), ...mono(23, C.dim) }}>
        exact_text_match_rate={serving.match}, n={serving.n}
      </Wipe>
    </>
  );
};

const Cut: React.FC<{ index: number }> = ({ index }) => {
  const f = useCurrentFrame();
  const out = smooth(f, 80, 13);
  const pan = 68 * (1 - ease(f, 0, 21)) - (15 * f) / 90 - 66 * out;
  return (
    <AbsoluteFill
      style={{ opacity: (0.32 + 0.68 * ease(f, 0, 12)) * (1 - out), transform: `translateX(${pan}px)` }}
    >
      <Wipe start={-3} duration={19} style={{ ...at(154, 163), ...type(94) }}>
        {headings[index]}
      </Wipe>
      <Wipe start={-2} duration={18} style={{ position: "absolute", right: 154, top: 199, ...cap }}>
        <span style={{ color: C.light }}>0{index + 1}　/　</span>
        {eyebrow[index]}
      </Wipe>
      <div style={{ ...at(154, 292), height: 1, width: 1610 * ease(f, -6, 24), background: C.line }} />
      {index === 0 ? <Audit /> : index === 1 ? <Gate /> : <Serving />}
    </AbsoluteFill>
  );
};

export const Scene4ProofPanels: React.FC = () => (
  <AbsoluteFill>
    {proof.cuts.map((cut, i) => (
      <Sequence key={i} from={cut} durationInFrames={90}>
        <Cut index={i} />
      </Sequence>
    ))}
  </AbsoluteFill>
);

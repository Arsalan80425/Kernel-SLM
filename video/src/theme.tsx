import React, { CSSProperties } from "react";
import { AbsoluteFill, Easing, continueRender, delayRender, cancelRender, useCurrentFrame } from "remotion";
import "@fontsource/newsreader/latin-400.css";
import "@fontsource/newsreader/latin-400-italic.css";
import "@fontsource/inter/latin-400.css";
import "@fontsource/inter/latin-500.css";
import "@fontsource/jetbrains-mono/latin-400.css";
import "@fontsource/jetbrains-mono/latin-500.css";

export const SERIF = "Newsreader";
export const SANS = "Inter";
export const MONO = "JetBrains Mono";
export const C = {
  bg: "#0A0B0E",
  ink: "#F3F4F6",
  secondary: "#C4CBDA",
  dim: "#9DA8BC",
  blue: "#6E8BFF",
  light: "#A6B9FF",
  green: "#22C55E",
  mint: "#66E6AD",
  coral: "#FF816E",
  line: "rgba(255,255,255,0.10)",
};
export const line = "1px solid " + C.line;
export const gradient = `linear-gradient(90deg, ${C.blue}, ${C.green})`;
export const percent = (x: number) => x.toFixed(1) + "%";
export const at = (left: number, top: number): CSSProperties => ({ position: "absolute", left, top });
export const type = (fontSize: number, color = C.ink): CSSProperties => ({
  fontFamily: SERIF,
  fontSize,
  color,
  lineHeight: 1.08,
  letterSpacing: "-0.038em",
});
export const mono = (fontSize = 21, color = C.secondary): CSSProperties => ({
  fontFamily: MONO,
  color,
  fontSize,
  letterSpacing: "-0.025em",
  lineHeight: 1.4,
});
export const cap: CSSProperties = {
  ...mono(20, C.dim),
  letterSpacing: "0.105em",
  textTransform: "uppercase",
};
export const italic: CSSProperties = { fontStyle: "italic", color: C.blue };
export const u = (f: number, start: number, length: number) => Math.max(0, Math.min(1, (f - start) / length));
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const wipe = Easing.bezier(0.22, 1, 0.36, 1);
export const ease = (f: number, start: number, len: number) => wipe(u(f, start, len));
export const smooth = (f: number, start: number, len: number) =>
  (1 - Math.cos(Math.PI * u(f, start, len))) / 2;
export const seed = (i: number) => {
  const v = Math.sin(i * 121.37 + 31.17) * 8539.849;
  return v - Math.floor(v);
};

// Preload both faces explicitly, even when rendering a frame with no italic text.
const fonts = [
  "400 48px Newsreader",
  "italic 400 48px Newsreader",
  "400 24px Inter",
  "500 24px Inter",
  '400 22px "JetBrains Mono"',
  '500 22px "JetBrains Mono"',
];
export const Fonts: React.FC = () => {
  React.useLayoutEffect(() => {
    const handle = delayRender("Loading local font faces");
    Promise.all(
      fonts.map(async (font) => {
        if (!(await document.fonts.load(font)).length) throw new Error("Missing font " + font);
      }),
    )
      .then(() => continueRender(handle))
      .catch(cancelRender);
  }, []);
  return null;
};

// Vertical room for Newsreader's descenders stays inside each moving mask.
export const Wipe: React.FC<
  React.PropsWithChildren<{
    start: number;
    duration?: number;
    style?: CSSProperties;
  }>
> = ({ start, duration = 29, style, children }) => {
  const p = ease(useCurrentFrame(), start, duration);
  return (
    <div style={{ whiteSpace: "nowrap", ...style }}>
      <div style={{ overflow: "hidden", padding: "0.12em 0.15em", margin: "-0.12em -0.15em" }}>
        <div style={{ transform: `translateY(${(1 - p) * 108}%)`, opacity: Math.min(1, p * 3) }}>
          {children}
        </div>
      </div>
    </div>
  );
};

// A continuous field behind the cuts. No static slide frame or navigation chrome.
export const Field: React.FC = () => {
  const f = useCurrentFrame();
  const grid = smooth(f, 110, 60) * (1 - smooth(f, 610, 70));
  const breath = 0.45 + 0.16 * Math.sin(f / 89);
  return (
    <AbsoluteFill style={{ background: C.bg }}>
      <AbsoluteFill
        style={{
          background: `radial-gradient(ellipse 61% 72% at ${73 + Math.sin(f / 137) * 13}% ${33 + 10 * Math.cos(f / 113)}%, rgba(59,79,150,${0.12 * breath + grid * 0.08}), transparent)`,
        }}
      />
      {grid > 0 && (
        <AbsoluteFill
          style={{
            opacity: grid,
            backgroundImage:
              "linear-gradient(90deg, #B1C2FF0B 1px, transparent 1px),linear-gradient(#B1C2FF0B 1px, transparent 1px)",
            backgroundSize: "92px 92px",
            backgroundPosition: `${f * -0.23}px ${f * -0.08}px`,
            maskImage: "radial-gradient(ellipse 58% 62% at 68% 48%,black,transparent)",
          }}
        />
      )}
      <svg width={1920} height={1080} style={{ position: "absolute", opacity: 0.46 + 0.45 * grid }}>
        {Array.from({ length: 105 }, (_, i) => {
          const d = seed(i + 190);
          const x = ((seed(i) * 2140 + f * (0.033 + 0.09 * d)) % 2140) - 110;
          const y = ((seed(i + 103) * 1260 + 1260 - f * (0.021 + 0.11 * d)) % 1260) - 90;
          return (
            <circle
              key={i}
              cx={x}
              cy={y}
              r={0.46 + d * 0.98}
              fill="#BDCBFF"
              opacity={(0.14 + 0.11 * Math.sin(f * 0.031 + i)) * d}
            />
          );
        })}
      </svg>
    </AbsoluteFill>
  );
};

import React, { useLayoutEffect, useRef } from "react";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { buildRig } from "./silicon";
import { mix, smooth } from "./theme";

// Draw synchronously on Remotion's clock. No requestAnimationFrame or accumulated
// state, so independent render tabs and seeks land on the same pose.
const LensPass: React.FC<{ f: number }> = ({ f }) => {
  const canvas = useRef<HTMLCanvasElement>(null);
  const rig = useRef<ReturnType<typeof buildRig> | null>(null);
  useLayoutEffect(() => {
    const device = buildRig(canvas.current!);
    rig.current = device;
    return () => {
      device.dispose();
      rig.current = null;
    };
  }, []);
  useLayoutEffect(() => rig.current?.render(f), [f]);
  const push = smooth(f, 366, 105),
    macro = smooth(f, 625, 59);
  const opacity = smooth(f, 125, 74) * mix(0.45, 1, push) * (1 - 0.94 * macro) * (1 - smooth(f, 683, 50));
  const x = mix(69, 49, push);
  return (
    <AbsoluteFill
      style={{
        opacity,
        maskImage: `radial-gradient(ellipse ${35 + push * 2}% ${44 - push * 2}% at ${x}% 46%,black ${29 + push * 25}%,transparent 100%)`,
      }}
    >
      <canvas ref={canvas} width={1920} height={1080} />
    </AbsoluteFill>
  );
};

export const CompilerRig: React.FC = () => {
  const f = useCurrentFrame();
  return f <= 125 || f >= 733 ? null : <LensPass f={f} />;
};

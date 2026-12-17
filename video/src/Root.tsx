import React from "react";
import { fps, frames, start } from "./cues.json";
import { AbsoluteFill, Audio, Composition, Sequence, staticFile } from "remotion";
import { C, Field, Fonts, SANS } from "./theme";
import { CompilerRig } from "./CompilerRig";
import { Scene1Opener } from "./Scene1Opener";
import { Scene2OrbitalLoop } from "./Scene2OrbitalLoop";
import { Scene3Architecture } from "./Scene3Architecture";
import { Scene4ProofPanels } from "./Scene4ProofPanels";
import { Scene5KernelAndCurve } from "./Scene5KernelAndCurve";
import { Scene6Leaderboard } from "./Scene6Leaderboard";

export const KernelSlmVideo: React.FC = () => (
  <AbsoluteFill style={{ backgroundColor: C.bg, color: C.ink, fontFamily: SANS, overflow: "hidden" }}>
    <Fonts />
    <Audio src={staticFile("soundtrack.wav")} />
    <Field />
    <CompilerRig />
    {/* Only the typography follows chapter boundaries. Particles and silicon carry across. */}
    <Sequence durationInFrames={start.hardware}>
      <Scene1Opener />
    </Sequence>
    <Sequence from={start.orbit} durationInFrames={start.hardware - start.orbit}>
      <Scene2OrbitalLoop />
    </Sequence>
    <Sequence from={start.hardware} durationInFrames={start.proof - start.hardware}>
      <Scene3Architecture />
    </Sequence>
    <Sequence from={start.proof} durationInFrames={start.code - start.proof}>
      <Scene4ProofPanels />
    </Sequence>
    <Sequence from={start.code} durationInFrames={start.results - start.code}>
      <Scene5KernelAndCurve />
    </Sequence>
    <Sequence from={start.results} durationInFrames={frames - start.results}>
      <Scene6Leaderboard />
    </Sequence>
  </AbsoluteFill>
);

export const RemotionRoot: React.FC = () => (
  <Composition
    id="KernelSlmLaunch"
    component={KernelSlmVideo}
    durationInFrames={frames}
    fps={fps}
    width={1920}
    height={1080}
  />
);

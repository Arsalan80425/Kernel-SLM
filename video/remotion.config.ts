import { Config } from "@remotion/cli/config";

Config.setVideoImageFormat("png");
Config.setColorSpace("bt709");
Config.setAudioBitrate("256k");
Config.setCrf(15);
Config.setChromiumOpenGlRenderer("angle");
Config.setConcurrency(4);
Config.setOverwriteOutput(true);

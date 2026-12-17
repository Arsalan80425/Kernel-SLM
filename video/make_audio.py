"""Frame-synced analog score with frame-locked sound effects. Requires NumPy only."""

import json
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read_json(name):
    return json.loads((HERE / "src" / f"{name}.json").read_text(encoding="utf-8"))


CUES = read_json("cues")
SR, FPS = 48000, CUES["fps"]
SECONDS = CUES["frames"] // FPS
assert SECONDS * FPS == CUES["frames"] and SR % FPS == 0
TAU = 2 * np.pi
rng = np.random.default_rng(3841)
mix = np.zeros((SR * SECONDS, 2), dtype=np.float64)


def curve(x):
    return np.sin(np.clip(x, 0, 1) * np.pi / 2) ** 2


def signal(length):
    return np.arange(round(length * SR)) / SR


def hz(note):
    return 440 * 2 ** ((note - 69) / 12)


def add(start, audio, pan=0.0):
    i = round(SR * start)
    n = min(len(audio), len(mix) - i)
    gains = np.sqrt(0.5 * (1 + np.array([-pan, pan])))
    mix[i : i + n] += audio[:n, None] * gains


def chord(start, end, notes, gain, attack=1.2, release=1.4):
    """Crossfaded voices with tape drift, detuned oscillators and a slow filter."""
    length = end - start
    t = signal(length)
    env = curve(t / attack) * curve((length - t) / release)
    for i, note in enumerate(notes):
        f = hz(note)
        phase = rng.uniform(0, TAU)
        wow = 0.24 * np.sin(TAU * 0.204 * t + phase) + 0.036 * np.sin(
            TAU * 1.68 * t + i
        )
        swell = 0.84 + 0.16 * np.cos(TAU * 0.144 * t + phase)
        for side in [-1, 1]:
            theta = TAU * (f * (1 + side * 0.00135) * t) + phase + wow + side * 0.19
            bright = 0.54 + 0.36 * np.sin(TAU * 0.13 * t + phase + side * 0.2)
            voice = (
                np.sin(theta)
                + bright
                * (
                    0.37 * np.sin(2 * theta + 0.33)
                    + 0.20 * np.sin(3 * theta)
                    + 0.09 * np.sin(4 * theta + 0.69)
                )
                + bright**2 * 0.052 * np.sin(5 * theta)
            )
            add(start, voice * env * swell * gain / (1 + 0.17 * i), side * 0.48)


def low(start, note, length, gain, attack=0.046):
    t = signal(length)
    f = hz(note)
    # Short pitch fall at the leading edge of a felt bass note.
    theta = TAU * (f * t + 1.12 * (1 - np.exp(-23 * t)))
    env = (
        curve(t / attack)
        * curve((length - t) / (0.77 * length))
        * np.exp(-0.91 * t / length)
    )
    body = np.sin(theta) + 0.41 * np.sin(2 * theta) + 0.17 * np.sin(3 * theta + 0.14)
    add(start, gain * env * np.tanh(body))


def score():
    # Dmaj9 / Bm7 / Gmaj9 / D6, with suspended voices through the verification cuts.
    for start, end, notes, level in [
        (0, 6.10, (50, 57, 61, 64), 0.021),
        (4.03, 10.60, (47, 54, 57, 62), 0.019),
        (8.90, 14.93, (43, 50, 57, 59), 0.021),
        (13.15, 18.94, (50, 54, 57, 64), 0.022),
        (17.38, 22.90, (47, 54, 62, 66), 0.020),
        (21.39, 25.82, (43, 50, 59), 0.021),
        (24.32, 28.82, (45, 52, 55, 62), 0.015),
        (27.44, 31.98, (50, 57, 61, 66), 0.022),
        (30.18, 36.76, (47, 54, 57, 62), 0.017),
        (35.18, 40.91, (43, 50, 57, 59, 66), 0.020),
        (39.09, 45.91, (45, 52, 57, 62, 64), 0.023),
        (44.17, 49.85, (50, 57, 61, 64, 66), 0.020),
        (47.63, 52.00, (50, 54, 57, 64), 0.021),
    ]:
        chord(start, end, notes, level)
    # Mono fundamentals and a restrained, slightly syncopated pulse.
    for frame, note, length, level in [
        (4, 38, 3.54, 0.095),
        (76, 33, 1.95, 0.047),
        (147, 35, 3.86, 0.121),
        (283, 31, 3.89, 0.091),
        (419, 38, 4.39, 0.114),
        (536, 35, 3.6, 0.098),
        (660, 31, 2.3, 0.108),
        (750, 33, 1.87, 0.078),
        (840, 38, 2.79, 0.11),
        (931, 35, 4.55, 0.087),
        (1077, 31, 3.81, 0.11),
        (1201, 33, 4.73, 0.113),
        (1355, 38, 3.12, 0.096),
        (1445, 38, 3.5, 0.076),
    ]:
        low(frame / FPS, note, length, level)
    for start, spacing, count, tone in [
        (178, 42, 5, 47),
        (455, 29, 5, 50),
        (1216, 15, 7, 45),
    ]:
        for k in range(count):
            low(
                (start + k * spacing) / FPS,
                tone + (7 if k % 3 == 2 else 0),
                0.44,
                0.026,
                0.064,
            )


def read_foley(name):
    with wave.open(str(HERE / "foley" / name), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SR, 1, 2):
            raise ValueError(f"Expected 48 kHz mono PCM16 for {name}")
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2") / 32768.0


def take(source, start, end, rate=1.0):
    """Varispeed with a short fade at both edits, including reversed passes."""
    x = source[round(start * SR) : round(end * SR)]
    if rate < 0:
        x = x[::-1]
    result = np.interp(np.arange(0, len(x), abs(rate)), np.arange(len(x)), x)
    fade = curve(np.linspace(0.0, 1.0, round(0.008 * SR)))
    result[: len(fade)] *= fade
    result[-len(fade) :] *= fade[::-1]
    return result


def shape(x, bottom, top, resonances=()):
    """Band-limit the fabric and pull broad formants towards the current chord."""
    pad = SR // 12
    spectrum = np.fft.rfft(np.pad(x, pad))
    freq = np.fft.rfftfreq((len(x) + 2 * pad), 1 / SR)
    response = 1 / np.sqrt(
        (1 + (bottom / np.maximum(1, freq)) ** 6) * (1 + (freq / top) ** 8)
    )
    for note in resonances:
        center = hz(note)
        response *= 1 + 1.35 * np.exp(-0.5 * ((freq - center) / (0.12 * center)) ** 2)
    return np.fft.irfft(response * spectrum, len(x) + 2 * pad)[pad:-pad]


def soften(x, knee=4.0):
    """Round the loudest crests before setting each cue's peak."""
    return np.tanh(x / (knee * np.sqrt(np.mean(x**2)) + 1e-10))


def effects():
    fabric = read_foley("fabric.wav")
    keys = read_foley("laptop.wav")
    track = np.zeros_like(mix)

    log = []

    def place(frame, voice, peak_db, left, right=None, depth=0.12):
        # Equal-power placement. A few scattered early reflections soften the
        # foreground without a long reverb or a comb-filtered mono downmix.
        right = left if right is None else right
        i = round(frame * SR / FPS)
        t = np.linspace(0, 1, len(voice))
        pan = left + (right - left) * curve(t)
        voice = voice * (10 ** (peak_db / 20) / (np.max(abs(voice)) + 1e-12))
        for side in (0, 1):
            sign = 2 * side - 1
            v = voice * np.sqrt((1 + sign * pan) / 2)
            track[i : i + len(v), side] += v
            for ms, gain in [
                (13, 0.51),
                (23, 0.34),
                (37, 0.23),
                (61, 0.12),
                (97, 0.05),
            ]:
                j = i + round((ms + sign * (ms % 7)) * SR / 1000)
                track[j : j + len(v), side] += v * depth * gain

    def glide(frame, start, stop, rate, peak, pan, cutoff, notes):
        raw = take(fabric, start, stop, rate)
        # Diffuse the cloth over a short window. The slight change of speed
        # comes from moving through the recording, so the motion stays soft.
        u = np.linspace(0, 1, len(raw))
        progress = u + 0.052 * np.sin(np.pi * u) * np.sign(rate)
        source = np.interp(progress, u, raw)
        size = 2 * round(SR * min(0.21, len(raw) / SR * 0.26)) + 1
        kernel = np.random.default_rng(frame).normal(size=size) * np.hanning(size)
        kernel /= np.linalg.norm(kernel)
        size_fft = len(source) + size - 1
        wet = np.fft.irfft(
            np.fft.rfft(source, size_fft) * np.fft.rfft(kernel, size_fft), size_fft
        )
        texture = 0.22 * source + 0.88 * wet[size // 2 : size // 2 + len(raw)]
        filtered = shape(texture, 270, cutoff, notes)
        arc = curve(u / 0.56) * curve((1 - u) / 0.44)
        voice = soften(filtered, 3.6) * arc
        radius = round(0.020 * SR)
        power = np.cumsum(np.pad(voice**2, (radius + 1, radius)))
        anchor = int(np.argmax(power[2 * radius + 1 :] - power[: -2 * radius - 1]))
        place(frame - anchor * FPS / SR, voice, peak, *pan, depth=0.48)
        log.append((frame, "air"))

    # Only percussive sounds are positioned by peak. A moving texture has no
    # single contact, so its most energetic 40 ms tracks the motion instead.
    def contact(label, frame, voice, db, pan=0, depth=0.12):
        attack = int(np.argmax(abs(voice)))
        place(frame - attack * FPS / SR, voice, db, pan, depth=depth)
        log.append((frame, label))

    def note(label, frame, midi, peak, pan=0, decay=0.078, room=0.15):
        """Soft sine mallet. Pitch settles in 6 ms, then a diffuse stereo release."""
        t = signal(decay * 8.5)
        f = hz(midi)
        phase = TAU * f * (t + 0.00064 * (1 - np.exp(-t / 0.006)))
        env = curve(t / 0.006) * np.exp(-t / decay) * curve((t[-1] - t) / 0.02)
        body = np.sin(phase) + (
            0.085 * np.sin(2 * phase) + 0.025 * np.sin(3 * phase)
        ) * np.exp(-t / 0.026)
        dry = env * np.tanh(0.79 * body)
        contact(label, frame, dry, peak, pan, depth=0.21)
        if room:
            # A soft, slightly detuned bloom behind each note, with no second attack.
            tail = signal(0.94)
            bloom = (
                curve(tail / 0.057)
                * np.exp(-tail / 0.213)
                * curve((0.94 - tail) / 0.24)
            )
            for side in (-1, 1):
                phase = TAU * f * (1 + side * 0.0021) * tail
                v = bloom * (np.sin(phase) + 0.32 * np.sin(phase * 0.995 + side))
                place(
                    frame, v, peak + 20 * np.log10(room / 1.65), side * 0.69, depth=0.54
                )

    def touch(label, frame, midi, pan=0, level=-21):
        note(label, frame, midi, level, pan, decay=0.035, room=0.048)

    start = CUES["start"]
    opening = CUES["opening"]
    first, second, third = opening["lines"]
    note("question", first + 5, 69, -18, -0.18, decay=0.184)
    touch("line 2", second + 5, 57, -0.13, -19.5)
    touch("line 3", third + 5, 54, -0.11, -20)
    # Follow the bright middle row from left to right. Make the individual
    # grains nearly weightless, with a small lift towards the counter landing.
    dust = np.random.default_rng(712)
    pentatonic = [78, 81, 83, 86, 90, 93, 95, 98, 102]
    for col in range(42):
        u = col / 41
        t = signal(0.068)
        f = hz(pentatonic[int(4.5 * u) + dust.integers(0, 5)])
        env = curve(t / 0.0035) * np.exp(-t / 0.0078) * curve((0.068 - t) / 0.018)
        grain = (
            np.sin(TAU * f * t)
            + 0.6 * np.sin(TAU * f * 1.5 * t)
            + 0.47 * np.sin(TAU * f * 0.5 * t)
        ) * env
        at = round(opening["sweep"] + 1.25 * col + 2)
        contact(
            "dot wave",
            at,
            grain,
            -45 + 8 * np.sin(np.pi * u) + dust.uniform(-1.8, 1.8),
            -0.56 + 1.12 * u,
        )
    note("counter settles", opening["counterEnd"], 74, -19, 0.14, 0.095)
    orbit = start["orbit"]
    glide(
        opening["scatter"] + 30, 0.18, 1.04, 0.69, -23.8, (-0.41, 0.39), 3600, (62, 69)
    )
    glide(orbit - 1, 3.47, 4.43, -0.49, -26.5, (-0.12, 0.54), 1700, (59, 66))

    loop = CUES["orbit"]
    landings = [loop["entry"] + 5] + [x + loop["travel"] for x in loop["steps"]]
    pans = [0.29, 0.56, 0.41, 0.13, -0.02, 0.29]
    for frame, pitch, pan in zip(
        landings,
        [71, 74, 78, 81, 79, 74],
        pans,
        strict=True,
    ):
        note("orbit node", orbit + frame, pitch, -17.5, pan, 0.083, 0.195)

    # During travel a barely audible puff moves in the same direction as
    # the light. The short note above stays on its exact arrival frame.
    for movement, a, b in zip(
        loop["steps"],
        pans[:-1],
        pans[1:],
        strict=True,
    ):
        mid = orbit + movement + loop["travel"] // 2
        glide(mid, 1.71, 2.17, -0.91 if b < a else 0.95, -37.5, (a, b), 1900, (69, 78))

    hw = start["hardware"]
    glide(hw - 3, 1.05, 2.68, 0.73, -22.5, (0.52, -0.18), 2650, (57, 62, 66))
    glide(hw + 23, 7.61, 9.40, 0.61, -27.0, (0.22, -0.35), 1450, (62, 69))
    for frame, pitch, pan in zip(
        CUES["hardware"]["pins"],
        [62, 66, 69, 74],
        [-0.42, -0.19, 0.2, 0.43],
        strict=True,
    ):
        note("trace pin", hw + frame + 1, pitch, -18, pan, 0.068)
    for frame, pan in zip(
        CUES["hardware"]["strip"], [-0.5, -0.18, 0.17, 0.48], strict=True
    ):
        touch("stage", hw + frame + 4, 59, pan, -19.5)

    proof = CUES["proof"]
    audit, gate, serving = [start["proof"] + f for f in proof["cuts"]]
    glide(audit, 4.86, 5.63, 0.93, -25.5, (-0.36, 0.29), 2050, (55, 62))
    touch("scan count", audit + proof["scan"] + 4, 59, -0.29, -19)
    note("zero clones", audit + proof["clones"] + 4, 71, -19, 0.38, 0.103)
    glide(gate, 2.19, 2.78, -0.97, -27.5, (0.31, -0.23), 2140, (57, 64))
    # The mechanical stop lands on the first visible coral frame. The low
    # pitch descent beneath it runs with the underline as it draws.
    reject = gate + proof["reject"] + 1
    stop = take(keys, 1.467, 1.61, 0.57)
    contact("blocked", reject, soften(shape(stop, 125, 1350), 3), -22.5, -0.16)
    t = signal(0.34)
    pitch = hz(40) * t + (hz(48) - hz(40)) * (1 - np.exp(-t * 17)) / 17
    damp = curve(t / 0.014) * curve((0.34 - t) / 0.22) * np.exp(-t * 7)
    voice = damp * (np.sin(TAU * pitch) + 0.41 * np.sin(2 * TAU * pitch))
    contact("reward zero", reject + 1, voice, -18.5, -0.11)
    glide(serving + 10, 2.08, 2.76, 0.87, -25.5, (-0.19, 0.52), 3300, (62, 69))
    for frame, pitch in zip(proof["bars"], [66, 74], strict=True):
        note("throughput", serving + frame + 1, pitch, -19, 0.26, 0.073)

    # A fast burst of several printed characters can share a single keystroke.
    # Derive all contacts from the renderer's per-character exposure schedule.
    code = start["code"]
    timing = CUES["code"]
    kernel = read_json("evidence")["kernel"]
    printed = read_json("typing")
    centers = [
        156,
        240,
        396,
        585,
        920,
        1035,
        1127,
        1291,
        1842,
        1939,
        2073,
        2931,
        3221,
        3324,
        4242,
        4361,
        4467,
        4644,
        4790,
    ]
    hand = np.random.default_rng(76)
    next_at = 0
    previous = None
    for i, (char, frame) in enumerate(zip(kernel, printed, strict=True)):
        if char.isspace() or (frame < next_at and i != len(kernel) - 1):
            continue
        ms = hand.choice([v for v in centers if v != previous])
        previous = ms
        key = take(keys, (ms - 10) / 1000, (ms + 52) / 1000, hand.uniform(0.78, 1.015))
        voice = soften(shape(key, 260, 3780), 4.2)
        level = hand.uniform(-29.7, -24.7)
        contact(
            "key", code + frame, voice, level, hand.uniform(-0.32, -0.16), depth=0.19
        )
        next_at = frame + int(hand.integers(2, 5))

    for marker, pitch, db in zip(
        timing["markers"], [62, 71, 79], [-19.5, -18.75, -18], strict=True
    ):
        note("curve point", code + marker + 2, pitch, db, 0.34, 0.116, 0.17)
    passed = code + timing["verified"] + 1
    glide(passed, 0.37, 0.93, -1.04, -29.5, (-0.13, 0.18), 2300, (55, 62, 71))
    note("D1-D4 passed", passed, 67, -18.5, -0.22, 0.183)
    note("second speedup", code + timing["examples"][1] + 4, 74, -21, -0.1, 0.14)

    board = start["results"]
    rows = CUES["results"]
    glide(board + 6, 2.09, 3.36, 0.79, -25.8, (-0.36, 0.28), 1980, (57, 64, 69))
    # One ascending phrase. The base has no bar, so follow its label instead.
    for i, (row, pitch) in enumerate(
        zip(
            rows["internal"] + rows["external"],
            [62, 64, 69, 71, 74, 76, 78],
            strict=True,
        )
    ):
        frame = board + row + rows["barLead"] + 1
        note(
            "row label" if i == 3 else "row bar",
            frame,
            pitch,
            -17.8 if i != 3 else -19.5,
            -0.1 + i * 0.058,
            0.081,
            0.135,
        )
    note("table complete", board + rows["complete"], 74, -19.5, 0, 0.22, 0.19)
    # Leave the entire end card, including the credit fade, to the original score.
    assert not np.any(track[(board + rows["signature"]) * SR // FPS :])
    events = [
        {"frame": frame, "sample": frame * SR // FPS, "cue": label}
        for frame, label in sorted(log)
    ]
    (HERE / "out" / "cue-sheet.json").write_text(
        json.dumps(events, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{len(events)} effects synced at {SR // FPS} samples/frame")
    return track


def save(path, samples):
    peak = np.max(abs(samples))
    if peak >= 1:
        raise ValueError(f"Audio would clip at {path}: {peak}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((2, 2, SR, 0, "NONE", "not compressed"))
        audio.writeframes((samples * 32767).round().astype("<i2").tobytes())
    print(
        f"{path.name}  peak {20 * np.log10(peak):.2f} dBFS  RMS {10 * np.log10(np.mean(samples**2)):.2f} dBFS"
    )


def main():
    score()
    t = np.arange(len(mix)) / SR
    envelope = curve(t / 0.18) * curve((SECONDS - t) / 1.21)
    # Keep the approved score's dynamics and gain independent of the effects.
    music = np.tanh(mix * envelope[:, None] * 4.05) * 0.91
    save(HERE / "out" / "music-only.wav", music)
    save(HERE / "public" / "soundtrack.wav", music + effects())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Batch-transcribe voice-memo/*.m4a with whisper.cpp.

Fixed-language files run in one pass; mixed-language files are split at
silences into <=MAX_CHUNK s chunks, each auto-detected, then stitched.
"""
import json, os, re, subprocess, sys, tempfile, time, unicodedata

SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "voice-memo"))
OUT = os.path.join(SRC, "transcripts")
MODEL = os.path.expanduser("~/.cache/whisper.cpp/ggml-large-v3-turbo-q5_0.bin")
MAX_CHUNK = 28.0

JA_PROMPT = ("ソフトウェアアーキテクチャのカンファレンス講演です。"
             "AI、LLM、Domain-Driven Design、マイクロサービス、モダナイゼーション、"
             "Platform Engineering、API、Kubernetes などの用語が出てきます。")
EN_PROMPT = "A software architecture conference talk about AI, platform engineering, and domain-driven design."

EN = {"AI時代における3つの境界", "ゼロからAAR2億ドルへ", "ソフトウェアエンジニアリングの行方", "構造と境界を共有することで"}
MIXED = {"変化の時代に、何を変え、何を守るのか"}
SKIP = {"調達発注のドメインモデリング実践 (1)"}  # byte-identical duplicate


def ts(t, sep=","):
    ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02}{sep}{ms:03}"


def to_wav(src, dst):
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src,
                    "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", dst], check=True)


def whisper(wavs, lang, prompt=None):
    """Run whisper-cli on wav files (model loaded once); return per-file segment lists."""
    cmd = ["whisper-cli", "-m", MODEL, "-l", lang, "-np", "-oj"]
    if prompt:
        cmd += ["--prompt", prompt]
    for w in wavs:
        cmd += ["-f", w]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    res = []
    for w in wavs:
        with open(w + ".json", encoding="utf-8", errors="replace") as f:
            j = json.load(f)
        segs = [(x["offsets"]["from"] / 1000, x["offsets"]["to"] / 1000, x["text"].strip())
                for x in j.get("transcription", [])]
        res.append((j.get("result", {}).get("language", lang), segs))
    return res


def silence_cuts(wav, dur):
    p = subprocess.run(["ffmpeg", "-nostdin", "-i", wav, "-af", "silencedetect=n=-35dB:d=0.3", "-f", "null", "-"],
                       capture_output=True, text=True)
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", p.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", p.stderr)]
    mids = sorted((a + b) / 2 for a, b in zip(starts, ends))
    cuts, last = [0.0], 0.0
    while dur - last > MAX_CHUNK:
        cand = [m for m in mids if last + 5 < m <= last + MAX_CHUNK]
        last = cand[-1] if cand else last + MAX_CHUNK
        cuts.append(last)
    cuts.append(dur)
    return cuts


def write_out(name, segs):
    segs = [s for s in segs if s[2]]
    with open(os.path.join(OUT, name + ".txt"), "w", encoding="utf-8") as f:
        for a, b, t in segs:
            f.write(f"[{ts(a, '.')[:8]}] {t}\n")
    with open(os.path.join(OUT, name + ".srt"), "w", encoding="utf-8") as f:
        for i, (a, b, t) in enumerate(segs, 1):
            f.write(f"{i}\n{ts(a)} --> {ts(b)}\n{t}\n\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(f for f in os.listdir(SRC) if f.endswith(".m4a"))
    # mixed last (slowest), then by size
    files.sort(key=lambda f: (unicodedata.normalize("NFC", f[:-4]) in MIXED, os.path.getsize(os.path.join(SRC, f))))
    for fn in files:
        name = unicodedata.normalize("NFC", fn[:-4])
        if name in SKIP or os.path.exists(os.path.join(OUT, name + ".txt")):
            print(f"skip {name}", flush=True); continue
        t0 = time.time()
        with tempfile.TemporaryDirectory() as td:
            wav = os.path.join(td, "a.wav")
            to_wav(os.path.join(SRC, fn), wav)
            if name in MIXED:
                dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                                     "-of", "csv=p=0", wav]))
                cuts = silence_cuts(wav, dur)
                chunks = []
                for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
                    c = os.path.join(td, f"c{i:04}.wav")
                    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", wav, "-ss", str(a),
                                    "-to", str(b), "-c", "copy", c], check=True)
                    chunks.append((a, c))
                res = whisper([c for _, c in chunks], "auto")
                segs, langs = [], {}
                for (off, _), (lang, ss) in zip(chunks, res):
                    langs[lang] = langs.get(lang, 0) + 1
                    segs += [(off + x, off + y, t) for x, y, t in ss]
                info = f"mixed chunks={len(chunks)} {langs}"
            else:
                lang = "en" if name in EN else "ja"
                segs = whisper([wav], lang, EN_PROMPT if lang == "en" else JA_PROMPT)[0][1]
                info = lang
        write_out(name, segs)
        print(f"done {name} [{info}] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

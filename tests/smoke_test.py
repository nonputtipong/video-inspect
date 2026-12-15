#!/usr/bin/env python3
"""End-to-end smoke test: every script on a generated clip, on any OS. Python stdlib only.

Builds a 6 s clip (a test pattern with "VIDEO INSPECT 2026" printed near the top, a hard
cut to colour bars at 3 s, a tone, and a noise burst 80 ms after the cut) inside
a folder with a Thai name and a space, plus an MPEG-TS copy, then runs index, frames,
check, study and compare on them and checks the outputs make sense.

Usage:  python -I tests/smoke_test.py
Env:    VI_SMOKE_TRANSCRIPT=1  also run faster-whisper (downloads it and the `tiny` model
                               once via uv; needs network) and check.py's script check.
Needs ffmpeg 5.1+ and ffprobe; OCR (Vision or Tesseract) is used when present.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Windows pipes default to the ANSI code page and `python -I` ignores PYTHONUTF8, so printing
# the Thai folder name would crash (the scripts get the same fix from common.py).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
TEXT_PNG = Path(__file__).resolve().parent / "fixtures" / "text.png"   # printed text for OCR
CUT_AT = 3.0
HIT_LATE_MS = 80                       # the noise burst starts this long after the cut
failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("ok    " if ok else "FAIL  ") + what, flush=True)
    if not ok:
        failures.append(what)


def run(script: str, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    r = subprocess.run([sys.executable, "-I", str(SCRIPTS / script), *args], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", env=env)
    if r.returncode:
        print(f"--- {script} exited {r.returncode}:\n{r.stderr[-1500:]}", flush=True)
    return r


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def main() -> None:
    root = Path(tempfile.mkdtemp(prefix="vi_smoke_"))
    try:
        folder = root / "วิดีโอ ทดสอบ"          # non-ASCII name with a space
        folder.mkdir()
        mp4, ts = folder / "คลิป.mp4", folder / "clip.ts"
        # Allow for AAC smearing and isolate the OCR line from the moving test pattern.
        ffmpeg("-f", "lavfi", "-i", f"testsrc=s=640x360:r=30:d={CUT_AT}",
               "-f", "lavfi", "-i", f"smptebars=s=640x360:r=30:d={CUT_AT}",
               "-f", "lavfi", "-i", f"sine=frequency=440:duration={2 * CUT_AT},volume=0.2", "-i", str(TEXT_PNG),
               "-f", "lavfi", "-i", f"anoisesrc=d=0.02:a=0.6:seed=1,adelay={int(CUT_AT * 1000) + HIT_LATE_MS}:all=1",
               "-filter_complex", "[3:v]pad=640:144:0:12:white[text];[0:v][text]overlay=0:0,format=yuv420p[a];[a][1:v]concat=n=2:v=1:a=0[v];"
                                  "[2:a][4:a]amix=inputs=2:normalize=0:duration=first[au]",
               "-map", "[v]", "-map", "[au]",
               "-c:v", "libx264", "-g", "60", "-pix_fmt", "yuv420p", "-c:a", "aac", str(mp4))
        ffmpeg("-i", str(mp4), "-c", "copy", "-f", "mpegts", str(ts))
        print(f"clip: {mp4}  (temp dir: {tempfile.gettempdir()})", flush=True)

        # index.py, with OCR when an engine is installed
        r = run("index.py", str(mp4), "--out-dir", str(root / "idx"), "--ocr")
        check(r.returncode == 0 and "INDEX:" in r.stdout, "index.py runs")
        idx = json.loads((root / "idx" / "index.json").read_text(encoding="utf-8"))
        cuts = [s["start_s"] for s in idx["shots"][1:]]
        check(len(cuts) == 1 and abs(cuts[0] - CUT_AT) < 0.1, f"one cut found at {CUT_AT}s (got {cuts})")
        check(idx["has_audio"] and idx["silence_s"] == 0, "audio seen, no silence")
        watch = root / "portable"
        tx = root / "timed.json"
        tx.write_text(json.dumps({"duration_s": 6, "segments": [
            {"t_ms": 2900, "end_ms": 3200, "text": "across the cut"}]}), encoding="utf-8")
        r = run("understand.py", str(mp4), "--out-dir", str(watch), "--transcript", str(tx))
        check(r.returncode == 0 and "WATCH:" in r.stdout, "portable guide runs with supplied transcript")
        guide = (watch / "WATCH.md").read_text(encoding="utf-8")
        check(guide.count("across the cut") == 2 and "boundary +" in guide, "speech spans both shots and sound follows cut")
        check(str(root) not in guide and (watch / "grid_000.png").is_file() and (watch / "audio.wav").is_file(),
              "guide uses portable media without absolute paths")
        coverage = json.loads((watch / "coverage.json").read_text())
        check(coverage["fps"] is None and coverage["source_frames"] == 180 and coverage["inspected_frames"] == 0,
              "adaptive coverage starts with no claimed inspections")
        fixed = root / "fixed"
        run("understand.py", str(mp4), "--out-dir", str(fixed), "--fps", "5", "--transcript", str(tx))
        cov = fixed / "coverage.json"
        before = json.loads(cov.read_text())
        check(before["extracted_frames"] == 30 and before["skipped_frames"] == 150 and before["pending_frames"] == 30,
              "5 fps keeps 30 distinct source frames, including the static hold")
        run("understand.py", "--out-dir", str(fixed), "--reviewed", "2", "2")
        after = json.loads(cov.read_text())
        check(after["inspected_frames"] == 14 and after["pending_frames"] == 16,
              "the partial last grid counts once, excluding empty cells")
        run("understand.py", "--out-dir", str(fixed), "--reviewed", "1")
        check(json.loads(cov.read_text())["inspected_frames"] == 30, "review progress accumulates")
        ntsc = root / "ntsc.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=r=30000/1001:s=144x128:d=1", "-c:v", "libx264", str(ntsc))
        run("understand.py", str(ntsc), "--out-dir", str(root / "native"), "--fps", "29.97")
        native = json.loads((root / "native" / "coverage.json").read_text())
        check(native["extracted_frames"] == 30 and native["skipped_frames"] == 0,
              "rounded native fps keeps every frame of 30000/1001 video")
        check(idx["tempo"] is None and idx["swells"] == [], "a steady tone has no beat and no swell")
        check(bool(idx["onsets"]) and "click-like" in idx["onsets"][0].get("label", ""),
              f"the 20 ms noise burst is labelled by its shape ({[o.get('label') for o in idx['onsets'] or []]})")
        offsets = [p["offset_ms"] for p in idx["cut_sync"] or []]
        check(len(idx["onsets"] or []) == 1 and len(offsets) == 1 and abs(offsets[0] - HIT_LATE_MS) <= 15,
              f"one hit, {HIT_LATE_MS} ms after the cut (got {idx['onsets']}, offsets {offsets})")
        if idx["ocr_backend"]:
            texts = idx["onscreen_text"]
            hits = [o for o in texts if "INSPECT" in o["text"].upper()]
            check(bool(hits), f"{idx['ocr_backend']} OCR read the printed text ({[o['text'] for o in texts][:6]})")
            check(bool(hits) and hits[0]["start_s"] < 0.5 and abs(hits[0]["end_s"] - CUT_AT) < 0.6,
                  "printed text spans the first shot (0-3 s)")
            check(bool(hits) and 0.05 < hits[0]["box"][1] < 0.2, f"its box sits near the top of the frame ({hits[:1]})")
            check(all(o["box"] and len(o["box"]) == 4 for o in texts), "every OCR span has a screen box")
        else:
            print("skip  OCR (no Vision or Tesseract here)", flush=True)

        # index.py on the .ts with a range: cut time must match the mp4
        r = run("index.py", str(ts), "--out-dir", str(root / "idx_ts"), "--start", "1", "--end", "5")
        ts_idx = json.loads((root / "idx_ts" / "index.json").read_text(encoding="utf-8"))
        ts_cuts = [s["start_s"] for s in ts_idx["shots"][1:]]
        check(len(ts_cuts) == 1 and abs(ts_cuts[0] - CUT_AT) < 0.1, f".ts --start 1 --end 5: cut at {CUT_AT}s (got {ts_cuts})")
        check(abs(ts_idx["shots"][0]["start_s"] - 1) < 0.01 and abs(ts_idx["shots"][-1]["end_s"] - 5) < 0.01,
              ".ts range is exactly 1-5 s")
        ts_offsets = [p["offset_ms"] for p in ts_idx["cut_sync"] or []]
        check(len(ts_offsets) == 1 and ts_offsets[0] is not None and abs(ts_offsets[0] - HIT_LATE_MS) <= 15,
              f".ts range: the hit is still {HIT_LATE_MS} ms after the cut (got {ts_offsets})")

        # One second of digital silence: its loudness reads -inf, and the series must keep its place in time
        gap = folder / "gap.mp4"
        ffmpeg("-i", str(mp4), "-c:v", "copy", "-af", "volume=0:enable='between(t,1,2)'", "-c:a", "aac", str(gap))
        run("index.py", str(gap), "--out-dir", str(root / "idx_gap"), "--min-silence", "0.5")
        gap_idx = json.loads((root / "idx_gap" / "index.json").read_text(encoding="utf-8"))
        series = gap_idx["loudness"]["momentary"]
        check(len(series) in (60, 61) and series[15] < -60 and series[45] > -60 and len(gap_idx["silences"]) == 1,
              f"loudness series keeps its timing through a silent second ({len(series)} values for 6 s)")

        # A file whose sound starts 100 ms after its picture: hits must stay on the picture's clock
        late = folder / "late.mkv"
        ffmpeg("-i", str(mp4), "-itsoffset", "0.1", "-i", str(mp4), "-map", "0:v", "-map", "1:a", "-c", "copy", str(late))
        run("index.py", str(late), "--out-dir", str(root / "idx_late"))
        late_offsets = [p["offset_ms"] for p in json.loads(
            (root / "idx_late" / "index.json").read_text(encoding="utf-8"))["cut_sync"] or []]
        check(len(late_offsets) == 1 and late_offsets[0] is not None and abs(late_offsets[0] - HIT_LATE_MS - 100) <= 15,
              f"sound stream starting 100 ms late: the hit reads {HIT_LATE_MS + 100} ms after the cut (got {late_offsets})")

        # sheet.py: one picture of the sound under the shots, from the same index
        r = run("sheet.py", str(mp4), "--out-dir", str(root / "sheets"), "--index", str(root / "idx" / "index.json"))
        sheets = json.loads((root / "sheets" / "sheets.json").read_text(encoding="utf-8")) if r.returncode == 0 else {}
        size = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                               sheets["sheets"][0]["path"]] if sheets else ["ffprobe", "-version"],
                              capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip()
        check("SHEETS:" in r.stdout and len(sheets.get("sheets", [])) == 1 and size == "1568,572",
              f"sheet.py writes one 1568x572 sheet for the 6 s clip (got {size!r})")
        timeline = (root / "idx" / "index.md").read_text(encoding="utf-8")
        check("## Sound timeline" in timeline and "hit: short bright transient (click-like); " in timeline,
              "index.md has the sound timeline with the labelled hit and its cut")

        # frames.py: default mode from the index, and exact moments on mp4 vs .ts
        r = run("frames.py", str(mp4), "--out-dir", str(root / "fr"), "--index", str(root / "idx" / "index.json"))
        man = json.loads((root / "fr" / "manifest.json").read_text(encoding="utf-8"))
        check(r.returncode == 0 and man["grids"] and all(Path(g["path"]).exists() for g in man["grids"]),
              f"frames.py writes grids ({man['frames_used']} frames)")
        check({c.get("shot") for g in man["grids"] for c in g["cells"]} >= {0, 1}, "both shots appear in the grids")

        # gray_thumbs feeds frames.py's dedup and index.py's OCR skip; a short count turns both off silently.
        # Identical stills (a static shot) are the case that broke: the concat input gives them bad timestamps.
        thumbs = folder / "thumbs"
        thumbs.mkdir()
        ffmpeg("-f", "lavfi", "-i", "color=gray:s=480x270", "-frames:v", "6", str(thumbs / "k_%05d.jpg"))
        sys.path.insert(0, str(SCRIPTS))
        import common
        n = len(common.gray_thumbs(sorted(thumbs.glob("*.jpg"))))
        check(n == 6, f"one thumbnail per image for dedup (got {n} of 6)")
        at = "0.5,2.9,3.1,5.9"
        for name, clip in (("mp4", mp4), ("ts", ts)):
            run("frames.py", str(clip), "--out-dir", str(root / f"at_{name}"), "--at", at, "--no-labels")
        cells = [[c["t_ms"] for g in json.loads((root / f"at_{n}" / "manifest.json").read_text(encoding="utf-8"))["grids"]
                  for c in g["cells"]] for n in ("mp4", "ts")]
        check(cells[0] == cells[1] == [500, 2900, 3100, 5900], f"--at gives the same 4 moments on mp4 and .ts ({cells})")
        p = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(root / "at_mp4" / "grid_000.png"),
                            "-i", str(root / "at_ts" / "grid_000.png"), "-lavfi", "psnr", "-f", "null", "-"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        check("average:inf" in p.stderr, ".ts frames are pixel-identical to the mp4's")

        # check.py
        terms = root / "terms.txt"
        terms.write_text("0\n", encoding="utf-8")
        cues = root / "cues.txt"
        cues.write_text(f"{CUT_AT + HIT_LATE_MS / 1000}\n1.5\n", encoding="utf-8")   # the burst, and nothing
        r = run("check.py", str(mp4), "--out-dir", str(root / "ck"), "--expect-size", "640x360",
                "--expect-fps", "30", "--terms", str(terms), "--sync-tol", "40",
                "--cues", str(cues))
        ck = json.loads((root / "ck" / "check.json").read_text(encoding="utf-8"))
        byname = {c["name"]: c for c in ck["checks"]}
        check(r.returncode == 0 and byname["size"]["pass"] and byname["fps"]["pass"], "check.py: size and fps PASS")
        check(byname["black frames"]["pass"] is True, "check.py: no black frames")
        check(byname["cut sync"]["pass"] is False and "+" in byname["cut sync"]["detail"],
              f"check.py --sync-tol 40: the hit {HIT_LATE_MS} ms late is a FIX ({byname['cut sync']['detail']})")
        check(byname["clipping"]["pass"] is True and byname["loudness jumps"]["pass"] is True,
              "check.py: no clipping, no loudness jump")
        check("LRA" in byname["loudness"]["detail"] and ck["measures"]["lra_lu"] is not None,
              f"check.py: loudness range reported ({byname['loudness']['detail']})")
        check(byname["music over voice (rule of thumb)"]["pass"] is None,
              "check.py: music over voice SKIPPED without a transcript")
        check(byname["buried effects (rule of thumb)"]["pass"] is False
              and byname["buried effects (rule of thumb)"]["detail"].startswith("1 of 2"),
              f"check.py --cues: the burst stands out, the cue with nothing at it doesn't "
              f"({byname['buried effects (rule of thumb)']['detail']})")
        check((byname["overlay zones"]["pass"] is None) == (idx["ocr_backend"] is None),
              "check.py: overlay zones SKIPPED only without OCR")

        # study.py and compare.py
        r = run("study.py", str(mp4), "--out-dir", str(root / "st"), "--no-transcript",
                "--profile", str(root / "profile.json"))
        check(r.returncode == 0 and (root / "st" / "study.md").exists(), "study.py runs")
        check("| 6.0s | 1 | 10 |" in (root / "st" / "study.md").read_text(encoding="utf-8"),
              "study.py: one cut in 6 s is 10 cuts a minute (two shots are one cut)")
        check("| 100% | +" in (root / "st" / "study.md").read_text(encoding="utf-8"),
              "study.py: the cut has a hit, and it lands late")
        # The clip held against a profile of itself: every measure it has falls inside
        prof = json.loads((root / "profile.json").read_text(encoding="utf-8")) if (root / "profile.json").exists() else {}
        check(prof.get("metrics", {}).get("pct_cuts_with_hit", {}).get("median") == 100,
              f"study.py --profile saves the references' numbers ({sorted(prof.get('metrics', {}))})")
        run("check.py", str(mp4), "--out-dir", str(root / "ck3"), "--expect-size", "640x360", "--expect-fps", "30",
            "--profile", str(root / "profile.json"))
        ck3 = json.loads((root / "ck3" / "check.json").read_text(encoding="utf-8")).get("profile", {})
        check(ck3.get("measured", 0) >= 5 and ck3.get("inside") == ck3.get("measured")
              and "## Against your references" in (root / "ck3" / "check.md").read_text(encoding="utf-8"),
              f"check.py --profile: {ck3.get('inside')} of {ck3.get('measured')} measures inside its own profile")
        a, b = root / "a.png", root / "b.png"
        ffmpeg("-ss", "1", "-i", str(mp4), "-frames:v", "1", str(a))
        ffmpeg("-ss", "4", "-i", str(mp4), "-frames:v", "1", str(b))
        r = run("compare.py", "--stills", str(a), "--refs", str(b), "--out-dir", str(root / "cmp"))
        check(r.returncode == 0 and (root / "cmp" / "compare.md").exists(), "compare.py runs")

        # transcript.py via uv + faster-whisper, then check.py's script check offline from cache
        if os.environ.get("VI_SMOKE_TRANSCRIPT") == "1":
            env = {**os.environ, "WHISPER_MODEL": "tiny"}
            tx = root / "tx.json"
            r = run("transcript.py", str(mp4), "--out", str(tx), "--lang", "en", "--source", "faster",
                    "--allow-network", env=env)
            check(r.returncode == 0 and json.loads(tx.read_text(encoding="utf-8"))["source"] == "faster",
                  "transcript.py: faster-whisper via uv")
            script = root / "script.txt"
            script.write_text("hello\n", encoding="utf-8")
            run("check.py", str(mp4), "--out-dir", str(root / "ck2"), "--script", str(script), env=env)
            ck2 = {c["name"]: c for c in json.loads((root / "ck2" / "check.json").read_text(encoding="utf-8"))["checks"]}
            check(ck2["script vs speech"].get("skipped") is not True, "check.py: script check ran offline from the cache")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n{'FAILED: ' + str(len(failures)) if failures else 'ALL OK'}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

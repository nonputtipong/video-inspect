# video-inspect

A portable video and image inspection skill. Local scripts measure the media and the receiving agent interprets the evidence. The scripts work offline by default. They do not require Astra or an API key.

## Use with any agent

Download the [latest release](https://github.com/nonputtipong/video-inspect/releases/latest), extract the source archive and rename the extracted folder to `video-inspect`. Place it in your agent's skills directory or open [SKILL.md](SKILL.md) as instructions. If the agent cannot run commands, prepare the files on a computer with Python, FFmpeg and ffprobe. From the unpacked folder run

```bash
uv run --no-project python -I scripts/understand.py clip.mp4 --out-dir watch
```

Sampling defaults to adaptive. For a fixed rate, ask “Watch this at 10 FPS” or append `--fps 10` to the command above. Each nonempty 100 ms interval contributes its first frame. Use a positive rate up to the reported source FPS. At the source rate every frame is kept, including static holds. A fixed rate bypasses the adaptive 2,048-sample cap. Large videos can take substantial time and disk space.

After examining all populated cells in grids 1 and 2, record progress with

```bash
uv run --no-project python -I scripts/understand.py --out-dir watch --reviewed 1 2
```

`coverage.json` counts distinct source frames. Extracted plus skipped equals the source total. Inspected plus pending equals extracted. Inspection starts at zero and relies on explicit review marks. Numbers follow WATCH.md, where Grid 1 is grid_000.png. The lists under `grids` hold sample IDs shared across repeated cells, not source frame numbers.

Plain `python3 -I` also works. Choose a new output directory. Open `watch/WATCH.md` with its PNG grids and optional WAV soundtrack. The guide aligns samples, recognized text, sound onsets, pauses and available speech by shot. Supply `--transcript transcript.json` from transcript.py if available. Text-only models can reason about those timings and words but cannot independently verify the images. No files are uploaded by this command. The output contains recognizable frames and audio, so share it only with an authorized recipient.

In Codex, ask for “video-inspect with Astra” to pair the local checks with GPT-6.3 Astra Video Understanding. Native review sends the selected media for processing. The scripts remain offline by default. The agent follows [SKILL.md](SKILL.md) and uses the timestamped `review` entries in `check.json` to revisit suspected freezes, glitches, black frames and silences.

## What it does

- **Understand a video.** The shot index tracks cuts, motion, light, pauses, sound hits and beats. Use the timestamped grids, available transcript and OCR results to follow the action. The portable guide records sampling coverage and lets reviewers mark completed grids.
- **See the sound.** Audio sheets put a spectrogram, waveform and loudness strip under the shot thumbnails, with cuts, sound hits and beats marked in different colours, one picture per 30 seconds.
- **Check a render before posting.** It produces one PASS/FIX report (SKIPPED for checks a missing tool can't run) covering size, fps, duration, loudness (LUFS), loudness range and true peak, clipping, sudden loudness jumps, music too close to the voice, planned sound effects that are buried, silences, black, frozen or glitch frames, shot count, sound hits that land off their cuts (`--sync-tol`), label spelling, text hidden under TikTok/Reels/Shorts buttons, and script vs speech.
- **Study reference videos.** It measures cuts per minute, median shot length, sound hits and how they sit on the cuts, tempo and cuts on the beat, silence %, words per minute and an on-screen label timeline.
- **Hold a render against your references.** `study.py --profile` saves the middle and spread of your reference videos' numbers; `check.py --profile` shows where a render falls outside them and at which moments. The profile is always your own picks.
- **Compare stills with references.** It makes side-by-side boards plus measured brightness, contrast, saturation, warmth, shadows, highlights, fine detail and palette, and flags where a still falls outside the references' range.

## Requirements

- **Python 3.9+.** The scripts use only the standard library.
- **ffmpeg 5.1+ and ffprobe** on your `PATH` (`brew install ffmpeg`, `apt install ffmpeg`, or `winget install Gyan.FFmpeg`).
- **OCR** (optional, for on-screen text), either:
  - macOS with `swiftc` (Xcode Command Line Tools). It uses Apple Vision, which reads small and stylized text best. A small helper is compiled into `bin/` on first use.
  - or [Tesseract](https://github.com/tesseract-ocr/tesseract) on any platform (`brew install tesseract`, `apt install tesseract-ocr`, or the [UB Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki) on Windows; add its folder to `PATH`). Each language needs its data file, for example `tha.traineddata` for Thai. Tesseract also gives screen positions, so the overlay-zone checks work, but it finds fewer words than Vision.
- **Transcripts** (optional), either:
  - [`uv`](https://docs.astral.sh/uv/) with `mlx-whisper` on Apple Silicon. It runs `mlx-whisper` (`whisper-large-v3-turbo`) through `uvx --offline`. The package and model must already be cached. Run once with `--allow-network` to download them.
  - or [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) on any platform, also run through `uv` (`uv run --with faster-whisper`), so nothing is installed into your system Python. The first run needs `--allow-network` to download the package and model (`base` by default; set `WHISPER_MODEL`, for example `small`, for a different one). After that it runs offline.
  - or ElevenLabs (paid). It is off unless you pass `--source elevenlabs --allow-paid` **and** set `VIDEO_INSPECT_ALLOW_PAID=1`. The key comes from `ELEVENLABS_API_KEY` in your shell. `.env` files are never read.
- **Videos from a URL** (optional): [yt-dlp](https://github.com/yt-dlp/yt-dlp). The scripts read local files only, so Claude asks first, downloads the video with yt-dlp, then inspects the file. For YouTube links yt-dlp also needs [deno](https://deno.com) and its solver scripts; a uv or pipx install gets them with `"yt-dlp[default]"`.

It works best on macOS (Apple Silicon). On Linux and Windows, use Tesseract and faster-whisper. On Windows, run the scripts with `python` or `py -3` instead of `python3`. Every script is tested on Windows, Linux and macOS by GitHub Actions (see Usage), including file and temp-folder paths with Thai characters.

## Installation

For a stable version, follow the release instructions above. To install the current main branch directly in Claude Code, clone the repository into the skills directory.

```bash
git clone https://github.com/nonputtipong/video-inspect.git ~/.claude/skills/video-inspect
```

On Windows (PowerShell), the skills folder is under your user profile:

```powershell
git clone https://github.com/nonputtipong/video-inspect.git "$env:USERPROFILE\.claude\skills\video-inspect"
```

Or install it as a plugin, from inside Claude Code:

```text
/plugin marketplace add nonputtipong/video-inspect
/plugin install video-inspect@video-inspect
```

Use one of the two, not both, or Claude sees the skill twice.

Claude Code picks it up the next time a session starts. Then just ask, for example "check this render before I post it" or "watch this video and summarize it".

## Usage

An agent with shell access can run these commands, or you can run them directly. Each script prints the path of its report on its last line.

```bash
# Understand a video
python3 -I scripts/transcript.py clip.mp4 --out work/transcript.json --lang en
python3 -I scripts/index.py clip.mp4 --out-dir work --ocr
python3 -I scripts/frames.py clip.mp4 --out-dir work --index work/index.json

# The sound as pictures: spectrogram, waveform, loudness, cuts, hits, beats
python3 -I scripts/sheet.py clip.mp4 --out-dir work --index work/index.json

# One moment, close up
python3 -I scripts/frames.py clip.mp4 --out-dir work --at 4:32,7:10 --cells 16

# Check a vertical render before posting
python3 -I scripts/check.py render.mp4 --out-dir work \
  --expect-size 1080x1920 --expect-fps 60 --expect-lufs -14 --max-peak -1 \
  --terms terms.txt --script script.txt

# Study reference videos, and save their profile
python3 -I scripts/study.py ref1.mp4 ref2.mp4 ref3.mp4 --out-dir work --profile work/profile.json

# Hold a render against that profile
python3 -I scripts/check.py render.mp4 --out-dir work/check --profile work/profile.json

# Compare renders with reference images
python3 -I scripts/compare.py --stills a.png b.png --refs refs/ --out-dir work
```

See [`SKILL.md`](SKILL.md) for review instructions or run any script with `--help` for its options.

Self-tests for the picture checks, for how frames.py spreads frames by motion, for the sound measures and for the sheet marks:

```bash
uv run --no-project --with numpy python -I scripts/test_check_picture.py
```

```bash
python3 -I scripts/test_frames_plan.py
```

```bash
python3 -I scripts/test_audio.py
```

```bash
python3 -I scripts/test_sheet.py
```

End-to-end smoke test (every script on a generated clip; set `VI_SMOKE_TRANSCRIPT=1` to include faster-whisper). GitHub Actions runs it on Windows, Linux and macOS with Python 3.9 and 3.13:

```bash
python3 -I tests/smoke_test.py
```

## Project structure

```
SKILL.md                      Instructions for the reviewing agent
scripts/
  understand.py               Portable viewing guide, FPS selection and review coverage
  common.py                   Shared helpers: fenced temp folders, OCR backends, ffprobe
  index.py                    Shot index: cuts, motion, light, sound hits, silences, OCR text
  audio.py                    Sound measures: hit onsets every 5 ms and their shape labels,
                              hit-to-cut offsets, tempo and beats, swells, mix checks,
                              reference profile
  frames.py                   Picks the frames worth seeing and tiles them into timestamped grids
  sheet.py                    Audio sheets: spectrogram, waveform, loudness and marks under the shots
  transcript.py               Local Whisper transcript (paid ElevenLabs only when unlocked)
  check.py                    Pre-posting QA report (PASS/FIX), and a render against a profile
  study.py                    Pacing, sound and label stats across reference videos; saves a profile
  compare.py                  Stills vs reference images: boards and look stats
  ocr.swift                   macOS Vision OCR helper (compiled to bin/ on first use)
  test_check_picture.py       Self-test for check.py's frozen and glitch frame detection
  test_frames_plan.py         Self-test for frames.py's motion-weighted fill frames
  test_audio.py               Self-test for audio.py on generated sounds with known answers
  test_sheet.py               Self-test for where sheet.py draws its marks
tests/
  smoke_test.py               End-to-end test of every script (run by GitHub Actions)
  fixtures/text.png           Printed text the smoke test overlays for OCR
.github/workflows/test.yml    CI on Windows, Linux and macOS
.claude-plugin/
  marketplace.json            Lets the repo be installed as a Claude Code plugin
```

## Safety defaults

- No paid calls and no network by default (see Requirements).
- Scripts only delete their own `vi_*` folders inside the system temp directory.

## License

[MIT](LICENSE)

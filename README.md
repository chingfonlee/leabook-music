# leabook-music

**[English](./README.md)** | **[繁體中文](./README.zh-TW.md)**

End-to-end **Song Audio → Numbered Musical Notation (Jianpu / 簡譜) + Guitar Chords + Traditional Chinese Lyrics PDF** pipeline.

Turn any `.mp3` / `.wav` song into publication-grade, human-editable guitar lead sheets with **automatic Capo optimization**, **beginner-friendly chord simplification**, and **character-aligned Mandarin lyrics**.

---

## Why This Project Exists

No single open-source AI model currently transcribes raw mixed audio directly into **numbered musical notation (1 2 3 4 5 6 7) + guitar chords + Chinese lyrics** in one step. Existing tools either output Western staff notation (MusicXML) or chord-over-lyrics text (ChordPro) without melody.

`leabook-music` bridges this gap with a clean **two-stage architecture** that minimizes cloud GPU cost while maximizing sheet readability and editability:

1. **Cloud GPU Transcription (Google Colab L4 via `colab` CLI)** — Runs only the heavy AI inference (`SheetSage2` + `Demucs` + `WhisperX`), downloads SHA-256 verified structured data (`events.json`, `lyrics_chars.json`, `score.abc`, MIDI), and **automatically shuts down the VM** (~0.16 Compute Units per 4-minute song).
2. **Local CPU Engraving (Windows / Linux, 0 CU, ~1s re-compile)** — Converts the structured data into a clean, human-editable `.jly` text file, automatically centers the vocal octave, calculates the optimal guitar **Capo** fret, simplifies chords into **Easy** / **Standard** / **Original** editions, and compiles publication-grade PDFs via `jianpu-ly` + `GNU LilyPond`.

---

## Architecture

```text
[Mixed Audio .mp3/.wav (+ Optional Lyrics .txt)]
                      │
                      ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Stage 1: Google Colab L4 GPU (Automated Supervisor + Auto-Stop)     │
│                                                                      │
│  • venv_sheetsage (torch 2.8.0+cu126, pinned constraints)            │
│      m-a-p/SheetSage2 → events.json (key, meter, chords, vocal line) │
│                         score.abc, chords.mid, melody_vocal.mid      │
│                                                                      │
│  • venv_lyrics (reuses cached torch 2.8.0+cu126 wheels)              │
│      Demucs (htdemucs) → isolated vocals.wav                         │
│      WhisperX (large-v3 + wav2vec2-zh-cn) + OpenCC 1-to-1 T↔S map    │
│                        → lyrics_chars.json (char-level timestamps)   │
│                                                                      │
│  • Atomic .zip + SHA-256 verification → Immediate `colab stop`       │
└──────────────────────────────────────────────────────────────────────┘
                      │
                      ▼  (Local CPU — 0 CU, edit .jly & re-render in 1s)
┌──────────────────────────────────────────────────────────────────────┐
│  Stage 2: Local Jianpu & Guitar Engraver                             │
│                                                                      │
│  • build_jianpu.py: Movable-Do conversion + median octave centering  │
│  • guitar_difficulty.py: Auto best Capo (0..7) + Easy/Standard/Orig  │
│  • chord_mapper.py: Standard / Harte chords → LilyPond \chordmode    │
│  • render_pdf.py: jianpu-ly + GNU LilyPond + CJK font injection      │
│                                                                      │
│  Outputs: <song>_easy.pdf, <song>_standard.pdf, editable .jly & .png │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Key Features

- **Vocal vs. Instrumental Separation**: Uses SheetSage2's `track == 0` vocal melody stream so lyrics only align to sung notes and skip instrumental intros/solos.
- **Traditional Chinese Forced Alignment**: Converts Traditional → Simplified 1-to-1 via `OpenCC` for `wav2vec2-zh-cn` CTC alignment, then maps every timestamp back to the exact original Traditional character (avoiding OOV drops).
- **Automatic Vocal Octave Centering**: Picks the tonic octave closest to the vocal melody's median MIDI pitch so verses sit naturally in `1..7` without cluttered double-dots.
- **Automatic Guitar Capo & 3-Level Chord Difficulty**:
  - `--capo auto`: Scores Capo frets `0..7` weighted by chord duration to maximize open guitar chords (`C, G, D, A, E, Am, Em, Dm`) while keeping movable-Do jianpu numbers unchanged.
  - `--difficulty easy | standard | original | both`: Default `both` outputs both a **Beginner Easy Edition** (`_easy.pdf`, open triads & `7` chords) and a **Standard Edition** (`_standard.pdf`, keeping `maj7`/`m7`/`sus4`).
- **Crash-Proof Colab Engineering**:
  - Dual isolated `uv venv`s with pinned `constraints_*.txt`, pinned WhisperX commit, and shared `UV_CACHE_DIR` (eliminates PyTorch/TorchAudio ABI drift and duplicate 2.5 GB downloads).
  - Preflight `import + CUDA` smoke check per venv before downloading model weights.
  - Headless env sanitization (`MPLBACKEND=Agg`, `QT_QPA_PLATFORM=offscreen`, Windows `PYTHONHOME` stripping).
  - Detached remote launch, 20s GPU heartbeat daemon, dual watchdogs, CU budget cap, and guaranteed `colab stop` in `finally:`.

---

## Project Structure

```text
leabook-music/
├── colab/
│   ├── supervise.py          # Local Colab CLI supervisor (--dry-run / --smoke-test / full run)
│   ├── job_remote.py         # Remote L4 bootstrapper (dual uv venv + heartbeat + ZIP packager)
│   ├── run_sheetsage2.py     # Stage 1A: m-a-p/SheetSage2 transcription
│   └── run_lyrics_align.py   # Stage 1B: Demucs + WhisperX + OpenCC char-level alignment
├── jianpu/
│   ├── chord_mapper.py       # Standard / Harte chord symbols → LilyPond \chordmode
│   ├── guitar_difficulty.py  # Duration-weighted Capo optimizer & 3-level chord simplifier
│   ├── build_jianpu.py       # events.json + lyrics_chars.json → .jly (+ optional PDF/PNG)
│   └── render_pdf.py         # .jly → .ly → .pdf / .png (CRLF-safe + CJK font injection)
├── examples/
│   └── sample_tw.jly         # 16-bar Traditional Chinese jianpu sample
├── tests/
│   └── test_pipeline_offline.py
├── inputs/                   # Place .mp3/.wav audio (and optional .txt lyrics) here
└── outputs/                  # Generated runs (gitignored)
```

---

## Quick Start

### 1. Local Prerequisites (Windows)

```powershell
# Install GNU LilyPond
winget install --id LilyPond.LilyPond --exact

# Create project virtual environment & install jianpu-ly
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe jianpu-ly

# (For Colab L4 runs) Install & authenticate google-colab-cli >= 0.8.0
uv tool install google-colab-cli
```

### 2. Run Offline Verification (0 CU, No Colab Required)

```powershell
.venv\Scripts\python.exe tests\test_pipeline_offline.py
.venv\Scripts\python.exe colab\supervise.py --dry-run
```

### 3. Colab L4 Boot-and-Stop Smoke Test (~0.00 CU)

```powershell
.venv\Scripts\python.exe colab\supervise.py --smoke-test --workdir outputs\smoke_test
```

### 4. Transcribe a Real Song → Easy & Standard Guitar Jianpu PDFs

```powershell
# Place your audio in inputs/ (optional matching lyrics .txt improves lyric accuracy)
.venv\Scripts\python.exe colab\supervise.py `
  --input inputs\song.mp3 `
  --lyrics inputs\song.txt `
  --capo auto --difficulty both
```

### 5. Re-Render Locally After Changing Capo, Difficulty, or Editing `.jly` (0 CU, ~1s)

```powershell
# Switch Capo or difficulty locally without re-running AI
.venv\Scripts\python.exe -m jianpu.build_jianpu `
  --events outputs\colab_run\results\song\events.json `
  --lyrics outputs\colab_run\results\song\lyrics_chars.json `
  --out outputs\colab_run\results\song\song_easy.jly `
  --title "Song Title" --capo auto --difficulty easy --render-pdf --png

# Re-compile after hand-editing lyrics/chords/notes in .jly
.venv\Scripts\python.exe jianpu\render_pdf.py outputs\colab_run\results\song\song_easy.jly --output-dir outputs\colab_run\results\song --png
```

---

## Upstream Credits & Licenses

- [m-a-p/SheetSage2](https://huggingface.co/m-a-p/SheetSage2) (CC BY-NC — check upstream license for commercial use)
- [Demucs](https://github.com/facebookresearch/demucs) & [WhisperX](https://github.com/m-bain/whisperx)
- [ssb22/jianpu-ly](https://github.com/ssb22/jianpu-ly) & [GNU LilyPond](https://lilypond.org/)

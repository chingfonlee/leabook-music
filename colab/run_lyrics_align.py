"""Remote Stage 2 (venv_lyrics): Demucs vocal separation + WhisperX Mandarin char-level alignment.

Handles Traditional Chinese lyrics cleanly by converting Traditional -> Simplified (1-to-1) for
wav2vec2-zh-cn alignment, then mapping every aligned timestamp back to the original Traditional character.
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import whisperx
from opencc import OpenCC

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path("/content/colab_job")
INPUTS = ROOT / "inputs"
OUT = ROOT / "results"
DEMUCS_OUT = ROOT / "demucs_work"


def separate_vocals(audio_path: Path, song_id: str) -> Path:
    """Run Demucs htdemucs --two-stems=vocals and return path to isolated vocals.wav."""
    DEMUCS_OUT.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "-n",
        "htdemucs",
        "--two-stems=vocals",
        "-o",
        str(DEMUCS_OUT),
        str(audio_path),
    ]
    print(f"DEMUCS_START {song_id}", flush=True)
    subprocess.run(cmd, check=True)
    vocals = DEMUCS_OUT / "htdemucs" / audio_path.stem / "vocals.wav"
    if not vocals.is_file():
        raise FileNotFoundError(f"Demucs vocals output not found: {vocals}")
    print(f"DEMUCS_DONE {song_id} -> {vocals}", flush=True)
    return vocals


def build_trad_to_simp_map(text: str, cc_t2s: OpenCC) -> tuple[str, list[str]]:
    """Convert text char-by-char so index i in simplified string maps 1-to-1 to original Traditional char."""
    orig_chars = [ch for ch in text if not ch.isspace()]
    simp_chars: list[str] = []
    for ch in orig_chars:
        s = cc_t2s.convert(ch)
        simp_chars.append(s[0] if s else ch)
    return "".join(simp_chars), orig_chars


def align_song(
    vocals_path: Path,
    lyrics_txt_path: Path | None,
    device: str,
    asr_model,
    align_model,
    align_meta,
    cc_t2s: OpenCC,
    cc_s2tw: OpenCC,
) -> list[dict]:
    audio = whisperx.load_audio(str(vocals_path))
    duration_sec = len(audio) / 16000.0

    if lyrics_txt_path and lyrics_txt_path.is_file():
        # Known-lyrics mode: use ASR only to discover vocal start/end bounds, then force-align known lines
        raw_lines = [ln.strip() for ln in lyrics_txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        asr_res = asr_model.transcribe(audio, batch_size=16, language="zh")
        segs = asr_res.get("segments", [])
        v_start = float(segs[0]["start"]) if segs else 0.0
        v_end = float(segs[-1]["end"]) if segs else duration_sec

        # Distribute known lyric lines proportionally across detected vocal span for CTC forced alignment
        line_spans = []
        total_chars = max(1, sum(len(ln) for ln in raw_lines))
        cur_t = v_start
        orig_char_queue: list[str] = []
        for ln in raw_lines:
            simp_ln, orig_chars = build_trad_to_simp_map(ln, cc_t2s)
            orig_char_queue.extend(orig_chars)
            span_dur = (v_end - v_start) * (len(orig_chars) / total_chars)
            line_spans.append({"start": cur_t, "end": min(duration_sec, cur_t + span_dur), "text": simp_ln})
            cur_t += span_dur

        aligned = whisperx.align(
            line_spans,
            align_model,
            align_meta,
            audio,
            device,
            return_char_alignments=True,
        )

        # Map aligned Simplified chars back 1-to-1 to original Traditional chars
        chars_out: list[dict] = []
        q_idx = 0
        for seg in aligned.get("segments", []):
            for ch_obj in seg.get("chars", []):
                ch = ch_obj.get("char", "").strip()
                if not ch:
                    continue
                orig_ch = orig_char_queue[q_idx] if q_idx < len(orig_char_queue) else cc_s2tw.convert(ch)
                q_idx += 1
                if "start" in ch_obj and "end" in ch_obj:
                    chars_out.append(
                        {
                            "char": orig_ch,
                            "start": round(float(ch_obj["start"]), 3),
                            "end": round(float(ch_obj["end"]), 3),
                        }
                    )
        return chars_out

    # Pure-audio mode (no lyrics provided): transcribe + char align + convert to Traditional Chinese
    asr_res = asr_model.transcribe(audio, batch_size=16, language="zh")
    segments = asr_res.get("segments") or []
    if not segments:
        return []
    aligned = whisperx.align(
        segments,
        align_model,
        align_meta,
        audio,
        device,
        return_char_alignments=True,
    )
    chars_out = []
    for seg in aligned.get("segments", []):
        for ch_obj in seg.get("chars", []):
            ch = ch_obj.get("char", "").strip()
            if not ch or "start" not in ch_obj or "end" not in ch_obj:
                continue
            chars_out.append(
                {
                    "char": cc_s2tw.convert(ch),
                    "start": round(float(ch_obj["start"]), 3),
                    "end": round(float(ch_obj["end"]), 3),
                }
            )
    return chars_out


def main() -> None:
    items = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    cc_t2s = OpenCC("t2s")
    cc_s2tw = OpenCC("s2twp")

    print(f"Loading WhisperX large-v3 (Silero VAD) + zh align model on {device}...", flush=True)
    asr_model = whisperx.load_model(
        "large-v3",
        device,
        compute_type=compute_type,
        language="zh",
        vad_method="silero",
    )
    align_model, align_meta = whisperx.load_align_model(language_code="zh", device=device)

    for item in items:
        song_id = item["id"]
        audio_path = INPUTS / item["audio_remote_name"]
        lyr_name = item.get("lyrics_remote_name")
        lyrics_txt_path = (INPUTS / lyr_name) if lyr_name else None
        song_out = OUT / song_id
        song_out.mkdir(parents=True, exist_ok=True)

        t0 = time.monotonic()
        vocals_path = separate_vocals(audio_path, song_id)
        chars = align_song(
            vocals_path=vocals_path,
            lyrics_txt_path=lyrics_txt_path,
            device=device,
            asr_model=asr_model,
            align_model=align_model,
            align_meta=align_meta,
            cc_t2s=cc_t2s,
            cc_s2tw=cc_s2tw,
        )
        out_path = song_out / "lyrics_chars.json"
        out_path.write_text(json.dumps({"chars": chars}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"LYRICS_ALIGN_DONE {song_id}: {len(chars)} chars in {time.monotonic() - t0:.1f}s", flush=True)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del asr_model, align_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("LYRICS_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()

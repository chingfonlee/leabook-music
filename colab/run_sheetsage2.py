"""Remote Stage 1 (venv_sheetsage): Transcribe audio to events.json, score.abc, and MIDI via m-a-p/SheetSage2."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModel

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path("/content/colab_job")
INPUTS = ROOT / "inputs"
OUT = ROOT / "results"


def main() -> None:
    items = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    repo_dir = ROOT / "sheetsage2_repo"
    model_src = str(repo_dir) if repo_dir.is_dir() else "m-a-p/SheetSage2"
    print(f"Loading SheetSage2 from {model_src} on {device}...", flush=True)

    model = AutoModel.from_pretrained(
        model_src,
        trust_remote_code=True,
    ).eval().to(device)

    for item in items:
        song_id = item["id"]
        audio_path = INPUTS / item["audio_remote_name"]
        song_out = OUT / song_id
        song_out.mkdir(parents=True, exist_ok=True)

        print(f"SHEETSAGE2_START {song_id} ({audio_path.name})", flush=True)
        t0 = time.monotonic()
        with torch.inference_mode():
            result = model.transcribe(str(audio_path), output_dir=str(song_out))

        # Ensure events.json and score.abc are written even if model returns them in-memory only
        events_path = song_out / "events.json"
        if not events_path.exists() and isinstance(result, dict) and "events" in result:
            events_path.write_text(
                json.dumps(result["events"], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        abc_path = song_out / "score.abc"
        if not abc_path.exists() and isinstance(result, dict) and "abc" in result:
            abc_path.write_text(str(result["abc"]), encoding="utf-8")

        elapsed = time.monotonic() - t0
        print(f"SHEETSAGE2_DONE {song_id} in {elapsed:.1f}s", flush=True)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("SHEETSAGE2_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()

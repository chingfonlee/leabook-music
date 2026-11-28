"""Remote Colab L4 bootstrapper for Route C (SheetSage2 + Demucs + WhisperX).

Deterministic, crash-proof environment design:
  - Shared UV_CACHE_DIR + matched torch==2.8.0+cu126 / torchaudio==2.8.0+cu126 across both venvs
    (venv_lyrics reuses the 2.5GB PyTorch/CUDA wheel cache instead of re-downloading).
  - Explicit constraints files (-c) + pinned commits prevent silent PyPI upgrades (e.g., torchaudio ABI drift).
  - Sanitized headless env vars (MPLBACKEND=Agg, QT_QPA_PLATFORM=offscreen) prevent Jupyter backend crashes.
  - Immediate preflight import + CUDA check per venv before downloading model weights.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

ROOT = Path("/content/colab_job")
EXPECTED_GPU = "L4"
OUT = ROOT / "results"
PACKS = ROOT / "packs"
PYTORCH_CU126_INDEX = "https://download.pytorch.org/whl/cu126"

# Battle-tested pinned versions verified on Colab L4 (23 GiB VRAM, Python 3.11)
SHEETSAGE_CONSTRAINTS = """\
torch==2.8.0
torchaudio==2.8.0
transformers==4.45.2
huggingface-hub==0.36.0
safetensors==0.5.3
numpy==1.24.3
scipy==1.13.1
mir_eval==0.8.2
pretty_midi==0.2.10
mido==1.3.3
setuptools==78.1.1
"""

LYRICS_CONSTRAINTS = """\
torch==2.8.0
torchaudio==2.8.0
torchvision==0.23.0
ctranslate2==4.9.1
faster-whisper==1.2.1
demucs==4.1.0
opencc-python-reimplemented==0.1.7
"""

WHISPERX_PINNED_REF = "git+https://github.com/m-bain/whisperx.git@8d8e43bf3698dd1df4b011c0f1a8dd1d468ae365"

ROOT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
PACKS.mkdir(parents=True, exist_ok=True)

env = dict(
    os.environ,
    PYTHONUNBUFFERED="1",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    HF_XET_HIGH_PERFORMANCE="1",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    HF_HOME=str(ROOT / "hf-cache"),
    UV_CACHE_DIR=str(ROOT / "uv-cache"),
    UV_HTTP_TIMEOUT="300",
    TOKENIZERS_PARALLELISM="false",
    MPLBACKEND="Agg",
    QT_QPA_PLATFORM="offscreen",
)

# Read and immediately shred temporary Hugging Face token from disk
secret = ROOT / ".hf_token"
if secret.exists():
    env["HF_TOKEN"] = secret.read_text(encoding="utf-8").strip()
    secret.unlink()

_state_lock = threading.Lock()
_current_state: dict = {"state": "booting", "started_at": time.time()}
_stop_hb = threading.Event()


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _sample_gpu() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        util, used, total, temp = [int(float(x.strip())) for x in out.split(",")]
        return {"gpu_util_pct": util, "vram_used_mib": used, "vram_total_mib": total, "temp_c": temp}
    except Exception:
        return {}


def _read_progress() -> dict:
    p = ROOT / "progress.json"
    if not p.exists():
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return {"current_item": d.get("current", ""), "packs_done": len(d.get("packs", []))}
    except Exception:
        return {}


def _read_log_stats() -> tuple[int, str]:
    lp = ROOT / "job.log"
    if not lp.exists():
        return 0, ""
    try:
        size = lp.stat().st_size
        with lp.open("rb") as f:
            f.seek(max(0, size - 2048))
            tail = f.read().decode("utf-8", errors="replace").splitlines()
        last_line = next((line.strip() for line in reversed(tail) if line.strip()), "")
        return size, last_line[:180]
    except Exception:
        return 0, ""


def _heartbeat_loop() -> None:
    hb_path = ROOT / "heartbeat.json"
    while not _stop_hb.is_set():
        with _state_lock:
            st = dict(_current_state)
        log_bytes, last_line = _read_log_stats()
        payload = {
            **st,
            "time": time.time(),
            "uptime_s": round(time.time() - st["started_at"], 1),
            "pid": os.getpid(),
            "log_bytes": log_bytes,
            "last_log": last_line,
            **_sample_gpu(),
            **_read_progress(),
        }
        try:
            _atomic_write_json(hb_path, payload)
        except Exception:
            pass
        _stop_hb.wait(20.0)


def run(args: list, timeout: int = 900, cwd: Path | None = None) -> None:
    print("RUN " + " ".join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), env=env, cwd=cwd, check=True, timeout=timeout)


def status(state: str, **kw) -> None:
    with _state_lock:
        _current_state["state"] = state
        _current_state.update(kw)
    _atomic_write_json(ROOT / "status.json", dict(state=state, time=time.time(), **kw))
    print("STATUS " + state, flush=True)


def update_progress(current: str) -> None:
    entries = [{"name": f.name, "size": f.stat().st_size} for f in sorted(PACKS.glob("*.zip"))]
    _atomic_write_json(ROOT / "progress.json", {"current": current, "packs": entries, "time": time.time()})


def pack_song_outputs(item: dict) -> None:
    """Atomically zip all outputs for one song with SHA-256 checksums in meta.json."""
    song_id = item["id"]
    song_dir = OUT / song_id
    if not song_dir.is_dir():
        raise FileNotFoundError(f"Expected output folder missing: {song_dir}")

    files_sha: dict[str, str] = {}
    for f in sorted(song_dir.rglob("*")):
        if f.is_file() and f.name != "meta.json":
            rel = f.relative_to(song_dir).as_posix()
            files_sha[rel] = hashlib.sha256(f.read_bytes()).hexdigest()

    pack_name = f"{song_id}.zip"
    meta = {
        "item": item,
        "pack_name": pack_name,
        "files": files_sha,
        "packaged_at": time.time(),
    }
    meta_path = song_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    tmp_zip = PACKS / f"{pack_name}.tmp"
    with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for f in sorted(song_dir.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(OUT))
    tmp_zip.replace(PACKS / pack_name)
    update_progress(f"packed {song_id}")
    print(f"PACKED {pack_name} ({len(files_sha)} files)", flush=True)


hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
hb_thread.start()

try:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    print("GPU " + gpu, flush=True)
    if EXPECTED_GPU and EXPECTED_GPU not in gpu:
        raise RuntimeError(f"Requested {EXPECTED_GPU}; got {gpu}")
    (OUT / "hardware.txt").write_text(gpu + "\n", encoding="utf-8")

    status("installing_uv")
    run([sys.executable, "-m", "pip", "install", "-q", "uv"], 180)

    # --- Venv #1: SheetSage2 (single atomic constrained install, zero downgrade churn) ---
    status("installing_venv_sheetsage")
    venv_ss = ROOT / "venv_sheetsage"
    c_ss = ROOT / "constraints_sheetsage.txt"
    c_ss.write_text(SHEETSAGE_CONSTRAINTS, encoding="utf-8")
    run(["uv", "venv", "--python", "3.11", venv_ss], 180)
    ss_py = venv_ss / "bin" / "python"
    run(
        [
            "uv", "pip", "install", "--python", ss_py,
            "-c", c_ss,
            "torch==2.8.0", "torchaudio==2.8.0",
            "transformers==4.45.2", "huggingface-hub==0.36.0",
            "safetensors==0.5.3", "numpy==1.24.3", "scipy==1.13.1",
            "mir_eval==0.8.2", "pretty_midi==0.2.10", "mido==1.3.3",
            "setuptools==78.1.1", "accelerate>=1.2.0", "soundfile>=0.13.0", "einops",
            "--extra-index-url", PYTORCH_CU126_INDEX,
            "--index-strategy", "unsafe-best-match",
        ],
        700,
    )
    run(
        [
            ss_py,
            "-c",
            "import torch, torchaudio, transformers, safetensors, pretty_midi, mir_eval; "
            "assert torch.cuda.is_available(), 'CUDA unavailable in venv_sheetsage'; "
            "print('PREFLIGHT_SHEETSAGE_OK', torch.__version__, torchaudio.__version__)",
        ],
        60,
    )

    status("downloading_sheetsage2")
    ss_repo = ROOT / "sheetsage2_repo"
    run(
        [
            ss_py,
            "-c",
            "from huggingface_hub import snapshot_download; "
            f"snapshot_download('m-a-p/SheetSage2', local_dir={str(ss_repo)!r}, max_workers=8)",
        ],
        1200,
    )

    # --- Stage 1: Run SheetSage2 ---
    status("generating_sheetsage2")
    run([ss_py, ROOT / "run_sheetsage2.py"], 3600)

    # --- Venv #2: Demucs + WhisperX + OpenCC (reuses torch 2.8.0+cu126 from UV_CACHE_DIR) ---
    status("installing_venv_lyrics")
    venv_lyr = ROOT / "venv_lyrics"
    c_lyr = ROOT / "constraints_lyrics.txt"
    c_lyr.write_text(LYRICS_CONSTRAINTS, encoding="utf-8")
    run(["uv", "venv", "--python", "3.11", venv_lyr], 180)
    lyr_py = venv_lyr / "bin" / "python"
    run(
        [
            "uv", "pip", "install", "--python", lyr_py,
            "torch==2.8.0", "torchvision==0.23.0", "torchaudio==2.8.0",
            "--index-url", PYTORCH_CU126_INDEX,
        ],
        600,
    )
    run(
        [
            "uv", "pip", "install", "--python", lyr_py,
            "-c", c_lyr,
            "torch==2.8.0", "torchvision==0.23.0", "torchaudio==2.8.0",
            "ctranslate2==4.9.1", "faster-whisper==1.2.1",
            "demucs==4.1.0", "opencc-python-reimplemented==0.1.7",
            "soundfile>=0.13.0",
            WHISPERX_PINNED_REF,
            "--extra-index-url", PYTORCH_CU126_INDEX,
            "--index-strategy", "unsafe-best-match",
        ],
        900,
    )
    run(
        [
            lyr_py,
            "-c",
            "import torch, torchaudio, torchvision, demucs, whisperx, opencc; "
            "assert torch.cuda.is_available(), 'CUDA unavailable in venv_lyrics'; "
            "print('PREFLIGHT_LYRICS_OK', torch.__version__, torchaudio.__version__)",
        ],
        60,
    )

    # --- Stage 2: Run Demucs + WhisperX Chinese lyric alignment ---
    status("generating_lyrics_align")
    run([lyr_py, ROOT / "run_lyrics_align.py"], 3600)

    # --- Stage 3: Atomic packaging per song ---
    status("packaging")
    items = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for item in items:
        pack_song_outputs(item)

    status("complete")
except Exception as e:
    (OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    traceback.print_exc()
    status("failed", error=str(e))
finally:
    _stop_hb.set()
    env.pop("HF_TOKEN", None)
    if secret.exists():
        secret.unlink()

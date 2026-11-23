"""Local Colab L4 supervisor for Route C (SheetSage2 + Demucs + WhisperX -> local jianpu PDF).

Follows colab-gpu-model-runner Six Golden Rules:
- Detached short-exec launch (no long-lived WebSocket drops)
- Dual watchdogs (60s startup, 120s heartbeat stale, 180s compute stall)
- 1-minute live-summary.md telemetry + optional NTFY_TOPIC push
- Incremental ZIP download + CRC + SHA-256 verification
- Guaranteed `colab stop` in `finally:` + usage-after.txt & shutdown.json

Usage:
    # Local offline check (does NOT open Colab)
    python colab/supervise.py --dry-run

    # Colab L4 boot-and-stop smoke test (verifies GPU L4 then immediately stops VM)
    python colab/supervise.py --smoke-test

    # Full run on audio files in inputs/
    python colab/supervise.py --input inputs/song.mp3 --lyrics inputs/song.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = Path(__file__).resolve().parent
SESSION_DEFAULT = "leabook-music-l4"
GPU_TYPE = "L4"
REMOTE = "/content/colab_job/"
MAX_BATCH_SPEND_DEFAULT = 2.0
STARTUP_WATCHDOG_SEC = 60
STALL_HEARTBEAT_AGE_SEC = 120
STALL_COMPUTE_IDLE_SEC = 180
REPORT_INTERVAL_SEC = 60
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "").strip()

CLI_ENV = {
    k: v
    for k, v in os.environ.items()
    if k.upper() not in {"PYTHONHOME", "PYTHONPATH", "UV_INTERNAL__PYTHONHOME", "VIRTUAL_ENV"}
}
CLI_ENV.update(
    PYTHONIOENCODING="utf-8",
    PYTHONUTF8="1",
    COLAB_CLI_REQUEST_TIMEOUT=os.environ.get("COLAB_CLI_REQUEST_TIMEOUT", "300"),
)


def notify(title: str, body: str, priority: str = "default") -> None:
    if not NTFY_TOPIC:
        return
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{NTFY_TOPIC}",
            data=body.encode("utf-8"),
            headers={"Title": title, "Priority": priority},
        )
        urllib.request.urlopen(req, timeout=5).close()
    except Exception:
        pass


def write_summary(workdir: Path, data: dict) -> str:
    elapsed_m = int(data.get("elapsed_s", 0) // 60)
    elapsed_s = int(data.get("elapsed_s", 0) % 60)
    spent = data.get("spent_units", 0.0)
    state = data.get("state", "unknown")
    done = data.get("verified_packs", 0)
    total = data.get("expected_items", 1)
    gpu_str = ""
    if data.get("gpu_util_pct") is not None:
        gpu_str = (
            f" | GPU {data['gpu_util_pct']}% "
            f"({data.get('vram_used_mib', '?')}/{data.get('vram_total_mib', '?')} MiB)"
        )
    item = data.get("current_item") or ""
    item_str = f" [{item}]" if item else ""
    health = data.get("health", "HEALTHY")
    line = f"[{elapsed_m:02d}:{elapsed_s:02d} | {spent:.2f} CU] {state} ({done}/{total}){item_str}{gpu_str} | {health}"
    data["summary_line"] = line
    (workdir / "live-summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (workdir / "live-summary.md").write_text(line + "\n", encoding="utf-8")
    return line


def call_colab(args: list[str], timeout: int = 90, check: bool = True, retries: int = 4) -> tuple[int, str]:
    last_err = ""
    for attempt in range(retries):
        try:
            p = subprocess.run(
                ["colab", *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=CLI_ENV,
            )
            if p.returncode == 0:
                return p.returncode, p.stdout + p.stderr
            last_err = (p.stdout + p.stderr)[-1600:]
            if not check:
                return p.returncode, p.stdout + p.stderr
        except subprocess.TimeoutExpired as e:
            last_err = f"TimeoutExpired: {e}"
        if attempt < retries - 1:
            time.sleep(5 * (attempt + 1))
    if check:
        raise RuntimeError(last_err)
    return 1, last_err


def read_usage() -> tuple[float, str]:
    _, s = call_colab(["usage"])
    m = re.search(r"Current balance:\s*([\d,.]+)", s)
    if not m:
        raise RuntimeError("Cannot read account balance: " + s)
    return float(m.group(1).replace(",", "")), s


def sanitize_id(stem: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_")
    return clean or "song"


def build_manifest(audio_paths: list[Path], lyrics_path: Path | None) -> list[dict]:
    items: list[dict] = []
    for audio in audio_paths:
        audio = audio.resolve()
        if not audio.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio}")
        song_id = sanitize_id(audio.stem)
        lyr = lyrics_path.resolve() if lyrics_path else None
        if lyr is None:
            candidate = audio.with_suffix(".txt")
            if candidate.is_file():
                lyr = candidate
        items.append(
            {
                "id": song_id,
                "title": audio.stem,
                "audio_local": str(audio),
                "audio_remote_name": f"{song_id}{audio.suffix.lower()}",
                "lyrics_local": str(lyr) if lyr else None,
                "lyrics_remote_name": f"{song_id}.txt" if lyr else None,
            }
        )
    return items


def run_dry_run(workdir: Path, audio_paths: list[Path], lyrics_path: Path | None) -> None:
    """Validate scripts, manifest generation, and local tooling without opening Colab."""
    required_scripts = [
        COLAB_DIR / "job_remote.py",
        COLAB_DIR / "run_sheetsage2.py",
        COLAB_DIR / "run_lyrics_align.py",
        PROJECT_ROOT / "jianpu" / "chord_mapper.py",
        PROJECT_ROOT / "jianpu" / "build_jianpu.py",
        PROJECT_ROOT / "jianpu" / "render_pdf.py",
    ]
    missing = [str(p) for p in required_scripts if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required project files: {missing}")

    workdir.mkdir(parents=True, exist_ok=True)
    items = build_manifest(audio_paths, lyrics_path) if audio_paths else []
    (workdir / "manifest.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    # Syntax-check all remote Python scripts
    for script in required_scripts[:3]:
        subprocess.run([sys.executable, "-m", "py_compile", str(script)], check=True)

    print("DRY_RUN_OK")
    print(f"workdir: {workdir}")
    print(f"scripts_verified: {len(required_scripts)}")
    print(f"manifest_items: {len(items)}")


def run_smoke_test(workdir: Path, session: str) -> None:
    """Boot Colab L4, verify nvidia-smi reports L4 GPU, then immediately stop VM and verify 0 active sessions."""
    workdir.mkdir(parents=True, exist_ok=True)
    started = False
    initial_balance = 0.0
    gpu_info = ""
    smoke_ok = False
    err_msg = ""

    try:
        initial_balance, before_text = read_usage()
        (workdir / "usage-before.txt").write_text(before_text, encoding="utf-8")
        print(f"INITIAL_BALANCE {initial_balance:.2f} CU", flush=True)

        started = True
        print(call_colab(["new", "-s", session, "--gpu", GPU_TYPE], timeout=180)[1], flush=True)
        time.sleep(6)  # Port 8080 Jupyter proxy warmup

        probe_script = workdir / "smoke_probe.py"
        probe_script.write_text(
            "import shutil, subprocess, sys\n"
            "gpu = subprocess.check_output(\n"
            "    ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True\n"
            ").strip()\n"
            "ff = shutil.which('ffmpeg') or 'MISSING'\n"
            "print('GPU_INFO:', gpu)\n"
            "print('PYTHON:', sys.version.split()[0])\n"
            "print('FFMPEG:', ff)\n"
            f"assert {GPU_TYPE!r} in gpu, f'Expected {GPU_TYPE}, got {{gpu}}'\n",
            encoding="utf-8",
        )
        probe_out = call_colab(["exec", "-s", session, "-f", str(probe_script), "--timeout", "40"], timeout=70)[1]
        print(probe_out.strip(), flush=True)
        gpu_info = probe_out.strip()
        smoke_ok = True
    except Exception as e:
        err_msg = str(e)
        print(f"SMOKE_TEST_ERROR: {e}", flush=True)
        raise
    finally:
        if started:
            stopped = False
            for _ in range(3):
                try:
                    out = call_colab(["stop", "-s", session], timeout=120)[1]
                    print(out.strip(), flush=True)
                    stopped = True
                    break
                except Exception as e:
                    print(f"STOP_ERROR: {e}", flush=True)
            final_balance, after_text = read_usage()
            (workdir / "usage-after.txt").write_text(after_text, encoding="utf-8")
            sessions_out = call_colab(["sessions"])[1].strip()
            total_spent = round(max(0.0, initial_balance - final_balance), 2)
            report = {
                "session": session,
                "smoke_ok": smoke_ok,
                "stop_command_succeeded": stopped,
                "gpu_probe_output": gpu_info,
                "error": err_msg,
                "initial_balance_units": initial_balance,
                "final_balance_units": final_balance,
                "total_spent_units": total_spent,
                "active_sessions_output": sessions_out,
            }
            (workdir / "shutdown.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"SMOKE_SHUTDOWN_DONE spent={total_spent:.2f} CU | sessions={sessions_out}", flush=True)


def run_supervisor(
    workdir: Path,
    audio_paths: list[Path],
    lyrics_path: Path | None,
    session: str,
    max_spend: float,
    render_local_pdf: bool,
    capo: str = "auto",
    difficulty: str = "both",
) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "packs").mkdir(exist_ok=True)
    (workdir / "results").mkdir(exist_ok=True)

    items = build_manifest(audio_paths, lyrics_path)
    if not items:
        raise ValueError("No input audio files provided. Pass --input <path/to/song.mp3>.")
    expected_items = len(items)
    (workdir / "manifest.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    started = False
    downloaded: set[str] = set()
    verified_details: dict[str, dict] = {}
    initial_balance = 0.0
    final_health = "COMPLETE"

    def get(remote: str, local: str, timeout: int = 90, optional: bool = False) -> bool:
        code, _ = call_colab(
            ["download", "-s", session, REMOTE + remote, str(workdir / local)],
            timeout=timeout,
            check=not optional,
            retries=1 if optional else 3,
        )
        return code == 0

    def verify_pack(name: str) -> None:
        archive = workdir / "packs" / name
        if not archive.exists() or archive.stat().st_size == 0:
            raise ValueError(f"Archive missing or empty: {archive}")
        with zipfile.ZipFile(archive) as z:
            bad_crc = z.testzip()
            if bad_crc is not None:
                raise ValueError(f"ZIP CRC failed on {bad_crc}")
            for entry in z.namelist():
                p = Path(entry)
                if p.is_absolute() or ".." in p.parts:
                    raise ValueError(f"Unsafe archive path: {entry}")
            z.extractall(workdir / "results")

        metas = list((workdir / "results").rglob("meta.json"))
        selected = [p for p in metas if json.loads(p.read_text(encoding="utf-8")).get("pack_name") == name]
        if len(selected) != 1:
            raise ValueError(f"meta.json not uniquely identified for {name}")
        meta_path = selected[0]
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        for rel_file, expected_sha in meta["files"].items():
            f = meta_path.parent / rel_file
            if not f.exists() or f.stat().st_size == 0:
                raise ValueError(f"Extracted file missing or empty: {f}")
            actual_sha = hashlib.sha256(f.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(f"SHA-256 mismatch for {rel_file}: {actual_sha} != {expected_sha}")

        downloaded.add(name)
        verified_details[name] = meta
        (workdir / "downloaded.json").write_text(json.dumps(sorted(downloaded), indent=2), encoding="utf-8")
        (workdir / "verification.json").write_text(
            json.dumps(verified_details, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"LOCAL_VERIFIED {len(downloaded)}/{expected_items} {name}", flush=True)

        if render_local_pdf:
            events_file = meta_path.parent / "events.json"
            lyrics_file = meta_path.parent / "lyrics_chars.json"
            editions = ["easy", "standard"] if difficulty == "both" else [difficulty]
            for ed in editions:
                jly_out = meta_path.parent / f"{meta['item']['id']}_{ed}.jly"
                cmd = [
                    sys.executable,
                    "-m",
                    "jianpu.build_jianpu",
                    "--events",
                    str(events_file),
                    "--out",
                    str(jly_out),
                    "--title",
                    str(meta["item"].get("title", meta["item"]["id"])),
                    "--capo",
                    capo,
                    "--difficulty",
                    ed,
                    "--render-pdf",
                ]
                if lyrics_file.is_file():
                    cmd.extend(["--lyrics", str(lyrics_file)])
                subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)

    def recover_packs() -> None:
        if not get("progress.json", "progress.json", 60, optional=True):
            return
        progress = json.loads((workdir / "progress.json").read_text(encoding="utf-8"))
        for entry in progress.get("packs", []):
            name = entry["name"]
            if name in downloaded:
                continue
            if "/" in name or "\\" in name or not name.endswith(".zip"):
                raise ValueError(f"Unexpected pack name: {name}")
            if get("packs/" + name, "packs/" + name, 180):
                verify_pack(name)

    try:
        initial_balance, before_text = read_usage()
        (workdir / "usage-before.txt").write_text(before_text, encoding="utf-8")
        print(f"INITIAL_BALANCE {initial_balance:.2f} CU (budget cap: {max_spend:.2f} CU)", flush=True)

        started = True
        print(call_colab(["new", "-s", session, "--gpu", GPU_TYPE], 180)[1], flush=True)
        time.sleep(6)

        init_script = workdir / "initialize_remote.py"
        init_script.write_text(
            f"from pathlib import Path\nimport subprocess\n"
            f"r=Path({REMOTE!r}); (r/'inputs').mkdir(parents=True, exist_ok=True)\n"
            f"s=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True)\n"
            f"print(s)\nassert {GPU_TYPE!r} in s\n",
            encoding="utf-8",
        )
        print(call_colab(["exec", "-s", session, "-f", str(init_script), "--timeout", "40"], 70)[1], flush=True)

        # Upload manifest + remote scripts
        call_colab(["upload", "-s", session, str(workdir / "manifest.json"), REMOTE + "manifest.json"], 120)
        for script_name in ("job_remote.py", "run_sheetsage2.py", "run_lyrics_align.py"):
            call_colab(["upload", "-s", session, str(COLAB_DIR / script_name), REMOTE + script_name], 120)

        # Upload audio & optional lyrics inputs
        for item in items:
            call_colab(
                ["upload", "-s", session, item["audio_local"], REMOTE + "inputs/" + item["audio_remote_name"]],
                180,
            )
            if item.get("lyrics_local"):
                call_colab(
                    ["upload", "-s", session, item["lyrics_local"], REMOTE + "inputs/" + item["lyrics_remote_name"]],
                    120,
                )

        # Zero-leak HF token upload (immediately shredded on remote startup)
        token_path = Path.home() / ".cache" / "huggingface" / "token"
        token = (
            os.environ.get("HF_TOKEN")
            or (token_path.read_text(encoding="utf-8").strip() if token_path.exists() else "")
        ).strip()
        if token:
            fd, secret = tempfile.mkstemp(prefix="colab-hf-", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(token)
                call_colab(["upload", "-s", session, secret, REMOTE + ".hf_token"], 120)
            finally:
                if os.path.exists(secret):
                    os.remove(secret)
                token = ""

        # Short synchronous detached launch
        launcher = workdir / "run_detached.py"
        launcher.write_text(
            f"from pathlib import Path\nimport os,subprocess,sys,time\n"
            f"r=Path({REMOTE!r})\n"
            f"if (r/'.hf_token').exists(): os.chmod(r/'.hf_token',0o600)\n"
            f"f=open(r/'job.log','ab',buffering=0)\n"
            f"p=subprocess.Popen([sys.executable,'-u',str(r/'job_remote.py')],stdout=f,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)\n"
            f"(r/'job.pid').write_text(str(p.pid));print('OWNED_JOB_PID',p.pid,flush=True)\n"
            f"time.sleep(1.5)\n"
            f"assert p.poll() is None, f'job_remote exited immediately with {{p.poll()}}'\n",
            encoding="utf-8",
        )
        launch_out = call_colab(["exec", "-s", session, "-f", str(launcher), "--timeout", "30"], 60)[1]
        (workdir / "launch.log").write_text(launch_out, encoding="utf-8")
        print(launch_out.strip(), flush=True)

        t0 = time.monotonic()
        last_usage = 0.0
        last_report = 0.0
        spent = 0.0
        last_hb_remote_t = None
        last_hb_seen_local_t = time.monotonic()
        last_log_bytes = -1
        last_activity_local_t = time.monotonic()
        ever_saw_remote = False
        failures = 0

        while time.monotonic() - t0 < 7200:
            if (workdir / "STOP_REQUEST").exists():
                final_health = "USER_STOP_REQUEST"
                break

            try:
                recover_packs()
                if len(downloaded) >= expected_items:
                    print("ALL_ITEMS_DOWNLOADED_AND_VERIFIED", flush=True)
                    break

                has_hb = get("heartbeat.json", "remote-heartbeat.json", 45, optional=True)
                has_status = get("status.json", "remote-status.json", 45, optional=True)
                if has_hb or has_status:
                    ever_saw_remote = True
                elapsed = time.monotonic() - t0

                if not ever_saw_remote and elapsed > STARTUP_WATCHDOG_SEC:
                    final_health = "STARTUP_WATCHDOG_TIMEOUT"
                    raise RuntimeError(f"Startup watchdog: no heartbeat/status within {STARTUP_WATCHDOG_SEC}s")

                hb = json.loads((workdir / "remote-heartbeat.json").read_text(encoding="utf-8")) if has_hb else {}
                st = json.loads((workdir / "remote-status.json").read_text(encoding="utf-8")) if has_status else {}
                state = st.get("state") or hb.get("state") or "booting"

                if hb:
                    rt = hb.get("time")
                    if rt != last_hb_remote_t:
                        last_hb_remote_t = rt
                        last_hb_seen_local_t = time.monotonic()
                    lb = hb.get("log_bytes", 0)
                    gpu_u = hb.get("gpu_util_pct", 0)
                    if lb != last_log_bytes or gpu_u > 2:
                        last_log_bytes = lb
                        last_activity_local_t = time.monotonic()

                if ever_saw_remote and (time.monotonic() - last_hb_seen_local_t > STALL_HEARTBEAT_AGE_SEC):
                    final_health = "HEARTBEAT_STALE"
                    raise RuntimeError(f"Heartbeat frozen/unreachable for >{STALL_HEARTBEAT_AGE_SEC}s")
                if state.startswith("generating") and (time.monotonic() - last_activity_local_t > STALL_COMPUTE_IDLE_SEC):
                    final_health = "COMPUTE_STALL"
                    raise RuntimeError(f"Compute stalled in {state} for >{STALL_COMPUTE_IDLE_SEC}s")

                if time.monotonic() - last_usage > 45:
                    cur_balance, us = read_usage()
                    last_usage = time.monotonic()
                    spent = max(0.0, initial_balance - cur_balance)
                    (workdir / "usage-current.txt").write_text(us, encoding="utf-8")
                    if "Active assignments: 0" in us:
                        final_health = "ASSIGNMENT_LOST"
                        break
                    if spent >= max_spend:
                        final_health = "BUDGET_STOP"
                        break

                if time.monotonic() - last_report >= REPORT_INTERVAL_SEC or st.get("state") in ("complete", "failed"):
                    last_report = time.monotonic()
                    line = write_summary(
                        workdir,
                        {
                            "session": session,
                            "state": state,
                            "elapsed_s": round(elapsed, 1),
                            "spent_units": round(spent, 2),
                            "verified_packs": len(downloaded),
                            "expected_items": expected_items,
                            "current_item": hb.get("current_item", ""),
                            "gpu_util_pct": hb.get("gpu_util_pct"),
                            "vram_used_mib": hb.get("vram_used_mib"),
                            "vram_total_mib": hb.get("vram_total_mib"),
                            "last_log": hb.get("last_log", ""),
                            "health": "HEALTHY",
                        },
                    )
                    print(line, flush=True)
                    notify(f"Colab {session}", line)

                if st.get("state") == "complete":
                    recover_packs()
                    if len(downloaded) >= expected_items:
                        print("ALL_ITEMS_DOWNLOADED_AND_VERIFIED", flush=True)
                        break
                    raise RuntimeError(f"Remote completed but only {len(downloaded)}/{expected_items} verified")

                if st.get("state") == "failed":
                    final_health = "REMOTE_FAILED"
                    print(f"REMOTE_JOB_FAILED: {st.get('error')}", flush=True)
                    notify(f"Colab {session} FAILED", str(st.get("error", ""))[:200], priority="high")
                    break

                failures = 0
            except Exception as e:
                failures += 1
                print("MONITOR_ERROR " + str(e)[-600:], flush=True)
                if failures >= 3 or final_health in ("STARTUP_WATCHDOG_TIMEOUT", "HEARTBEAT_STALE", "COMPUTE_STALL"):
                    notify(f"Colab {session} ABORTED", f"{final_health}: {e}", priority="high")
                    break

            time.sleep(15)

    except Exception as e:
        final_health = f"SUPERVISOR_ERROR: {e}"
        print("SUPERVISOR_ERROR " + str(e), flush=True)
        raise
    finally:
        if started:
            try:
                recover_packs()
                for name in ("job.log", "status.json", "heartbeat.json", "results/error.txt"):
                    local_name = "colab-job.log" if name == "job.log" else Path(name).name
                    get(name, local_name, 90, optional=True)
            except Exception as e:
                print("FINAL_RECOVERY_WARNING " + str(e)[-300:], flush=True)
            finally:
                stopped = False
                for _ in range(3):
                    try:
                        out = call_colab(["stop", "-s", session], 120)[1]
                        print(out, flush=True)
                        stopped = True
                        break
                    except Exception as e:
                        print("STOP_ERROR " + str(e)[-300:], flush=True)
                try:
                    final_balance, us = read_usage()
                    (workdir / "usage-after.txt").write_text(us, encoding="utf-8")
                    sessions_out = call_colab(["sessions"])[1]
                    total_spent = round(max(0.0, initial_balance - final_balance), 2)
                    (workdir / "shutdown.json").write_text(
                        json.dumps(
                            {
                                "session": session,
                                "stop_command_succeeded": stopped,
                                "final_health": final_health,
                                "downloaded_and_verified": len(downloaded),
                                "expected_items": expected_items,
                                "total_spent_units": total_spent,
                                "final_balance_units": final_balance,
                                "active_sessions_output": sessions_out.strip(),
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    print(f"FINAL_BATCH_SPEND {total_spent:.2f} CU ({final_health})", flush=True)
                except Exception as e:
                    print("FINAL_CHECK_WARNING " + str(e), flush=True)


def print_status(workdir: Path) -> None:
    summary = workdir / "live-summary.md"
    if summary.exists():
        print(summary.read_text(encoding="utf-8").strip())
    elif (workdir / "shutdown.json").exists():
        print((workdir / "shutdown.json").read_text(encoding="utf-8").strip())
    else:
        print(f"No active status summary in {workdir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab L4 supervisor for Route C (SheetSage2 + WhisperX).")
    parser.add_argument("--input", type=Path, action="append", default=[], help="Input audio file (.mp3/.wav)")
    parser.add_argument("--lyrics", type=Path, default=None, help="Optional Traditional/Simplified Chinese lyrics .txt")
    parser.add_argument("--workdir", type=Path, default=PROJECT_ROOT / "outputs" / "colab_run", help="Local run dir")
    parser.add_argument("--session", default=SESSION_DEFAULT, help="Colab CLI session name")
    parser.add_argument("--max-spend", type=float, default=MAX_BATCH_SPEND_DEFAULT, help="CU budget cap")
    parser.add_argument("--no-pdf", action="store_true", help="Skip automatic local jianpu PDF rendering")
    parser.add_argument("--capo", default="auto", help="Guitar capo for local PDF: 'auto', 'none', or 0..11")
    parser.add_argument(
        "--difficulty",
        choices=["both", "easy", "standard", "original"],
        default="both",
        help="Guitar chord difficulty ('both' outputs both easy and standard PDFs locally)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate scripts & manifest offline without Colab")
    parser.add_argument("--smoke-test", action="store_true", help="Boot Colab L4, verify GPU, then immediately stop")
    parser.add_argument("--status", type=Path, default=None, help="Print latest status summary from a workdir")
    args = parser.parse_args()

    if args.status:
        print_status(args.status)
    elif args.dry_run:
        run_dry_run(args.workdir, args.input, args.lyrics)
    elif args.smoke_test:
        run_smoke_test(args.workdir, args.session)
    else:
        run_supervisor(
            workdir=args.workdir,
            audio_paths=args.input,
            lyrics_path=args.lyrics,
            session=args.session,
            max_spend=args.max_spend,
            render_local_pdf=not args.no_pdf,
            capo=args.capo,
            difficulty=args.difficulty,
        )


if __name__ == "__main__":
    main()

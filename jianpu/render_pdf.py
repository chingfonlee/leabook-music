"""Compile a jianpu-ly (.jly) file into a LilyPond (.ly) file and PDF/PNG.

Usage:
    python jianpu/render_pdf.py examples/sample_tw.jly --output-dir outputs/sample_tw --png
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_lilypond() -> str:
    """Locate the lilypond executable on PATH or common Windows install locations."""
    found = shutil.which("lilypond")
    if found:
        return found

    candidates: list[str] = []
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        patterns = [
            os.path.join(local_app_data, "Microsoft", "WinGet", "Packages", "LilyPond*", "**", "lilypond.exe"),
            os.path.join(local_app_data, "Microsoft", "WinGet", "Links", "lilypond.exe"),
        ]
        for pat in patterns:
            candidates.extend(glob.glob(pat, recursive=True))

    for root in ("C:\\Program Files", "C:\\Program Files (x86)"):
        candidates.extend(glob.glob(os.path.join(root, "LilyPond*", "**", "lilypond.exe"), recursive=True))

    for path in candidates:
        if os.path.isfile(path):
            return path

    raise FileNotFoundError(
        "Could not find lilypond.exe. Install it with: winget install --id LilyPond.LilyPond"
    )


def inject_cjk_font_paper_block(ly_text: str, font_name: str = "Microsoft JhengHei") -> str:
    """Ensure LilyPond uses a Traditional Chinese-capable font for sans/serif text."""
    if "make-pango-font-tree" in ly_text:
        return ly_text

    font_block = (
        "\n\\paper {\n"
        "  #(define fonts\n"
        "    (make-pango-font-tree\n"
        f'      "{font_name}"\n'
        f'      "{font_name}"\n'
        '      "Consolas"\n'
        "      (/ staff-height pt 20)))\n"
        "}\n"
    )
    # Insert right after \version "..." if present, otherwise prepend.
    lines = ly_text.splitlines(keepends=True)
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("\\version"):
            lines.insert(idx + 1, font_block)
            return "".join(lines)
    return font_block + ly_text


def render_jly(
    jly_path: Path,
    output_dir: Path,
    font_name: str = "Microsoft JhengHei",
    also_png: bool = False,
    png_dpi: int = 180,
) -> dict[str, Path]:
    jly_path = jly_path.resolve()
    if not jly_path.is_file():
        raise FileNotFoundError(f"Input .jly file not found: {jly_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = jly_path.stem
    ly_path = output_dir / f"{stem}.ly"
    pdf_path = output_dir / f"{stem}.pdf"

    # Step 1: Run jianpu-ly via current Python interpreter (strip UTF-8 BOM + normalize CRLF -> LF for Windows safety)
    jly_bytes = jly_path.read_bytes().lstrip(b"\xef\xbb\xbf").replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    proc = subprocess.run(
        [sys.executable, "-m", "jianpu_ly"],
        input=jly_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"jianpu-ly failed (exit {proc.returncode}):\n{err}")

    ly_text = proc.stdout.decode("utf-8")
    ly_text = inject_cjk_font_paper_block(ly_text, font_name=font_name)
    ly_path.write_text(ly_text, encoding="utf-8")

    # Step 2: Run LilyPond to produce PDF
    lilypond_exe = find_lilypond()
    out_prefix = str(output_dir / stem)
    lp_cmd = [lilypond_exe, "-dno-point-and-click", "-o", out_prefix, str(ly_path)]
    lp_proc = subprocess.run(lp_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if lp_proc.returncode != 0 or not pdf_path.is_file():
        raise RuntimeError(
            f"LilyPond PDF compilation failed (exit {lp_proc.returncode}):\n{lp_proc.stderr}\n{lp_proc.stdout}"
        )

    outputs: dict[str, Path] = {"ly": ly_path, "pdf": pdf_path}

    # Step 3 (optional): Render PNG preview pages for visual inspection
    if also_png:
        png_cmd = [
            lilypond_exe,
            "-dno-point-and-click",
            "--png",
            f"-dresolution={png_dpi}",
            "-o",
            out_prefix,
            str(ly_path),
        ]
        png_proc = subprocess.run(png_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if png_proc.returncode != 0:
            raise RuntimeError(f"LilyPond PNG rendering failed:\n{png_proc.stderr}")
        png_files = sorted(output_dir.glob(f"{stem}*.png"))
        if png_files:
            outputs["png"] = png_files[0]

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile .jly to LilyPond PDF (+ optional PNG).")
    parser.add_argument("jly_file", type=Path, help="Path to input .jly file")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--font", default="Microsoft JhengHei", help="CJK font family for LilyPond")
    parser.add_argument("--png", action="store_true", help="Also render PNG preview")
    args = parser.parse_args()

    outputs = render_jly(
        jly_path=args.jly_file,
        output_dir=args.output_dir,
        font_name=args.font,
        also_png=args.png,
    )
    for k, v in outputs.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()

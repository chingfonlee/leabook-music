"""Export OpenUtau (.ustx) verification projects directly from the shared quantized jianpu score.

Ensures 100% single-source-of-truth parity with the rendered PDF score by calling
`jianpu.build_jianpu.build_quantized_score()` directly:
  - Track 1 (Vocal): Quantized 16th-note vocal melody (original MIDI pitch, cross-bar ties merged,
    1-to-1 pinyin or simplified Chinese lyrics, `-` for melisma/slur continuations).
  - Track 2 (Original Ref): PCM 16-bit WAV converted from original MP3 via FFmpeg, sample-aligned
    to Bar 1 via lead-in silence padding (no negative `position`, no MP3 priming delay).
  - Track 3 (Vocals Ref, muted): Separated `vocals.wav` padded identically for A/B solo comparison.
  - Per-bar Tempo Map (`tempos`): Derived from `BeatGridMapper.downbeats` so every barline stays
    locked to the original audio with 0 ms cumulative drift.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from jianpu.build_jianpu import (
    QuantizedScore,
    build_quantized_score,
    load_lyrics_chars,
    load_song_events,
)
from jianpu.lyrics_verifier import read_official_lyrics_raw
from jianpu.timing_verifier import load_beat_this_json
from jianpu.vocal2midi_adapter import (
    _S2T_FALLBACK,
    load_vocal2midi_csv,
    reconcile_official_traditional_lyrics,
)

USTX_RESOLUTION = 480  # Standard OpenUtau ticks per quarter note

# Reverse of _S2T_FALLBACK plus additional Traditional -> Simplified mappings used in our songs.
_EXTRA_T2S: dict[str, str] = {
    "內": "内",
    "嚨": "咙",
    "嬤": "嬷",
    "摺": "折",
    "撲": "扑",
    "曆": "历",
    "籃": "篮",
    "綁": "绑",
    "蕩": "荡",
    "螢": "萤",
    "請": "请",
    "輿": "舆",
    "闖": "闯",
    "魚": "鱼",
    "裡": "里",
    "裏": "里",
    "麼": "么",
    "為": "为",
    "這": "这",
    "說": "说",
    "時": "时",
    "來": "来",
    "還": "还",
    "對": "对",
    "會": "会",
    "過": "过",
    "們": "们",
    "愛": "爱",
    "覺": "觉",
    "讓": "让",
    "聽": "听",
    "見": "见",
    "開": "开",
    "關": "关",
    "問": "问",
    "間": "间",
    "邊": "边",
    "遠": "远",
    "點": "点",
    "頭": "头",
    "顏": "颜",
    "風": "风",
    "飛": "飞",
    "鳥": "鸟",
    "夢": "梦",
    "淚": "泪",
    "溫": "温",
    "滿": "满",
    "燈": "灯",
    "燒": "烧",
    "無": "无",
    "發": "发",
    "聲": "声",
    "臉": "脸",
    "腳": "脚",
    "輕": "轻",
    "轉": "转",
    "輪": "轮",
    "車": "车",
    "門": "门",
    "閃": "闪",
    "雲": "云",
    "電": "电",
    "響": "响",
    "願": "愿",
    "飛": "飞",
    "馬": "马",
    "龍": "龙",
}
_T2S_FALLBACK: dict[str, str] = {v: k for k, v in _S2T_FALLBACK.items()}
_T2S_FALLBACK.update(_EXTRA_T2S)

_OPENCC_T2S: Any = None
_OPENCC_T2S_CHECKED = False
_PYPINYIN_PHRASES_LOADED = False

_SONG_PINYIN_PHRASES: dict[str, list[list[str]]] = {
    "重来": [["chong"], ["lai"]],
    "重新": [["chong"], ["xin"]],
    "重逢": [["chong"], ["feng"]],
    "重复": [["chong"], ["fu"]],
    "长大": [["zhang"], ["da"]],
    "长高": [["zhang"], ["gao"]],
    "快乐": [["kuai"], ["le"]],
    "音乐": [["yin"], ["yue"]],
    "倒转": [["dao"], ["zhuan"]],
    "转身": [["zhuan"], ["shen"]],
    "还在": [["hai"], ["zai"]],
    "还有": [["hai"], ["you"]],
    "还是": [["hai"], ["shi"]],
    "还没": [["hai"], ["mei"]],
    "觉得": [["jue"], ["de"]],
    "睡觉": [["shui"], ["jiao"]],
    "摸着": [["mo"], ["zhe"]],
    "等着": [["deng"], ["zhe"]],
    "看着": [["kan"], ["zhe"]],
    "笑着": [["xiao"], ["zhe"]],
    "朝着": [["chao"], ["zhe"]],
}

# Built-in manifest for the 6 original songs in this repository (used by --batch-all).
DEFAULT_BATCH_SONGS: list[dict[str, str]] = [
    {
        "song_id": "if-normals-story",
        "title": "如果",
        "events": "outputs/run_batch5/results/if-normals-story/events.json",
    },
    {
        "song_id": "bouncing-jumping-me",
        "title": "蹦蹦跳跳的我",
        "events": "outputs/run_batch5/results/bouncing-jumping-me/events.json",
    },
    {
        "song_id": "dear-xiao-yangtao",
        "title": "親愛的小楊桃",
        "events": "outputs/run_dear_xiao_yangtao/results/dear-xiao-yangtao/events.json",
    },
    {
        "song_id": "leap-like-a-fish",
        "title": "像魚一樣跳躍",
        "events": "outputs/run_batch5/results/leap-like-a-fish/events.json",
    },
    {
        "song_id": "the-people-i-love-the-songs-i-love",
        "title": "我們的故事",
        "events": "outputs/run_batch5/results/the-people-i-love-the-songs-i-love/events.json",
    },
    {
        "song_id": "the-place-i-want-to-go-back-to-isnt-called-home",
        "title": "想回去的地方，不叫家",
        "events": "outputs/run_batch5/results/the-place-i-want-to-go-back-to-isnt-called-home/events.json",
    },
]


@dataclass
class AlignmentPlan:
    """Lead-in bar & per-bar tempo map ensuring 0 ms drift against padded WAV references."""

    lead_in_bars: int
    lead_in_ticks: int
    bar_ticks: int
    pad_sec: float
    leading_offset_sec: float
    tempos: list[tuple[int, float]]  # (tick_position, bpm)


def to_simplified_chinese(text: str) -> str:
    """Convert Traditional Chinese to Simplified Chinese (1-to-1 character length preserved)."""
    global _OPENCC_T2S, _OPENCC_T2S_CHECKED
    if not text:
        return ""
    if not _OPENCC_T2S_CHECKED:
        _OPENCC_T2S_CHECKED = True
        try:
            import opencc  # type: ignore

            _OPENCC_T2S = opencc.OpenCC("t2s")
        except Exception:
            _OPENCC_T2S = None

    if _OPENCC_T2S is not None:
        try:
            converted = str(_OPENCC_T2S.convert(text))
            if len(converted) == len(text):
                return converted
        except Exception:
            pass

    return "".join(_T2S_FALLBACK.get(ch, ch) for ch in text)


def _normalize_pinyin_token(raw_py: str) -> str:
    """Normalize a pinyin token for OpenUtau / DiffSinger Mandarin (toneless ASCII, ü -> v)."""
    tok = raw_py.strip().lower().replace("ü", "v")
    tok = re.sub(r"[^a-z]", "", tok)
    return tok or "a"


def convert_lyrics_1to1(chars: Sequence[str], lyric_format: str) -> list[str]:
    """Convert a sequence of per-note lyric strings 1-to-1 into `pinyin`, `simplified`, or `traditional`."""
    fmt = lyric_format.strip().lower()
    if fmt not in ("pinyin", "simplified", "traditional"):
        raise ValueError(f"Unsupported lyric_format: {lyric_format!r}")

    if not chars:
        return []

    if fmt == "traditional":
        return [c if c and c != "—" else "a" for c in chars]

    if fmt == "simplified":
        out: list[str] = []
        for c in chars:
            if not c or c == "—":
                out.append("a")
            else:
                out.append(to_simplified_chinese(c))
        return out

    # fmt == "pinyin": use pypinyin with full-string context for heteronym disambiguation (e.g. 重來 -> chong lai)
    global _PYPINYIN_PHRASES_LOADED
    from pypinyin import Style, load_phrases_dict, pinyin as py_fn  # type: ignore

    if not _PYPINYIN_PHRASES_LOADED:
        load_phrases_dict(_SONG_PINYIN_PHRASES)
        _PYPINYIN_PHRASES_LOADED = True

    single_cjk_indices: list[int] = []
    cjk_buffer: list[str] = []
    for idx, c in enumerate(chars):
        if len(c) == 1 and "\u4e00" <= c <= "\u9fff":
            single_cjk_indices.append(idx)
            cjk_buffer.append(c)

    result = [""] * len(chars)
    if cjk_buffer:
        # pypinyin's phrase dictionary is Simplified Chinese; converting T2S first enables
        # accurate heteronym disambiguation (e.g., 重來 -> 重来 -> chong lai, 音樂 -> 音乐 -> yin yue).
        joined_simp = to_simplified_chinese("".join(cjk_buffer))
        readings = py_fn(joined_simp, style=Style.NORMAL, heteronym=False)
        if len(readings) == len(cjk_buffer):
            for idx, r_list in zip(single_cjk_indices, readings):
                raw_py = r_list[0] if r_list else "a"
                result[idx] = _normalize_pinyin_token(raw_py)
        else:
            # Safe per-char fallback if pypinyin ever splits unexpectedly
            for idx, ch in zip(single_cjk_indices, cjk_buffer):
                r = py_fn(to_simplified_chinese(ch), style=Style.NORMAL, heteronym=False)
                result[idx] = _normalize_pinyin_token(r[0][0] if r and r[0] else "a")

    for idx, c in enumerate(chars):
        if result[idx]:
            continue
        if not c or c == "—":
            result[idx] = "a"
        elif re.fullmatch(r"[A-Za-z]+", c.strip()):
            result[idx] = _normalize_pinyin_token(c)
        else:
            r = py_fn(c, style=Style.NORMAL, heteronym=False)
            result[idx] = _normalize_pinyin_token(r[0][0] if r and r[0] else "a")

    return result


def build_alignment_plan(qscore: QuantizedScore) -> AlignmentPlan:
    """Compute lead-in count-in bar(s), WAV silence padding, and per-bar tempo map."""
    bar_ticks = int(round(qscore.beats_per_bar * USTX_RESOLUTION))
    mapper = qscore.mapper

    if mapper.use_grid and len(mapper.downbeats) >= 2:
        dbs = mapper.downbeats
        leading_offset_sec = float(dbs[0])
        bar0_dur = max(0.25, float(dbs[1] - dbs[0]))
        lead_in_bars = max(1, int(leading_offset_sec // bar0_dur) + 1)
        pad_sec = max(0.0, lead_in_bars * bar0_dur - leading_offset_sec)
        lead_in_ticks = lead_in_bars * bar_ticks

        bpm_lead = round(60.0 * qscore.beats_per_bar / bar0_dur, 4)
        tempos: list[tuple[int, float]] = [(0, bpm_lead)]
        last_bpm = bpm_lead

        for b in range(qscore.total_bars):
            if b + 1 < len(dbs):
                b_dur = max(0.25, float(dbs[b + 1] - dbs[b]))
            else:
                b_dur = max(0.25, float(getattr(mapper, "med_bar_sec", bar0_dur)))
            bpm_b = round(60.0 * qscore.beats_per_bar / b_dur, 4)
            if abs(bpm_b - last_bpm) >= 0.005:
                tempos.append(((b + lead_in_bars) * bar_ticks, bpm_b))
                last_bpm = bpm_b

        return AlignmentPlan(
            lead_in_bars=lead_in_bars,
            lead_in_ticks=lead_in_ticks,
            bar_ticks=bar_ticks,
            pad_sec=pad_sec,
            leading_offset_sec=leading_offset_sec,
            tempos=tempos,
        )

    # Fallback when no beat grid is present: constant tempo, 1 lead-in bar
    bpm_const = round(max(30.0, float(qscore.tempo)), 4)
    bar0_dur = 60.0 * qscore.beats_per_bar / bpm_const
    return AlignmentPlan(
        lead_in_bars=1,
        lead_in_ticks=bar_ticks,
        bar_ticks=bar_ticks,
        pad_sec=bar0_dur,
        leading_offset_sec=0.0,
        tempos=[(0, bpm_const)],
    )


def convert_audio_to_padded_wav(
    src_audio: Path,
    dst_wav: Path,
    *,
    pad_sec: float = 0.0,
    sample_rate: int = 44100,
) -> float:
    """Convert MP3/WAV to PCM 16-bit WAV with exact sample-level leading silence padding.

    Returns the output WAV duration in milliseconds.
    """
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    pad_samples = max(0, int(round(pad_sec * sample_rate)))

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_audio),
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
    ]
    if pad_samples > 0:
        cmd.extend(["-af", f"adelay={pad_samples}S:all=1"])
    cmd.extend(["-c:a", "pcm_s16le", str(dst_wav)])

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed converting {src_audio} -> {dst_wav}: {proc.stderr.strip()}")

    return get_wav_duration_ms(dst_wav)


def get_wav_duration_ms(wav_path: Path) -> float:
    """Read exact duration of a PCM WAV file in milliseconds."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
    if rate <= 0:
        return 0.0
    return round((frames / float(rate)) * 1000.0, 3)


def _yaml_quote(value: str) -> str:
    """Quote a string safely for YAML 1.2."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _sanitize_filename(name: str) -> str:
    """Make a title safe for Windows filenames while preserving Traditional Chinese."""
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name).strip()
    return cleaned or "untitled"


def render_ustx_yaml(
    qscore: QuantizedScore,
    plan: AlignmentPlan,
    *,
    lyric_format: str = "pinyin",
    singer: str = "",
    phonemizer: str = "OpenUtau.Core.DefaultPhonemizer",
    orig_wav_rel: str | None = None,
    orig_wav_dur_ms: float = 0.0,
    vocals_wav_rel: str | None = None,
    vocals_wav_dur_ms: float = 0.0,
) -> str:
    """Serialize a QuantizedScore + AlignmentPlan + reference WAVs into OpenUtau YAML 1.2 (.ustx)."""
    ticks_per_slot = USTX_RESOLUTION // (qscore.grid_subdivision // 4)
    q_notes = qscore.quantized_notes

    # Convert non-melisma lyrics 1-to-1 while preserving exact note alignment
    non_mel_indices = [i for i, qn in enumerate(q_notes) if not qn.is_melisma]
    non_mel_raw = [q_notes[i].lyric for i in non_mel_indices]
    non_mel_converted = convert_lyrics_1to1(non_mel_raw, lyric_format)
    converted_by_idx = dict(zip(non_mel_indices, non_mel_converted))

    initial_bpm = plan.tempos[0][1] if plan.tempos else round(qscore.tempo, 4)
    comment = (
        f"leabook-music OpenUtau verification | grid=1/{qscore.grid_subdivision} | "
        f"lyric_format={lyric_format} | orig_key={qscore.orig_key} | "
        f"lead_in_bars={plan.lead_in_bars} | lead_offset={plan.leading_offset_sec:.3f}s | "
        f"wav_pad={plan.pad_sec:.3f}s"
    )

    lines: list[str] = [
        f"name: {_yaml_quote(qscore.title)}",
        f"comment: {_yaml_quote(comment)}",
        'output_dir: "Vocal"',
        'cache_dir: "UCache"',
        'ustx_version: "0.6"',
        f"resolution: {USTX_RESOLUTION}",
        f"bpm: {initial_bpm}",
        f"beat_per_bar: {qscore.num}",
        f"beat_unit: {qscore.den}",
        "expressions:",
        "  dyn:",
        '    name: "dynamics (curve)"',
        '    abbr: "dyn"',
        '    type: "Curve"',
        "    min: -240",
        "    max: 120",
        "    default_value: 0",
        "    is_flag: false",
        '    flag: ""',
        "  pitd:",
        '    name: "pitch deviation (curve)"',
        '    abbr: "pitd"',
        '    type: "Curve"',
        "    min: -1200",
        "    max: 1200",
        "    default_value: 0",
        "    is_flag: false",
        '    flag: ""',
        "  vel:",
        '    name: "velocity"',
        '    abbr: "vel"',
        '    type: "Numerical"',
        "    min: 0",
        "    max: 200",
        "    default_value: 100",
        "    is_flag: false",
        '    flag: ""',
        "  vol:",
        '    name: "volume"',
        '    abbr: "vol"',
        '    type: "Numerical"',
        "    min: 0",
        "    max: 200",
        "    default_value: 100",
        "    is_flag: false",
        '    flag: ""',
        "exp_selectors:",
        "  - dyn",
        "  - pitd",
        "  - vel",
        "  - vol",
        "exp_primary: 0",
        "exp_secondary: 1",
        f"key: {qscore.tonic_pc}",
        "time_signatures:",
        "  - bar_position: 0",
        f"    beat_per_bar: {qscore.num}",
        f"    beat_unit: {qscore.den}",
        "tempos:",
    ]

    for pos, bpm_val in plan.tempos:
        lines.append(f"  - position: {pos}")
        lines.append(f"    bpm: {bpm_val}")

    # Tracks: 0 = Vocal (OpenUtau singer), 1 = Original Ref WAV, 2 = Vocals Ref WAV (muted)
    tracks: list[dict[str, Any]] = [
        {
            "track_name": "Vocal (簡譜驗證)",
            "singer": singer,
            "phonemizer": phonemizer,
            "track_color": "Blue",
            "mute": False,
            "volume": 0.0,
            "pan": 0.0,
        }
    ]
    if orig_wav_rel is not None:
        tracks.append(
            {
                "track_name": "Original Ref (原曲)",
                "singer": "",
                "phonemizer": "OpenUtau.Core.DefaultPhonemizer",
                "track_color": "Green",
                "mute": False,
                "volume": -6.0,
                "pan": 0.0,
            }
        )
    if vocals_wav_rel is not None:
        tracks.append(
            {
                "track_name": "Vocals Ref (分離原唱)",
                "singer": "",
                "phonemizer": "OpenUtau.Core.DefaultPhonemizer",
                "track_color": "Orange",
                "mute": True,
                "volume": -3.0,
                "pan": 0.0,
            }
        )

    lines.append("tracks:")
    for tr in tracks:
        lines.extend(
            [
                f"  - track_name: {_yaml_quote(tr['track_name'])}",
                f"    singer: {_yaml_quote(tr['singer'])}",
                f"    phonemizer: {_yaml_quote(tr['phonemizer'])}",
                "    renderer_settings: {}",
                f"    track_color: {_yaml_quote(tr['track_color'])}",
                f"    mute: {'true' if tr['mute'] else 'false'}",
                "    solo: false",
                f"    volume: {tr['volume']}",
                f"    pan: {tr['pan']}",
            ]
        )

    # Voice part (Track 0)
    lines.extend(
        [
            "voice_parts:",
            f"  - name: {_yaml_quote(qscore.title)}",
            '    comment: ""',
            "    track_no: 0",
            "    position: 0",
            "    notes:",
        ]
    )

    for idx, qn in enumerate(q_notes):
        note_pos = plan.lead_in_ticks + qn.start_slot * ticks_per_slot
        note_dur = max(ticks_per_slot, (qn.end_slot - qn.start_slot) * ticks_per_slot)
        lyric_tok = "-" if qn.is_melisma else converted_by_idx.get(idx, "a")
        lines.extend(
            [
                f"      - position: {note_pos}",
                f"        duration: {note_dur}",
                f"        tone: {qn.midi}",
                f"        lyric: {_yaml_quote(lyric_tok)}",
                "        pitch:",
                "          data:",
                "            - {x: -40, y: 0, shape: io}",
                "            - {x: 40, y: 0, shape: io}",
                "          snap_first: true",
                "        vibrato:",
                "          length: 0",
                "          period: 175",
                "          depth: 25",
                "          in: 10",
                "          out: 10",
                "          shift: 0",
                "          drift: 0",
                "          vol_link: 0",
            ]
        )

    # Wave parts (Track 1: Original Ref, Track 2: Vocals Ref)
    wave_parts_entries: list[tuple[str, int, str, float]] = []
    next_track_no = 1
    if orig_wav_rel is not None:
        wave_parts_entries.append(("Original Ref", next_track_no, orig_wav_rel, orig_wav_dur_ms))
        next_track_no += 1
    if vocals_wav_rel is not None:
        wave_parts_entries.append(("Vocals Ref", next_track_no, vocals_wav_rel, vocals_wav_dur_ms))

    if wave_parts_entries:
        lines.append("wave_parts:")
        for wp_name, wp_track, wp_rel, wp_dur in wave_parts_entries:
            lines.extend(
                [
                    f"  - name: {_yaml_quote(wp_name)}",
                    '    comment: ""',
                    f"    track_no: {wp_track}",
                    "    position: 0",
                    f"    relative_path: {_yaml_quote(wp_rel)}",
                    f"    file_duration_ms: {wp_dur}",
                    "    skip_ms: 0",
                    "    trim_ms: 0",
                ]
            )
    else:
        lines.append("wave_parts: []")

    lines.append("")
    return "\n".join(lines)


def export_song_to_ustx(
    *,
    events_path: Path,
    official_lyrics_path: Path | None,
    vocal_csv_path: Path | None,
    asr_match_log_path: Path | None,
    beat_this_json_path: Path | None,
    orig_audio_path: Path | None,
    vocals_wav_path: Path | None,
    out_dir: Path,
    title: str,
    song_id: str | None = None,
    asr_lyrics_path: Path | None = None,
    lyric_format: str = "pinyin",
    grid_subdivision: int = 16,
    singer: str = "",
    phonemizer: str = "OpenUtau.Core.DefaultPhonemizer",
    skip_audio_convert: bool = False,
) -> dict[str, Any]:
    """Build quantized score and export a self-contained OpenUtau `.ustx` folder."""
    song = load_song_events(events_path)
    asr_lyrics = load_lyrics_chars(asr_lyrics_path)
    official_raw = read_official_lyrics_raw(official_lyrics_path) if official_lyrics_path else None

    vocal_notes_aligned = None
    if vocal_csv_path is not None:
        raw_vocal = load_vocal2midi_csv(vocal_csv_path)
        if official_raw is not None:
            vocal_notes_aligned, _ = reconcile_official_traditional_lyrics(
                raw_vocal,
                official_raw,
                asr_match_log_path=asr_match_log_path,
            )
        else:
            vocal_notes_aligned = raw_vocal

    beat_this_downbeats = None
    if beat_this_json_path is not None:
        bt = load_beat_this_json(beat_this_json_path)
        beat_this_downbeats = bt.get("downbeats") or None
        if bt.get("estimated_bpm"):
            song["tempo"] = float(bt["estimated_bpm"])

    qscore = build_quantized_score(
        song,
        asr_lyrics,
        title=title,
        official_lyrics_text=official_raw,
        grid_subdivision=grid_subdivision,
        vocal_notes_aligned=vocal_notes_aligned,
        beat_this_downbeats=beat_this_downbeats,
    )
    plan = build_alignment_plan(qscore)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = song_id or events_path.parent.name
    safe_title = _sanitize_filename(title)

    orig_wav_rel: str | None = None
    orig_wav_dur_ms = 0.0
    if orig_audio_path is not None and orig_audio_path.is_file():
        orig_wav_name = f"{stem}_orig_ref.wav"
        orig_wav_dst = out_dir / orig_wav_name
        if not skip_audio_convert:
            orig_wav_dur_ms = convert_audio_to_padded_wav(
                orig_audio_path,
                orig_wav_dst,
                pad_sec=plan.pad_sec,
            )
        elif orig_wav_dst.is_file():
            orig_wav_dur_ms = get_wav_duration_ms(orig_wav_dst)
        orig_wav_rel = orig_wav_name

    vocals_wav_rel: str | None = None
    vocals_wav_dur_ms = 0.0
    if vocals_wav_path is not None and vocals_wav_path.is_file():
        vocals_wav_name = f"{stem}_vocals_ref.wav"
        vocals_wav_dst = out_dir / vocals_wav_name
        if not skip_audio_convert:
            vocals_wav_dur_ms = convert_audio_to_padded_wav(
                vocals_wav_path,
                vocals_wav_dst,
                pad_sec=plan.pad_sec,
            )
        elif vocals_wav_dst.is_file():
            vocals_wav_dur_ms = get_wav_duration_ms(vocals_wav_dst)
        vocals_wav_rel = vocals_wav_name

    ustx_text = render_ustx_yaml(
        qscore,
        plan,
        lyric_format=lyric_format,
        singer=singer,
        phonemizer=phonemizer,
        orig_wav_rel=orig_wav_rel,
        orig_wav_dur_ms=orig_wav_dur_ms,
        vocals_wav_rel=vocals_wav_rel,
        vocals_wav_dur_ms=vocals_wav_dur_ms,
    )

    ustx_path = out_dir / f"{safe_title}.ustx"
    ustx_path.write_text(ustx_text, encoding="utf-8", newline="\n")

    melisma_count = sum(1 for n in qscore.quantized_notes if n.is_melisma)
    lyrical_count = len(qscore.quantized_notes) - melisma_count
    return {
        "song_id": stem,
        "title": title,
        "ustx": str(ustx_path),
        "orig_wav": str(out_dir / orig_wav_rel) if orig_wav_rel else None,
        "vocals_wav": str(out_dir / vocals_wav_rel) if vocals_wav_rel else None,
        "orig_key": qscore.orig_key,
        "lyric_format": lyric_format,
        "total_bars": qscore.total_bars,
        "lead_in_bars": plan.lead_in_bars,
        "leading_offset_sec": round(plan.leading_offset_sec, 4),
        "pad_sec": round(plan.pad_sec, 4),
        "tempo_points": len(plan.tempos),
        "note_count": len(qscore.quantized_notes),
        "lyrical_note_count": lyrical_count,
        "melisma_note_count": melisma_count,
        "orig_wav_dur_ms": orig_wav_dur_ms,
        "vocals_wav_dur_ms": vocals_wav_dur_ms,
    }


def export_batch_all(
    *,
    repo_root: Path,
    out_root: Path,
    lyric_format: str = "pinyin",
    grid_subdivision: int = 16,
    singer: str = "",
    phonemizer: str = "OpenUtau.Core.DefaultPhonemizer",
    skip_audio_convert: bool = False,
) -> list[dict[str, Any]]:
    """Batch-export all 6 songs in the repository into `out_root/<song_id>/`."""
    results: list[dict[str, Any]] = []
    for item in DEFAULT_BATCH_SONGS:
        sid = item["song_id"]
        title = item["title"]
        dirb = repo_root / "outputs" / "poc_direction_b" / sid
        events_path = repo_root / item["events"]
        official_lyrics = repo_root / "inputs" / f"{sid}.txt"
        orig_mp3 = repo_root / "inputs" / f"{sid}.mp3"
        vocal_csv = dirb / "vocal2midi_notes.csv"
        asr_log = dirb / "asr_match_log.txt"
        beat_this = dirb / "beat_this.json"
        vocals_wav = dirb / "vocals.wav"

        res = export_song_to_ustx(
            events_path=events_path,
            official_lyrics_path=official_lyrics if official_lyrics.is_file() else None,
            vocal_csv_path=vocal_csv if vocal_csv.is_file() else None,
            asr_match_log_path=asr_log if asr_log.is_file() else None,
            beat_this_json_path=beat_this if beat_this.is_file() else None,
            orig_audio_path=orig_mp3 if orig_mp3.is_file() else None,
            vocals_wav_path=vocals_wav if vocals_wav.is_file() else None,
            out_dir=out_root / sid,
            title=title,
            song_id=sid,
            lyric_format=lyric_format,
            grid_subdivision=grid_subdivision,
            singer=singer,
            phonemizer=phonemizer,
            skip_audio_convert=skip_audio_convert,
        )
        results.append(res)
    return results


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Export OpenUtau (.ustx) verification project(s) from the shared quantized jianpu score."
    )
    parser.add_argument(
        "--batch-all",
        action="store_true",
        help="Batch-export all 6 songs in the repository to --out-dir/<song-id>/.",
    )
    parser.add_argument("--events", type=Path, default=None, help="Path to SheetSage2 events.json")
    parser.add_argument("--official-lyrics", type=Path, default=None, help="Path to official lyrics (.txt/.pdf)")
    parser.add_argument("--asr-lyrics", type=Path, default=None, help="Optional WhisperX lyrics_chars.json")
    parser.add_argument("--vocal-csv", type=Path, default=None, help="Path to Vocal2Midi vocal2midi_notes.csv")
    parser.add_argument("--asr-match-log", type=Path, default=None, help="Path to Vocal2Midi asr_match_log.txt")
    parser.add_argument("--beat-this-json", type=Path, default=None, help="Path to CPJKU/beat_this beat_this.json")
    parser.add_argument("--orig-audio", type=Path, default=None, help="Path to original MP3/WAV reference audio")
    parser.add_argument("--vocals-wav", type=Path, default=None, help="Optional path to separated vocals.wav")
    parser.add_argument("--title", default=None, help="Song title")
    parser.add_argument("--song-id", default=None, help="Optional song identifier for WAV filenames")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/openutau"),
        help="Output directory (default: outputs/openutau)",
    )
    parser.add_argument(
        "--lyric-format",
        choices=["pinyin", "simplified", "traditional"],
        default="pinyin",
        help="Lyric format in OpenUtau notes: pinyin (default), simplified, or traditional.",
    )
    parser.add_argument(
        "--grid-subdivision",
        type=int,
        choices=[8, 16],
        default=16,
        help="Quantization grid subdivision (default: 16, matching Direction-B PDFs).",
    )
    parser.add_argument(
        "--singer",
        default="",
        help="Optional OpenUtau singer name for Track 1 (e.g. 绮萱_v2.7.0).",
    )
    parser.add_argument(
        "--phonemizer",
        default="OpenUtau.Core.DefaultPhonemizer",
        help="OpenUtau phonemizer class for Track 1 (e.g. OpenUtau.Core.DiffSinger.DiffSingerChinesePhonemizer).",
    )
    parser.add_argument(
        "--skip-audio-convert",
        action="store_true",
        help="Reuse existing padded WAV files in --out-dir without re-running FFmpeg.",
    )
    args = parser.parse_args()

    if args.batch_all:
        repo_root = Path.cwd()
        results = export_batch_all(
            repo_root=repo_root,
            out_root=args.out_dir,
            lyric_format=args.lyric_format,
            grid_subdivision=args.grid_subdivision,
            singer=args.singer,
            phonemizer=args.phonemizer,
            skip_audio_convert=args.skip_audio_convert,
        )
        print(json.dumps({"count": len(results), "songs": results}, ensure_ascii=False, indent=2))
        return

    if args.events is None:
        parser.error("Either --batch-all or --events must be provided.")

    res = export_song_to_ustx(
        events_path=args.events,
        official_lyrics_path=args.official_lyrics,
        vocal_csv_path=args.vocal_csv,
        asr_match_log_path=args.asr_match_log,
        beat_this_json_path=args.beat_this_json,
        orig_audio_path=args.orig_audio,
        vocals_wav_path=args.vocals_wav,
        out_dir=args.out_dir,
        title=args.title or args.events.parent.name,
        song_id=args.song_id,
        asr_lyrics_path=args.asr_lyrics,
        lyric_format=args.lyric_format,
        grid_subdivision=args.grid_subdivision,
        singer=args.singer,
        phonemizer=args.phonemizer,
        skip_audio_convert=args.skip_audio_convert,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

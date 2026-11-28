"""Unit tests enforcing the Official Lyrics Purity Rule:
ASR (WhisperX) is used ONLY for timing/positioning; emitted lyrics MUST come from
the user-provided official lyrics.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from jianpu.lyrics_verifier import (
    LyricsVerificationError,
    TimedChar,
    align_official_lyrics_to_note_spans,
    extract_official_lyric_lines,
    project_official_lyrics_onto_asr_timestamps,
    verify_jly_lyrics_against_official,
)

OFFICIAL_RUGUO = """\
如果
[Verse]
如果 時間倒轉
人生可以重來
家一直還在
我想要爸媽溫暖的 關懷
[Chorus]
笑聲淚水感慨 一直存在
監牢煎熬 時間真是難耐
自由青春 慢了半拍
我的愛 散了卻還在 等著再回來
[Verse 3]
如果
人生可以重來
女兒啊 寶貝會再來
哭哭鬧鬧 我也釋懷
[Bridge]
內心迷惑 就變了樣
生命故事 失去方向
"""


class TestLyricsVerifier(unittest.TestCase):
    def test_extract_official_lines_strips_section_headers_and_metadata(self) -> None:
        raw = """\
07 親愛的小楊桃-爸爸給女兒的歌 1140428
作詞：皮球(明陽中學學生)＋AI 工具
[Verse]
親愛的小楊桃 五歲的你像光
[Chorus]
我送你的禮物 不是很大的糖
"""
        lines = extract_official_lyric_lines(raw)
        self.assertEqual(lines, ["親愛的小楊桃五歲的你像光", "我送你的禮物不是很大的糖"])

    def test_project_official_lyrics_replaces_asr_homophones_preserving_timing(self) -> None:
        asr = [
            TimedChar("笑", 10.0, 10.2),
            TimedChar("聲", 10.2, 10.4),
            TimedChar("淚", 10.4, 10.6),
            TimedChar("水", 10.6, 10.8),
            TimedChar("乾", 10.8, 11.0),
            TimedChar("開", 11.0, 11.2),
            TimedChar("監", 13.0, 13.2),
            TimedChar("牢", 13.2, 13.4),
            TimedChar("煎", 13.4, 13.6),
            TimedChar("熬", 13.6, 13.8),
            TimedChar("時", 13.8, 14.0),
            TimedChar("間", 14.0, 14.2),
            TimedChar("真", 14.2, 14.4),
            TimedChar("難", 14.4, 14.6),
            TimedChar("捱", 14.6, 14.8),
        ]
        projected = project_official_lyrics_onto_asr_timestamps(asr, OFFICIAL_RUGUO)
        text = "".join(c.char for c in projected)
        self.assertNotIn("乾開", text)
        self.assertNotIn("捱", text)
        self.assertIn("笑聲淚水感慨", text)
        self.assertIn("監牢煎熬", text)
        self.assertAlmostEqual(projected[0].start, 10.0, delta=0.05)
        self.assertAlmostEqual(projected[-1].end, 14.8, delta=0.05)

    def test_verifier_rejects_asr_typos_and_metadata_in_jly(self) -> None:
        bad_jly = """\
title=如果
1=C
4/4
4=78

chords=
c1

1 2 3 4 |

H:
笑 聲 淚 水 乾 開 堅 堅 保 — 0 7 [Verse]
"""
        report = verify_jly_lyrics_against_official(bad_jly, OFFICIAL_RUGUO, strict=False)
        self.assertFalse(report.passed)
        self.assertIn("乾", report.unauthorized_chars)
        self.assertIn("堅", report.unauthorized_chars)
        self.assertIn("[Verse]", report.forbidden_tokens)

        with self.assertRaises(LyricsVerificationError):
            verify_jly_lyrics_against_official(bad_jly, OFFICIAL_RUGUO, strict=True)

    def test_verifier_catches_missing_single_char_like_ruguo_shijian_dao(self) -> None:
        # Missing '轉' from '如果時間倒轉' and '來' from '人生可以重來' MUST fail verification
        dropped_jly = """\
title=如果
1=C
4/4
4=78

chords=
c1

1 2 3 4 |

H:
如 果 時 間 倒 人 生 可 以 重
"""
        report = verify_jly_lyrics_against_official(dropped_jly, OFFICIAL_RUGUO, strict=False)
        self.assertFalse(report.passed)
        self.assertIn("如果時間倒轉", report.missing_lines)
        self.assertIn("人生可以重來", report.missing_lines)

    def test_note_first_alignment_never_drops_chars_when_fewer_notes_than_chars(self) -> None:
        # 5 note slots for 6-char line '如果時間倒轉' -> must group instead of dropping '轉'
        spans = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
        assigned = align_official_lyrics_to_note_spans(spans, [], "如果 時間倒轉")
        self.assertEqual("".join(assigned), "如果時間倒轉")
        self.assertEqual(len(assigned), 5)

    def test_verifier_passes_100_percent_on_corrected_real_jly_files(self) -> None:
        root = Path(__file__).resolve().parent.parent
        dear_jly = root / "outputs" / "run_dear_xiao_yangtao" / "results" / "dear-xiao-yangtao" / "dear-xiao-yangtao_C_easy.jly"
        dear_txt = root / "inputs" / "dear-xiao-yangtao.txt"
        if dear_jly.is_file() and dear_txt.is_file():
            rep = verify_jly_lyrics_against_official(
                dear_jly.read_text(encoding="utf-8"),
                dear_txt.read_text(encoding="utf-8"),
                strict=True,
            )
            self.assertTrue(rep.passed)
            self.assertEqual(rep.match_ratio, 1.0)

        story_jly = root / "outputs" / "run_batch5" / "results" / "the-people-i-love-the-songs-i-love" / "the-people-i-love-the-songs-i-love_C_easy.jly"
        story_txt = root / "inputs" / "the-people-i-love-the-songs-i-love.txt"
        if story_jly.is_file() and story_txt.is_file():
            rep = verify_jly_lyrics_against_official(
                story_jly.read_text(encoding="utf-8"),
                story_txt.read_text(encoding="utf-8"),
                strict=True,
            )
            self.assertTrue(rep.passed)
            self.assertEqual(rep.match_ratio, 1.0)


if __name__ == "__main__":
    unittest.main()

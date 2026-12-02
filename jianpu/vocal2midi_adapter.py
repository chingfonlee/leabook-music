"""Adapter & official Traditional Chinese lyrics reconciler for Vocal2Midi CSV output.

Loads Vocal2Midi (`--quant-step 0 --formats csv --pitch-format number --round-pitch`)
note timelines (`onset,offset,pitch,lyric`, where `lyric == "-"` or `"+"` denotes a
melisma / slur continuation note) and reconciles them 1-to-1 against the user's
official Traditional Chinese lyrics without ever stuffing multiple characters onto
a single note.

Supports both:
  1. Hanzi CSVs (Simplified or Traditional Chinese in `lyric` column).
  2. Pinyin CSVs (toneless ASCII pinyin from Vocal2Midi's PinyinASR, e.g. `ru, guo, shi, jian`),
     leveraging `asr_match_log.txt` chunk segments + `pypinyin` heteronym phonetic DP alignment,
     naturally handling repeated choruses/verses while preserving 100% official Traditional Chinese.
"""

from __future__ import annotations

import csv
import difflib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from jianpu.lyrics_verifier import extract_official_lyric_lines

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_PINYIN_RE = re.compile(r"^[A-Za-z]+$")

# Common Simplified -> Traditional Chinese mapping used as a zero-dependency fallback
# when `opencc` is not installed in the local Python environment.
_S2T_FALLBACK: dict[str, str] = {
    "爱": "愛", "碍": "礙", "安": "安", "罢": "罷", "摆": "擺", "败": "敗", "办": "辦",
    "帮": "幫", "宝": "寶", "报": "報", "备": "備", "贝": "貝", "笔": "筆", "毕": "畢",
    "闭": "閉", "边": "邊", "编": "編", "变": "變", "标": "標", "别": "別", "滨": "濱",
    "补": "補", "布": "布", "才": "才", "财": "財", "参": "參", "惨": "慘", "灿": "燦",
    "苍": "蒼", "仓": "倉", "测": "測", "层": "層", "产": "產", "长": "長", "偿": "償",
    "场": "場", "畅": "暢", "车": "車", "彻": "徹", "尘": "塵", "衬": "襯", "称": "稱",
    "诚": "誠", "迟": "遲", "齿": "齒", "冲": "衝", "虫": "蟲", "丑": "醜", "筹": "籌",
    "处": "處", "触": "觸", "传": "傳", "创": "創", "纯": "純", "词": "詞", "辞": "辭",
    "从": "從", "聪": "聰", "错": "錯", "达": "達", "带": "帶", "单": "單", "担": "擔",
    "胆": "膽", "弹": "彈", "当": "當", "党": "黨", "荡": "盪", "导": "導", "岛": "島",
    "灯": "燈", "敌": "敵", "递": "遞", "点": "點", "电": "電", "垫": "墊", "调": "調",
    "叠": "疊", "订": "訂", "东": "東", "冻": "凍", "动": "動", "斗": "鬥", "独": "獨",
    "读": "讀", "断": "斷", "对": "對", "队": "隊", "顿": "頓", "夺": "奪", "恶": "惡",
    "儿": "兒", "发": "發", "罚": "罰", "烦": "煩", "范": "範", "飞": "飛", "费": "費",
    "纷": "紛", "坟": "墳", "奋": "奮", "丰": "豐", "风": "風", "疯": "瘋", "缝": "縫",
    "凤": "鳳", "肤": "膚", "扶": "扶", "抚": "撫", "复": "復", "负": "負", "妇": "婦",
    "该": "該", "盖": "蓋", "干": "乾", "赶": "趕", "刚": "剛", "钢": "鋼", "岗": "崗",
    "个": "個", "给": "給", "贡": "貢", "沟": "溝", "构": "構", "购": "購", "够": "夠",
    "顾": "顧", "关": "關", "观": "觀", "馆": "館", "惯": "慣", "广": "廣", "归": "歸",
    "龟": "龜", "规": "規", "轨": "軌", "柜": "櫃", "贵": "貴", "国": "國", "过": "過",
    "还": "還", "汉": "漢", "号": "號", "贺": "賀", "红": "紅", "后": "後", "护": "護",
    "户": "戶", "华": "華", "划": "劃", "画": "畫", "话": "話", "怀": "懷", "坏": "壞",
    "欢": "歡", "环": "環", "缓": "緩", "换": "換", "唤": "喚", "黄": "黃", "谎": "謊",
    "挥": "揮", "辉": "輝", "毁": "毀", "汇": "匯", "会": "會", "绘": "繪", "浑": "渾",
    "伙": "夥", "获": "獲", "击": "擊", "机": "機", "积": "積", "极": "極", "级": "級",
    "挤": "擠", "几": "幾", "计": "計", "记": "記", "纪": "紀", "际": "際", "继": "繼",
    "夹": "夾", "价": "價", "驾": "駕", "坚": "堅", "间": "間", "艰": "艱", "监": "監",
    "兼": "兼", "检": "檢", "简": "簡", "见": "見", "建": "建", "剑": "劍", "渐": "漸",
    "将": "將", "奖": "獎", "讲": "講", "酱": "醬", "胶": "膠", "娇": "嬌", "浇": "澆",
    "骄": "驕", "觉": "覺", "脚": "腳", "阶": "階", "节": "節", "洁": "潔", "结": "結",
    "届": "屆", "紧": "緊", "进": "進", "尽": "盡", "惊": "驚", "经": "經", "竞": "競",
    "镜": "鏡", "净": "淨", "静": "靜", "纠": "糾", "旧": "舊", "举": "舉", "剧": "劇",
    "据": "據", "惧": "懼", "卷": "捲", "决": "決", "绝": "絕", "军": "軍", "开": "開",
    "凯": "凱", "颗": "顆", "壳": "殼", "课": "課", "肯": "肯", "恳": "懇", "块": "塊",
    "宽": "寬", "矿": "礦", "亏": "虧", "困": "困", "扩": "擴", "阔": "闊", "蜡": "蠟",
    "来": "來", "赖": "賴", "兰": "蘭", "拦": "攔", "栏": "欄", "蓝": "藍", "览": "覽",
    "懒": "懶", "烂": "爛", "捞": "撈", "劳": "勞", "乐": "樂", "泪": "淚", "类": "類",
    "离": "離", "礼": "禮", "里": "裡", "历": "歷", "厉": "厲", "丽": "麗", "励": "勵",
    "连": "連", "帘": "簾", "怜": "憐", "联": "聯", "脸": "臉", "练": "練", "恋": "戀",
    "凉": "涼", "粮": "糧", "两": "兩", "谅": "諒", "辽": "遼", "疗": "療", "临": "臨",
    "邻": "鄰", "灵": "靈", "龄": "齡", "领": "領", "刘": "劉", "浏": "瀏", "龙": "龍",
    "楼": "樓", "漏": "漏", "卢": "盧", "炉": "爐", "芦": "蘆", "陆": "陸", "录": "錄",
    "虑": "慮", "绿": "綠", "乱": "亂", "略": "略", "轮": "輪", "伦": "倫", "论": "論",
    "罗": "羅", "逻": "邏", "妈": "媽", "马": "馬", "吗": "嗎", "买": "買", "迈": "邁",
    "卖": "賣", "脉": "脈", "瞒": "瞞", "满": "滿", "漫": "漫", "猫": "貓", "么": "麼",
    "没": "沒", "门": "門", "闷": "悶", "们": "們", "梦": "夢", "弥": "彌", "谜": "謎",
    "觅": "覓", "绵": "綿", "面": "面", "灭": "滅", "鸣": "鳴", "铭": "銘", "谋": "謀",
    "亩": "畝", "难": "難", "挠": "撓", "恼": "惱", "脑": "腦", "闹": "鬧", "拟": "擬",
    "酿": "釀", "鸟": "鳥", "宁": "寧", "浓": "濃", "农": "農", "诺": "諾", "欧": "歐",
    "盘": "盤", "庞": "龐", "抛": "拋", "喷": "噴", "鹏": "鵬", "飘": "飄", "频": "頻",
    "评": "評", "凭": "憑", "泼": "潑", "朴": "樸", "铺": "鋪", "谱": "譜", "栖": "棲",
    "齐": "齊", "骑": "騎", "启": "啟", "气": "氣", "弃": "棄", "牵": "牽", "铅": "鉛",
    "迁": "遷", "签": "簽", "谦": "謙", "钱": "錢", "浅": "淺", "潜": "潛", "枪": "槍",
    "强": "強", "墙": "牆", "抢": "搶", "桥": "橋", "窍": "竅", "亲": "親", "钦": "欽",
    "寝": "寢", "轻": "輕", "倾": "傾", "清": "清", "庆": "慶", "穷": "窮", "区": "區",
    "驱": "驅", "趋": "趨", "权": "權", "劝": "勸", "却": "卻", "确": "確", "让": "讓",
    "饶": "饒", "扰": "擾", "绕": "繞", "热": "熱", "认": "認", "荣": "榮", "融": "融",
    "软": "軟", "锐": "銳", "润": "潤", "洒": "灑", "伞": "傘", "丧": "喪", "扫": "掃",
    "涩": "澀", "杀": "殺", "纱": "紗", "筛": "篩", "晒": "曬", "删": "刪", "闪": "閃",
    "伤": "傷", "赏": "賞", "烧": "燒", "舍": "捨", "摄": "攝", "设": "設", "绅": "紳",
    "审": "審", "渗": "滲", "声": "聲", "绳": "繩", "胜": "勝", "圣": "聖", "师": "師",
    "诗": "詩", "湿": "濕", "时": "時", "实": "實", "识": "識", "驶": "駛", "势": "勢",
    "释": "釋", "饰": "飾", "视": "視", "试": "試", "寿": "壽", "兽": "獸", "书": "書",
    "枢": "樞", "输": "輸", "赎": "贖", "属": "屬", "术": "術", "树": "樹", "竖": "豎",
    "数": "數", "帅": "帥", "双": "雙", "谁": "誰", "税": "稅", "顺": "順", "说": "說",
    "丝": "絲", "饲": "飼", "松": "鬆", "耸": "聳", "讼": "訟", "颂": "頌", "苏": "蘇",
    "诉": "訴", "肃": "肅", "虽": "雖", "随": "隨", "岁": "歲", "孙": "孫", "损": "損",
    "缩": "縮", "锁": "鎖", "台": "台", "态": "態", "摊": "攤", "滩": "灘", "坛": "壇",
    "谈": "談", "叹": "嘆", "汤": "湯", "烫": "燙", "涛": "濤", "讨": "討", "腾": "騰",
    "体": "體", "条": "條", "贴": "貼", "铁": "鐵", "厅": "廳", "听": "聽", "铜": "銅",
    "统": "統", "头": "頭", "图": "圖", "涂": "塗", "团": "團", "颓": "頹", "蜕": "蛻",
    "脱": "脫", "洼": "窪", "袜": "襪", "弯": "彎", "湾": "灣", "顽": "頑", "万": "萬",
    "网": "網", "为": "為", "围": "圍", "违": "違", "维": "維", "伪": "偽", "尾": "尾",
    "纬": "緯", "卫": "衛", "温": "溫", "纹": "紋", "闻": "聞", "稳": "穩", "问": "問",
    "乌": "烏", "呜": "嗚", "无": "無", "吴": "吳", "雾": "霧", "务": "務", "误": "誤",
    "牺": "犧", "习": "習", "袭": "襲", "戏": "戲", "细": "細", "虾": "蝦", "峡": "峽",
    "侠": "俠", "狭": "狹", "厦": "廈", "纤": "纖", "鲜": "鮮", "闲": "閒", "贤": "賢",
    "衔": "銜", "显": "顯", "险": "險", "现": "現", "献": "獻", "县": "縣", "线": "線",
    "宪": "憲", "乡": "鄉", "详": "詳", "响": "響", "项": "項", "萧": "蕭", "销": "銷",
    "晓": "曉", "啸": "嘯", "协": "協", "挟": "挾", "携": "攜", "写": "寫", "泻": "瀉",
    "泄": "洩", "谢": "謝", "锌": "鋅", "兴": "興", "凶": "兇", "汹": "洶", "锈": "鏽",
    "绣": "繡", "虚": "虛", "须": "須", "许": "許", "绪": "緒", "续": "續", "轩": "軒",
    "悬": "懸", "选": "選", "绚": "絢", "学": "學", "寻": "尋", "询": "詢", "训": "訓",
    "讯": "訊", "逊": "遜", "压": "壓", "鸦": "鴉", "鸭": "鴨", "哑": "啞", "亚": "亞",
    "烟": "煙", "严": "嚴", "盐": "鹽", "颜": "顏", "厌": "厭", "验": "驗", "焰": "焰",
    "艳": "豔", "扬": "揚", "阳": "陽", "杨": "楊", "养": "養", "样": "樣", "尧": "堯",
    "摇": "搖", "谣": "謠", "遥": "遙", "药": "藥", "钥": "鑰", "耀": "耀", "爷": "爺",
    "业": "業", "叶": "葉", "页": "頁", "医": "醫", "仪": "儀", "遗": "遺", "蚁": "蟻",
    "义": "義", "艺": "藝", "忆": "憶", "议": "議", "译": "譯", "异": "異", "阴": "陰",
    "银": "銀", "饮": "飲", "隐": "隱", "应": "應", "婴": "嬰", "鹰": "鷹", "迎": "迎",
    "营": "營", "赢": "贏", "拥": "擁", "佣": "傭", "踊": "踴", "咏": "詠", "涌": "湧",
    "优": "優", "忧": "憂", "犹": "猶", "邮": "郵", "游": "遊", "诱": "誘", "与": "與",
    "屿": "嶼", "语": "語", "狱": "獄", "誉": "譽", "预": "預", "御": "禦", "渊": "淵",
    "园": "園", "员": "員", "圆": "圓", "缘": "緣", "远": "遠", "愿": "願", "约": "約",
    "跃": "躍", "阅": "閱", "云": "雲", "匀": "勻", "陨": "隕", "运": "運", "蕴": "蘊",
    "韵": "韻", "杂": "雜", "灾": "災", "载": "載", "暂": "暫", "赞": "讚", "脏": "髒",
    "葬": "葬", "遭": "遭", "枣": "棗", "责": "責", "择": "擇", "则": "則", "泽": "澤",
    "赠": "贈", "轧": "軋", "闸": "閘", "诈": "詐", "斋": "齋", "债": "債", "毡": "氈",
    "斩": "斬", "盏": "盞", "崭": "嶄", "战": "戰", "栈": "棧", "绽": "綻", "张": "張",
    "涨": "漲", "账": "賬", "胀": "脹", "帐": "帳", "赵": "趙", "折": "折", "这": "這",
    "针": "針", "侦": "偵", "诊": "診", "镇": "鎮", "阵": "陣", "挣": "掙", "证": "證",
    "郑": "鄭", "织": "織", "职": "職", "执": "執", "只": "只", "纸": "紙", "挚": "摯",
    "掷": "擲", "质": "質", "滞": "滯", "致": "致", "制": "製", "钟": "鐘", "终": "終",
    "种": "種", "肿": "腫", "众": "眾", "昼": "晝", "朱": "朱", "诸": "諸", "猪": "豬",
    "烛": "燭", "属": "屬", "筑": "築", "贮": "貯", "铸": "鑄", "驻": "駐", "专": "專",
    "砖": "磚", "转": "轉", "赚": "賺", "桩": "樁", "庄": "莊", "装": "裝", "妆": "妝",
    "壮": "壯", "状": "狀", "准": "準", "浊": "濁", "兹": "茲", "资": "資", "踪": "蹤",
    "综": "綜", "总": "總", "纵": "縱", "邹": "鄒", "组": "組", "钻": "鑽", "醉": "醉",
}

_OPENCC_CONVERTER: Any = None
_OPENCC_CHECKED = False


def _to_traditional(text: str) -> str:
    """Convert Simplified Chinese text to Traditional Chinese using OpenCC if available, else fallback table."""
    global _OPENCC_CONVERTER, _OPENCC_CHECKED
    if not text:
        return ""
    if not _OPENCC_CHECKED:
        _OPENCC_CHECKED = True
        try:
            import opencc  # type: ignore

            _OPENCC_CONVERTER = opencc.OpenCC("s2t")
        except Exception:
            _OPENCC_CONVERTER = None

    if _OPENCC_CONVERTER is not None:
        try:
            return str(_OPENCC_CONVERTER.convert(text))
        except Exception:
            pass

    return "".join(_S2T_FALLBACK.get(ch, ch) for ch in text)


def _char_to_pinyin_set(ch: str) -> set[str]:
    """Return all toneless ASCII pinyin readings for a CJK character (supporting heteronyms)."""
    try:
        from pypinyin import Style, pinyin as py_fn  # type: ignore

        readings = py_fn(ch, style=Style.NORMAL, heteronym=True)
        out: set[str] = set()
        if readings and readings[0]:
            for r in readings[0]:
                norm = r.strip().lower().replace("ü", "v")
                if norm:
                    out.add(norm)
                    if "v" in norm:
                        out.add(norm.replace("v", "u"))
        if out:
            return out
    except Exception:
        pass
    return {ch.lower()}


def _pinyin_similarity(asr_py: str, cand_pinyins: set[str]) -> float:
    """Phonetic similarity in [0.0, 1.0] between an ASR pinyin token and a character's pinyin readings."""
    if not asr_py or not cand_pinyins:
        return 0.0
    p = asr_py.strip().lower().replace("ü", "v")
    if p in cand_pinyins:
        return 1.0
    best = 0.0
    for c in cand_pinyins:
        score = difflib.SequenceMatcher(None, p, c).ratio()
        if score > best:
            best = score
    return best


def _align_pinyin_tokens_to_chars(
    pinyin_tokens: Sequence[str],
    target_chars: Sequence[str],
    char_py_cache: dict[str, set[str]],
) -> list[str | None]:
    """Monotonically align `len(pinyin_tokens)` ASR pinyin tokens to `len(target_chars)` official chars.

    Returns a list of length `len(pinyin_tokens)` where each element is either a single official
    character (`str`) or `None` (surplus token -> should become melisma).
    Never assigns more than 1 character per token.
    """
    m = len(pinyin_tokens)
    n = len(target_chars)
    if m == 0:
        return []
    if n == 0:
        return [None] * m
    if m == n:
        return list(target_chars)

    # DP table: maximize total phonetic similarity for monotonic 1-to-1 matching
    # dp[i][j] = best score aligning pinyin_tokens[:i] with target_chars[:j]
    neg_inf = -1e9
    dp = [[neg_inf] * (n + 1) for _ in range(m + 1)]
    back: list[list[int]] = [[0] * (n + 1) for _ in range(m + 1)]
    # 0 = match (i-1, j-1), 1 = skip token i-1 (surplus -> melisma), 2 = skip char j-1
    dp[0][0] = 0.0
    for i in range(1, m + 1):
        dp[i][0] = dp[i - 1][0] - 0.15
        back[i][0] = 1
    for j in range(1, n + 1):
        dp[0][j] = dp[0][j - 1] - 0.50
        back[0][j] = 2

    for i in range(1, m + 1):
        py_tok = pinyin_tokens[i - 1]
        for j in range(1, n + 1):
            ch = target_chars[j - 1]
            sim = _pinyin_similarity(py_tok, char_py_cache[ch])
            # Match (i-1, j-1)
            best_val = dp[i - 1][j - 1] + sim
            best_op = 0
            # Skip pinyin token (treat as melisma)
            skip_tok = dp[i - 1][j] - 0.15
            if skip_tok > best_val:
                best_val = skip_tok
                best_op = 1
            # Skip official char (penalized more strongly so we prefer placing all chars when m >= n)
            skip_ch = dp[i][j - 1] - 0.50
            if skip_ch > best_val:
                best_val = skip_ch
                best_op = 2
            dp[i][j] = best_val
            back[i][j] = best_op

    result: list[str | None] = [None] * m
    i, j = m, n
    while i > 0 or j > 0:
        op = back[i][j]
        if op == 0 and i > 0 and j > 0:
            result[i - 1] = target_chars[j - 1]
            i -= 1
            j -= 1
        elif op == 1 and i > 0:
            result[i - 1] = None
            i -= 1
        elif j > 0:
            j -= 1
        else:
            break
    return result


@dataclass
class AlignedVocalNote:
    """A single vocal note with onset/offset in seconds, integer MIDI pitch, and 0..1 lyric char."""

    start: float
    end: float
    midi: int
    lyric: str = ""
    is_melisma: bool = False


@dataclass
class _AsrLogChunk:
    name: str
    matched_segment: list[str]
    fa_pinyin: list[str]
    ignored: bool = False
    asr_output: list[str] = field(default_factory=list)


def _pick_field(row: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    lowered = {k.strip().lower(): v for k, v in row.items() if k is not None}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    return None


def _is_float(val: str) -> bool:
    try:
        x = float(val)
        return math.isfinite(x)
    except (ValueError, TypeError):
        return False


def load_vocal2midi_csv(
    csv_path: Path,
    *,
    min_duration_sec: float = 0.04,
) -> list[AlignedVocalNote]:
    """Load Vocal2Midi CSV (`onset,offset,pitch,lyric`) into a sorted list of AlignedVocalNote.

    Handles:
      - Flexible column naming (onset/start, offset/end, pitch/midi/note, lyric/lyrics/text/char)
      - Headerless 4-column CSV fallback
      - Float pitch rounding (`round(float(pitch))`) and valid MIDI range filtering (1..127)
      - Short/invalid note filtering (`end - start < min_duration_sec` or `end <= start`)
      - Melisma markers (`lyric == "-"` or `"+"` -> `is_melisma=True, lyric=""`)
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Vocal2Midi CSV not found: {path}")

    raw_text = path.read_text(encoding="utf-8-sig")
    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return []

    first_cols = next(csv.reader([lines[0]]))
    has_header = not (len(first_cols) >= 3 and _is_float(first_cols[0]) and _is_float(first_cols[1]))

    rows: list[tuple[str | None, str | None, str | None, str]] = []
    if has_header:
        reader = csv.DictReader(lines)
        for row in reader:
            s_val = _pick_field(row, ("onset", "start", "start_time", "start_sec", "t_start"))
            e_val = _pick_field(row, ("offset", "end", "end_time", "end_sec", "t_end"))
            p_val = _pick_field(row, ("pitch", "midi", "midi_pitch", "note", "note_midi"))
            l_val = _pick_field(row, ("lyric", "lyrics", "text", "char", "word", "syllable")) or ""
            rows.append((s_val, e_val, p_val, l_val))
    else:
        for cols in csv.reader(lines):
            if len(cols) < 3:
                continue
            s_val = cols[0]
            e_val = cols[1]
            p_val = cols[2]
            l_val = cols[3] if len(cols) >= 4 else ""
            rows.append((s_val, e_val, p_val, l_val))

    notes: list[AlignedVocalNote] = []
    for s_val, e_val, p_val, l_val in rows:
        if s_val is None or e_val is None or p_val is None:
            continue
        if not (_is_float(s_val) and _is_float(e_val) and _is_float(p_val)):
            continue
        start = float(s_val)
        end = float(e_val)
        if start < 0.0 or end <= start or (end - start) < min_duration_sec:
            continue
        midi = int(round(float(p_val)))
        if midi < 1 or midi > 127:
            continue

        raw_lyric = str(l_val or "").strip()
        if raw_lyric in {"-", "+", "—", "_"} or raw_lyric.startswith("-"):
            notes.append(AlignedVocalNote(start=start, end=end, midi=midi, lyric="", is_melisma=True))
        else:
            notes.append(AlignedVocalNote(start=start, end=end, midi=midi, lyric=raw_lyric, is_melisma=False))

    notes.sort(key=lambda n: (n.start, n.end))
    return notes


def _parse_asr_match_log_chunks(asr_match_log_path: Path | None) -> tuple[list[_AsrLogChunk], int]:
    """Parse Vocal2Midi `asr_match_log.txt` into ordered chunks and count ignored slices."""
    if asr_match_log_path is None or not Path(asr_match_log_path).is_file():
        return [], 0

    text = Path(asr_match_log_path).read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return [], 0

    # JSON fallback (used in synthetic/custom logs)
    if text.startswith("{") or text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                for key in ("ignored_slices", "ignored", "unmatched", "skipped_slices"):
                    val = parsed.get(key)
                    if isinstance(val, int):
                        return [], val
                    if isinstance(val, list):
                        return [], len(val)
            elif isinstance(parsed, list):
                cnt = sum(
                    1
                    for item in parsed
                    if isinstance(item, dict)
                    and str(item.get("status", item.get("matched", ""))).lower()
                    in {"ignored", "unmatched", "false", "skip"}
                )
                return [], cnt
        except Exception:
            pass

    # Standard Vocal2Midi `[chunk_N]` log format
    headers = re.findall(r"(?m)^\[(chunk_\d+)\]\s*$", text)
    if headers:
        bodies = re.split(r"(?m)^\[chunk_\d+\]\s*$", text)[1:]
        chunks: list[_AsrLogChunk] = []
        ignored_count = 0
        for hdr, body in zip(headers, bodies):
            asr_m = re.search(r"(?m)^ASR Output:\s*(.+)$", body)
            seg_m = re.search(r"(?m)^Matched Lyric Segment:\s*(.+)$", body)
            fa_m = re.search(r"(?m)^FA Pinyin \(\.lab\):\s*(.+)$", body)
            final_m = re.search(r"(?m)^Final Assigned Lyrics:\s*(.+)$", body)
            status_m = re.search(r"(?m)^Status:\s*(.+)$", body)

            asr_raw = asr_m.group(1).strip() if asr_m else ""
            asr_tokens = (
                [tok.lower() for tok in asr_raw.split() if tok.strip()]
                if asr_raw and not asr_raw.startswith("[")
                else []
            )
            seg_chars = _CJK_RE.findall(_to_traditional(seg_m.group(1))) if seg_m else []
            fa_raw = (fa_m.group(1) if fa_m else (final_m.group(1) if final_m else "")).strip()
            fa_tokens = [tok.lower() for tok in fa_raw.split() if tok.strip()]

            is_ignored = bool(status_m and "ignore" in status_m.group(1).lower()) or (not fa_tokens)
            if is_ignored:
                ignored_count += 1
            chunks.append(
                _AsrLogChunk(
                    name=hdr,
                    matched_segment=seg_chars,
                    fa_pinyin=fa_tokens,
                    ignored=is_ignored,
                    asr_output=asr_tokens,
                )
            )
        return chunks, ignored_count

    # Generic line-based fallback
    ignored = sum(
        1
        for ln in text.splitlines()
        if any(tok in ln.lower() for tok in ("ignore", "unmatch", "skip", "drop", "miss"))
    )
    return [], ignored


def _is_pinyin_mode(notes: Sequence[AlignedVocalNote]) -> bool:
    """Detect whether non-melisma note lyrics are ASCII pinyin tokens (Vocal2Midi PinyinASR)."""
    non_empty = [n.lyric.strip() for n in notes if not n.is_melisma and n.lyric.strip()]
    if not non_empty:
        return False
    ascii_cnt = sum(1 for tok in non_empty if _ASCII_PINYIN_RE.fullmatch(tok))
    cjk_cnt = sum(1 for tok in non_empty if _CJK_RE.search(tok))
    return ascii_cnt > 0 and ascii_cnt >= cjk_cnt


def _find_segment_in_official(
    seg_str: str,
    official_stream: str,
    cursor_hint: int,
) -> tuple[int, int] | None:
    """Locate `seg_str` in `official_stream`, preferring the occurrence nearest/after `cursor_hint`."""
    if not seg_str or not official_stream:
        return None
    # Exact match starting from cursor_hint, then wrap around from 0
    pos = official_stream.find(seg_str, max(0, cursor_hint - 2))
    if pos != -1:
        return pos, pos + len(seg_str)
    pos = official_stream.find(seg_str)
    if pos != -1:
        return pos, pos + len(seg_str)
    # Fuzzy fallback (e.g. if Vocal2Midi dropped 1 char in a long matched segment like '直存在')
    best_pos = -1
    best_ratio = 0.0
    win = len(seg_str)
    for start in range(0, max(1, len(official_stream) - win + 1)):
        cand = official_stream[start : start + win]
        r = difflib.SequenceMatcher(None, seg_str, cand).ratio()
        if start >= cursor_hint - 2:
            r += 0.03
        if r > best_ratio:
            best_ratio = r
            best_pos = start
    if best_pos != -1 and best_ratio >= 0.70:
        return best_pos, min(len(official_stream), best_pos + win)
    return None


def _best_official_substring_by_pinyin(
    pinyin_tokens: Sequence[str],
    official_chars: Sequence[str],
    char_py_cache: dict[str, set[str]],
    *,
    cursor_hint: int = 0,
) -> list[str]:
    """Find the highest phonetic-similarity contiguous substring in `official_chars` for `pinyin_tokens`."""
    k = len(pinyin_tokens)
    n_off = len(official_chars)
    if k == 0 or n_off == 0:
        return []

    best_score = -1.0
    best_span = (0, min(k, n_off))
    min_len = max(1, k - 2)
    max_len = min(n_off, k + 1)

    for win_len in range(min_len, max_len + 1):
        for start in range(0, n_off - win_len + 1):
            cand_chars = official_chars[start : start + win_len]
            aligned = _align_pinyin_tokens_to_chars(pinyin_tokens, cand_chars, char_py_cache)
            sim_sum = 0.0
            matched_cnt = 0
            for tok, ch in zip(pinyin_tokens, aligned):
                if ch is not None:
                    sim_sum += _pinyin_similarity(tok, char_py_cache[ch])
                    matched_cnt += 1
            # Normalize by max(k, win_len) so exact-length high-similarity spans win
            avg_score = sim_sum / max(k, win_len)
            # Slight locality bonus if right after cursor_hint
            if 0 <= (start - cursor_hint) <= 4:
                avg_score += 0.08
            if avg_score > best_score:
                best_score = avg_score
                best_span = (start, start + win_len)

    return list(official_chars[best_span[0] : best_span[1]])


def _seq_pinyin_similarity(
    pinyin_tokens: Sequence[str],
    cand_chars: Sequence[str],
    char_py_cache: dict[str, set[str]],
) -> float:
    """Average phonetic similarity in [0.0, 1.0] between a pinyin sequence and official chars."""
    if not pinyin_tokens or not cand_chars:
        return 0.0
    aligned = _align_pinyin_tokens_to_chars(pinyin_tokens, cand_chars, char_py_cache)
    total = 0.0
    for tok, ch in zip(pinyin_tokens, aligned):
        if ch is not None and ch in char_py_cache:
            total += _pinyin_similarity(tok, char_py_cache[ch])
    return total / max(len(pinyin_tokens), len(cand_chars))


def _fix_outro_adlib_wraparound(
    *,
    clean_seg: list[str],
    chunk: _AsrLogChunk,
    chunk_pinyins: Sequence[str],
    chunk_idx: int,
    active_chunks: Sequence[_AsrLogChunk],
    chunk_official_spans: Sequence[tuple[int, int] | None],
    official_lines: Sequence[str],
    official_chars: Sequence[str],
    official_stream: str,
    char_py_cache: dict[str, set[str]],
    prev_target_chars: Sequence[str],
) -> list[str]:
    """Prevent final-chunk outro ad-libs from wrapping around to the start of the song (e.g. '如果人').

    Handles both:
      1. Standalone short final chunk (`len <= 6`) whose `Matched Lyric Segment` jumps back near
         index `< 10` of `official_stream` despite poor phonetic similarity vs the outro tail.
      2. Outro ad-lib (`1..6` chars) appended at the end of the final chunk right after the end
         of the song's final official line (e.g. `我的愛散了卻還在等著再回來` + `如果人` when ASR
         actually heard `xiang hui lai` -> should resolve to `再回來`).
    """
    if chunk_idx != len(active_chunks) - 1 or not clean_seg or not official_chars:
        return clean_seg

    # Case 1: Standalone short final chunk jumping back near index < 10 at the start of official lyrics
    # (or unmatched cross-segment stitch like "如果人" where prefix "如果" sits at index < 10)
    if len(active_chunks) >= 2 and len(chunk_pinyins) <= 6 and len(clean_seg) <= 6:
        span = chunk_official_spans[chunk_idx]
        if span is None:
            span = _find_segment_in_official("".join(clean_seg), official_stream, 0)
        prev_span = next(
            (s for s in reversed(chunk_official_spans[:chunk_idx]) if s is not None),
            None,
        )
        prefix2_pos = official_stream.find("".join(clean_seg[:2])) if len(clean_seg) >= 2 else -1
        jumps_to_start = (
            (span is not None and span[0] < 10 and (prev_span is None or prev_span[1] > span[1]))
            or (span is None and (0 <= prefix2_pos < 10 or len(clean_seg) <= 4))
        )
        if jumps_to_start:
            heard = (
                list(chunk.asr_output)
                if chunk.asr_output and abs(len(chunk.asr_output) - len(chunk_pinyins)) <= 2
                else list(chunk_pinyins)
            )
            k = min(len(heard), len(official_chars))
            if k > 0:
                candidates: list[list[str]] = [list(official_chars[-k:])]
                if len(prev_target_chars) >= k:
                    prev_tail = list(prev_target_chars[-k:])
                    if prev_tail not in candidates:
                        candidates.append(prev_tail)
                if official_lines and len(official_lines[-1]) >= k:
                    line_tail = list(official_lines[-1][-k:])
                    if line_tail not in candidates:
                        candidates.append(line_tail)

                best_tail = max(
                    candidates,
                    key=lambda c: _seq_pinyin_similarity(heard, c, char_py_cache),
                )
                sim_orig = _seq_pinyin_similarity(heard, clean_seg, char_py_cache)
                sim_tail = _seq_pinyin_similarity(heard, best_tail, char_py_cache)
                if sim_tail > sim_orig and (sim_orig < 0.35 or (sim_tail - sim_orig) >= 0.15):
                    return best_tail

    # Case 2: Outro ad-lib (1..6 chars) appended after reaching the end of the final official line
    if len(clean_seg) >= 5 and len(official_chars) >= 4:
        last_line = official_lines[-1] if official_lines else ""
        max_tail = min(6, len(clean_seg) - 4)
        for tail_len in range(1, max_tail + 1):
            split_pos = len(clean_seg) - tail_len
            prefix_str = "".join(clean_seg[:split_pos])
            reaches_song_end = official_stream.endswith(prefix_str) or (
                len(last_line) >= 4 and prefix_str.endswith(last_line)
            )
            if not reaches_song_end:
                continue

            tail_chars = clean_seg[split_pos:]
            if chunk.asr_output and len(chunk.asr_output) >= tail_len and abs(len(chunk.asr_output) - len(clean_seg)) <= 2:
                heard_tail = list(chunk.asr_output[-tail_len:])
            elif len(chunk_pinyins) >= tail_len:
                heard_tail = list(chunk_pinyins[-tail_len:])
            else:
                continue

            candidates = []
            if split_pos >= tail_len:
                candidates.append(list(clean_seg[split_pos - tail_len : split_pos]))
            if len(official_chars) >= tail_len:
                off_tail = list(official_chars[-tail_len:])
                if off_tail not in candidates:
                    candidates.append(off_tail)
            if not candidates:
                continue

            best_tail = max(
                candidates,
                key=lambda c: _seq_pinyin_similarity(heard_tail, c, char_py_cache),
            )
            sim_orig = _seq_pinyin_similarity(heard_tail, tail_chars, char_py_cache)
            sim_tail = _seq_pinyin_similarity(heard_tail, best_tail, char_py_cache)
            if sim_tail > sim_orig and (sim_orig < 0.35 or (sim_tail - sim_orig) >= 0.15):
                return list(clean_seg[:split_pos]) + best_tail

    return clean_seg


def _expand_slots_to_fit(
    reconciled: list[AlignedVocalNote],
    slot_indices: list[int],
    target_len: int,
    lo_bound: int,
    hi_bound: int,
    *,
    future_slices: Sequence[list[int]] | None = None,
) -> list[int]:
    """Ensure `slot_indices` has at least `target_len` independent 1-char note slots.

    Strategy (preserves `max_chars_per_note == 1`, never stuffs 2 chars onto 1 note):
      1. Promote `is_melisma=True` notes inside `[lo_bound, hi_bound)` (longest first).
      2. If still short, split the longest note in `slot_indices` at its temporal midpoint
         `[start, mid]` & `[mid, end]` (same MIDI pitch), shifting subsequent indices by +1.
    """
    slots = sorted(slot_indices)
    if not slots or len(slots) >= target_len:
        return slots

    # Step 1: Promote melisma notes inside [lo_bound, hi_bound) longest-first
    slot_set = set(slots)
    mel_cands = [
        i
        for i in range(max(0, lo_bound), min(len(reconciled), hi_bound))
        if i not in slot_set and reconciled[i].is_melisma
    ]
    if mel_cands:
        deficit = target_len - len(slots)
        mel_cands.sort(key=lambda i: (reconciled[i].end - reconciled[i].start), reverse=True)
        for mi in mel_cands[:deficit]:
            reconciled[mi].is_melisma = False
            slots.append(mi)
        slots.sort()

    # Step 2: Split the longest note in `slots` at its midpoint until len(slots) == target_len
    while len(slots) < target_len:
        split_idx = max(slots, key=lambda i: (reconciled[i].end - reconciled[i].start))
        orig = reconciled[split_idx]
        mid = (orig.start + orig.end) / 2.0
        right_note = AlignedVocalNote(
            start=mid,
            end=orig.end,
            midi=orig.midi,
            lyric="",
            is_melisma=False,
        )
        orig.end = mid
        reconciled.insert(split_idx + 1, right_note)

        # Shift indices > split_idx in slots and any caller-held future chunk slices
        slots = [i + 1 if i > split_idx else i for i in slots]
        slots.append(split_idx + 1)
        slots.sort()
        if future_slices is not None:
            for sl in future_slices:
                for k, ni in enumerate(sl):
                    if ni > split_idx:
                        sl[k] = ni + 1

    return slots


def _repair_missing_official_lines(
    reconciled: list[AlignedVocalNote],
    official_lines: Sequence[str],
    official_set: set[str],
) -> None:
    """Repair any missing official lines while keeping 1-to-1 note alignment (`max_chars_per_note == 1`).

    Pass 1 (Partial-match repair): for each missing line that has a strong partial match (`>= 0.45`)
      in the emitted stream (e.g. 1-2 dropped chars inside a line), locate the exact span,
      promote melisma notes or split the longest note at midpoint if `M < N`, and restore the
      exact official line without disturbing neighboring lines.
    Pass 2 (Anchor-bounded gap repair): for any still-missing line(s) completely skipped by ASR,
      locate the nearest intact official lines before and after them, and map the missing line(s)
      onto the notes (or time gap) strictly between those two anchors.
    """
    if not reconciled or not official_lines:
        return

    def _get_lyrical() -> tuple[list[int], str]:
        idxs = [i for i, n in enumerate(reconciled) if not n.is_melisma and n.lyric]
        return idxs, "".join(reconciled[i].lyric for i in idxs)

    # Pass 1: Partial-match repair (handles 1..few missing/substituted chars within a sung line)
    for ml in official_lines:
        lyr_idxs, emitted = _get_lyrical()
        if not ml or ml in emitted or not lyr_idxs:
            continue

        target_len = len(ml)
        min_w = max(1, target_len - 4)
        max_w = min(len(lyr_idxs), target_len + 2)
        best_ratio = 0.0
        best_span: tuple[int, int] | None = None

        for w in range(min_w, max_w + 1):
            for s in range(0, len(lyr_idxs) - w + 1):
                sub = emitted[s : s + w]
                r = difflib.SequenceMatcher(None, sub, ml, autojunk=False).ratio()
                # Tie-break toward closer length to target_len
                adj = r - 0.005 * abs(w - target_len)
                if adj > best_ratio:
                    best_ratio = adj
                    best_span = (s, s + w)

        if best_span is None or best_ratio < 0.45:
            continue

        s_pos, e_pos = best_span
        sub_str = emitted[s_pos:e_pos]
        sm = difflib.SequenceMatcher(None, sub_str, ml, autojunk=False)
        blocks = [b for b in sm.get_matching_blocks() if b.size > 0]
        if not blocks:
            continue

        # Trim any unmatched prefix/suffix in sub_str that lies outside ml's matched span
        first_b = blocks[0]
        last_b = blocks[-1]
        trim_a_start = max(0, first_b.a - first_b.b)
        trim_a_end = min(len(sub_str), (last_b.a + last_b.size) + (target_len - (last_b.b + last_b.size)))
        span_start = s_pos + trim_a_start
        span_end = s_pos + trim_a_end
        if span_end <= span_start:
            continue

        span_note_idxs = lyr_idxs[span_start:span_end]
        lo_bound = span_note_idxs[0]
        hi_bound = lyr_idxs[span_end] if span_end < len(lyr_idxs) else len(reconciled)

        if len(span_note_idxs) < target_len:
            slots = _expand_slots_to_fit(
                reconciled,
                span_note_idxs,
                target_len,
                lo_bound,
                hi_bound,
            )
            for ni, ch in zip(slots, ml):
                reconciled[ni].lyric = ch
                reconciled[ni].is_melisma = False
        elif len(span_note_idxs) == target_len:
            for ni, ch in zip(span_note_idxs, ml):
                reconciled[ni].lyric = ch
                reconciled[ni].is_melisma = False
        else:
            # More notes than chars in span: pick longest `target_len` notes, others -> melisma
            ranked = sorted(
                span_note_idxs,
                key=lambda i: (reconciled[i].end - reconciled[i].start),
                reverse=True,
            )
            chosen = sorted(ranked[:target_len])
            chosen_set = set(chosen)
            for ni in span_note_idxs:
                if ni not in chosen_set:
                    reconciled[ni].lyric = ""
                    reconciled[ni].is_melisma = True
            for ni, ch in zip(chosen, ml):
                reconciled[ni].lyric = ch
                reconciled[ni].is_melisma = False

    # Pass 2: Anchor-bounded gap repair for any completely skipped official line(s)
    n_lines = len(official_lines)
    line_i = 0
    while line_i < n_lines:
        lyr_idxs, emitted = _get_lyrical()
        if official_lines[line_i] in emitted:
            line_i += 1
            continue

        # Group consecutive still-missing official lines
        g_start = line_i
        g_end = line_i + 1
        while g_end < n_lines and official_lines[g_end] not in emitted:
            g_end += 1

        needed_chars = [ch for ln in official_lines[g_start:g_end] for ch in ln if ch in official_set]
        if not needed_chars:
            line_i = g_end
            continue

        # Locate preceding anchor line end and following anchor line start in `emitted`
        prev_em_end = 0
        for p in range(g_start - 1, -1, -1):
            pos = emitted.find(official_lines[p])
            if pos != -1:
                prev_em_end = pos + len(official_lines[p])
                break

        next_em_start = len(emitted)
        for q in range(g_end, n_lines):
            pos = emitted.find(official_lines[q], prev_em_end)
            if pos != -1:
                next_em_start = pos
                break

        lo_note = (lyr_idxs[prev_em_end - 1] + 1) if prev_em_end > 0 and prev_em_end <= len(lyr_idxs) else 0
        hi_note = lyr_idxs[next_em_start] if next_em_start < len(lyr_idxs) else len(reconciled)
        gap_notes = list(range(lo_note, hi_note))

        if gap_notes:
            if len(gap_notes) < len(needed_chars):
                slots = _expand_slots_to_fit(
                    reconciled,
                    gap_notes,
                    len(needed_chars),
                    lo_note,
                    hi_note,
                )
            elif len(gap_notes) > len(needed_chars):
                ranked = sorted(
                    gap_notes,
                    key=lambda i: (reconciled[i].end - reconciled[i].start),
                    reverse=True,
                )
                slots = sorted(ranked[: len(needed_chars)])
                slot_set = set(slots)
                for ni in gap_notes:
                    if ni not in slot_set:
                        reconciled[ni].lyric = ""
                        reconciled[ni].is_melisma = True
            else:
                slots = gap_notes

            for ni, ch in zip(slots, needed_chars):
                reconciled[ni].lyric = ch
                reconciled[ni].is_melisma = False
        else:
            # Zero notes in gap: synthesize evenly-spaced 1-char notes in time gap (or split anchor)
            t0 = reconciled[lo_note - 1].end if lo_note > 0 else 0.0
            t1 = reconciled[hi_note].start if hi_note < len(reconciled) else (t0 + 0.25 * len(needed_chars))
            ref_midi = (
                reconciled[lo_note - 1].midi
                if lo_note > 0
                else (reconciled[hi_note].midi if hi_note < len(reconciled) else 60)
            )
            if t1 - t0 >= 0.22 * len(needed_chars):
                step = (t1 - t0) / len(needed_chars)
                synth = [
                    AlignedVocalNote(
                        start=t0 + k * step,
                        end=t0 + (k + 1) * step,
                        midi=ref_midi,
                        lyric=ch,
                        is_melisma=False,
                    )
                    for k, ch in enumerate(needed_chars)
                ]
                reconciled[lo_note:lo_note] = synth
            elif lo_note > 0 and len(needed_chars) <= 3 and (reconciled[lo_note - 1].end - reconciled[lo_note - 1].start) >= 0.35 * (1 + len(needed_chars)):
                anchor = lo_note - 1
                anchor_ch = reconciled[anchor].lyric
                slots = _expand_slots_to_fit(
                    reconciled,
                    [anchor],
                    1 + len(needed_chars),
                    anchor,
                    anchor + 1,
                )
                reconciled[slots[0]].lyric = anchor_ch
                reconciled[slots[0]].is_melisma = False
                for ni, ch in zip(slots[1:], needed_chars):
                    reconciled[ni].lyric = ch
                    reconciled[ni].is_melisma = False
            else:
                # Audio skipped this entire section with no time gap at `lo_note`:
                # append at safe 0.28s/note spacing after the last note so no 16th-note slots collide
                tail_t = (reconciled[-1].end + 0.30) if reconciled else 0.0
                step = 0.28
                synth = [
                    AlignedVocalNote(
                        start=tail_t + k * step,
                        end=tail_t + (k + 1) * step,
                        midi=ref_midi,
                        lyric=ch,
                        is_melisma=False,
                    )
                    for k, ch in enumerate(needed_chars)
                ]
                reconciled.extend(synth)

        line_i = g_end


def _reconcile_pinyin_notes(
    reconciled: list[AlignedVocalNote],
    official_lines: list[str],
    official_chars: list[str],
    log_chunks: list[_AsrLogChunk],
    ignored_slices: int,
) -> tuple[list[AlignedVocalNote], dict[str, Any]]:
    """Reconcile Vocal2Midi toneless-pinyin notes into 100% official Traditional Chinese characters."""
    official_stream = "".join(official_chars)
    official_set = set(official_chars)
    char_py_cache: dict[str, set[str]] = {ch: _char_to_pinyin_set(ch) for ch in official_set}

    lyrical_indices: list[int] = [i for i, n in enumerate(reconciled) if not n.is_melisma]
    csv_pinyins: list[str] = [reconciled[i].lyric.strip().lower() for i in lyrical_indices]

    # Clear melisma lyrics explicitly
    for n in reconciled:
        if n.is_melisma:
            n.lyric = ""

    active_chunks = [c for c in log_chunks if not c.ignored and c.fa_pinyin]

    if active_chunks:
        # Map each active chunk's `fa_pinyin` slice to the exact indices in `lyrical_indices`
        all_fa: list[str] = []
        chunk_fa_ranges: list[tuple[int, int]] = []
        for ch in active_chunks:
            s = len(all_fa)
            all_fa.extend(ch.fa_pinyin)
            chunk_fa_ranges.append((s, len(all_fa)))

        if csv_pinyins == all_fa:
            chunk_note_slices: list[list[int]] = [
                lyrical_indices[s:e] for (s, e) in chunk_fa_ranges
            ]
        else:
            # Align `csv_pinyins` onto `all_fa` monotonically (handles filtered <0.04s micro-notes)
            sm = difflib.SequenceMatcher(None, csv_pinyins, all_fa, autojunk=False)
            fa_to_csv_idx: dict[int, int] = {}
            for blk in sm.get_matching_blocks():
                for offset in range(blk.size):
                    fa_to_csv_idx[blk.b + offset] = lyrical_indices[blk.a + offset]
            chunk_note_slices = []
            for s, e in chunk_fa_ranges:
                idxs = [fa_to_csv_idx[pos] for pos in range(s, e) if pos in fa_to_csv_idx]
                chunk_note_slices.append(idxs)

        # First pass: resolve official_stream spans for all chunks that HAVE `Matched Lyric Segment`
        chunk_official_spans: list[tuple[int, int] | None] = [None] * len(active_chunks)
        cursor_hint = 0
        for idx, ch in enumerate(active_chunks):
            clean_seg = [c for c in ch.matched_segment if c in official_set]
            if clean_seg:
                span = _find_segment_in_official("".join(clean_seg), official_stream, cursor_hint)
                chunk_official_spans[idx] = span
                if span is not None:
                    cursor_hint = span[1]

        # Second pass: assign 100% official Traditional Chinese chars per chunk
        prev_target_chars: list[str] = []
        for idx, ch in enumerate(active_chunks):
            note_idxs = chunk_note_slices[idx]
            if not note_idxs:
                continue
            chunk_pinyins = [reconciled[ni].lyric.strip().lower() for ni in note_idxs]

            clean_seg = [c for c in ch.matched_segment if c in official_set]
            if clean_seg:
                target_chars = _fix_outro_adlib_wraparound(
                    clean_seg=clean_seg,
                    chunk=ch,
                    chunk_pinyins=chunk_pinyins,
                    chunk_idx=idx,
                    active_chunks=active_chunks,
                    chunk_official_spans=chunk_official_spans,
                    official_lines=official_lines,
                    official_chars=official_chars,
                    official_stream=official_stream,
                    char_py_cache=char_py_cache,
                    prev_target_chars=prev_target_chars,
                )
            else:
                # Fallback pinyin-only chunk (e.g. chunk_11, chunk_19):
                # 1. Try exact context bridge between previous and next matched chunks in official_stream
                prev_end = chunk_official_spans[idx - 1][1] if idx > 0 and chunk_official_spans[idx - 1] else None
                next_start = (
                    chunk_official_spans[idx + 1][0]
                    if idx + 1 < len(active_chunks) and chunk_official_spans[idx + 1]
                    else None
                )
                bridge_chars: list[str] = []
                if prev_end is not None and next_start is not None:
                    bridge_len = next_start - prev_end
                    if 0 < bridge_len <= len(chunk_pinyins) + 3:
                        cand_bridge = official_chars[prev_end:next_start]
                        aligned_test = _align_pinyin_tokens_to_chars(chunk_pinyins, cand_bridge, char_py_cache)
                        sims = [
                            _pinyin_similarity(tok, char_py_cache[c])
                            for tok, c in zip(chunk_pinyins, aligned_test)
                            if c is not None
                        ]
                        if sims and (sum(sims) / len(sims)) >= 0.30:
                            bridge_chars = cand_bridge

                if bridge_chars:
                    target_chars = bridge_chars
                else:
                    # 2. Sliding-window phonetic search across official lyrics
                    hint = prev_end if prev_end is not None else 0
                    target_chars = _best_official_substring_by_pinyin(
                        chunk_pinyins,
                        official_chars,
                        char_py_cache,
                        cursor_hint=hint,
                    )

            prev_target_chars = list(target_chars)
            if target_chars and len(note_idxs) < len(target_chars):
                lo_b = note_idxs[0]
                next_slices = chunk_note_slices[idx + 1 :]
                hi_b = next((sl[0] for sl in next_slices if sl), len(reconciled))
                note_idxs = _expand_slots_to_fit(
                    reconciled,
                    note_idxs,
                    len(target_chars),
                    lo_b,
                    hi_b,
                    future_slices=next_slices,
                )
                chunk_note_slices[idx] = note_idxs
                chunk_pinyins = [reconciled[ni].lyric.strip().lower() for ni in note_idxs]

            aligned_chars = _align_pinyin_tokens_to_chars(chunk_pinyins, target_chars, char_py_cache)
            for ni, ch_out in zip(note_idxs, aligned_chars):
                if ch_out is not None and ch_out in official_set:
                    reconciled[ni].lyric = ch_out
                    reconciled[ni].is_melisma = False
                else:
                    # Surplus ASR syllable (e.g. vowel tail split) -> slurred melisma note
                    reconciled[ni].lyric = ""
                    reconciled[ni].is_melisma = True
    else:
        # Pure Pinyin CSV without asr_match_log.txt: group lyrical notes into musical phrases
        if lyrical_indices:
            phrases: list[list[int]] = [[lyrical_indices[0]]]
            for prev_i, cur_i in zip(lyrical_indices, lyrical_indices[1:]):
                if (reconciled[cur_i].start - reconciled[prev_i].end) > 0.45:
                    phrases.append([cur_i])
                else:
                    phrases[-1].append(cur_i)

            cursor_hint = 0
            for phrase_idxs in phrases:
                p_pinyins = [reconciled[ni].lyric.strip().lower() for ni in phrase_idxs]
                target_chars = _best_official_substring_by_pinyin(
                    p_pinyins,
                    official_chars,
                    char_py_cache,
                    cursor_hint=cursor_hint,
                )
                span = _find_segment_in_official("".join(target_chars), official_stream, cursor_hint)
                if span is not None:
                    cursor_hint = span[1]
                aligned_chars = _align_pinyin_tokens_to_chars(p_pinyins, target_chars, char_py_cache)
                for ni, ch_out in zip(phrase_idxs, aligned_chars):
                    if ch_out is not None and ch_out in official_set:
                        reconciled[ni].lyric = ch_out
                        reconciled[ni].is_melisma = False
                    else:
                        reconciled[ni].lyric = ""
                        reconciled[ni].is_melisma = True

    # Repair any remaining missing official lines (1-to-1 melisma promotion or midpoint note split)
    _repair_missing_official_lines(reconciled, official_lines, official_set)

    # Final safety pass: 100% official Traditional Chinese purity & max 1 char/note
    for n in reconciled:
        if n.is_melisma:
            n.lyric = ""
        else:
            if len(n.lyric) > 1:
                n.lyric = n.lyric[0]
            if not n.lyric or n.lyric not in official_set:
                n.lyric = ""
                n.is_melisma = True

    emitted_stream = "".join(n.lyric for n in reconciled if not n.is_melisma and n.lyric)
    missing_lines = [ln for ln in official_lines if ln not in emitted_stream]
    missing_official_chars = [ch for ln in missing_lines for ch in ln]

    lyrical_count = sum(1 for n in reconciled if not n.is_melisma and n.lyric)
    melisma_count = sum(1 for n in reconciled if n.is_melisma)
    max_chars_per_note = max((len(n.lyric) for n in reconciled), default=0)

    stats = {
        "mode": "pinyin_chunk_guided" if active_chunks else "pinyin_phonetic_dp",
        "official_char_count": len(official_chars),
        "vocal_note_count": len(reconciled),
        "lyrical_note_count": lyrical_count,
        "effective_sung_chars": lyrical_count,
        "notes_per_sung_char": round(len(reconciled) / max(1, lyrical_count), 3),
        "melisma_note_count": melisma_count,
        "matched_chars": lyrical_count,
        "missing_official_chars": missing_official_chars,
        "missing_official_lines": missing_lines,
        "ignored_slices_from_log": ignored_slices,
        "max_chars_per_note": max_chars_per_note,
    }
    return reconciled, stats


def reconcile_official_traditional_lyrics(
    notes: list[AlignedVocalNote],
    official_raw_text: str,
    asr_match_log_path: Path | None = None,
) -> tuple[list[AlignedVocalNote], dict[str, Any]]:
    """Reconcile Vocal2Midi note lyrics 1-to-1 against official Traditional Chinese lyrics.

    Automatically detects whether `notes` carry ASCII pinyin (Vocal2Midi PinyinASR) or
    Chinese characters (Hanzi), and enforces these strict invariants in both modes:
      1. Every non-melisma emitted character comes 100% from `extract_official_lyric_lines(official_raw_text)`.
      2. Every note carries at most ONE Chinese character (`max_chars_per_note <= 1`) — never
         stuffing double characters or dumping trailing lyrics onto the final note.
      3. Preserves `-` / `+` melisma notes as `is_melisma=True, lyric=""` for `jianpu-ly` slur `( ... )` rendering.
    """
    official_lines = extract_official_lyric_lines(official_raw_text)
    official_chars: list[str] = [ch for ln in official_lines for ch in ln]
    log_chunks, ignored_slices = _parse_asr_match_log_chunks(asr_match_log_path)

    # Work on fresh copies so caller's input list is not mutated in place
    reconciled: list[AlignedVocalNote] = [
        AlignedVocalNote(
            start=n.start,
            end=n.end,
            midi=n.midi,
            lyric=n.lyric,
            is_melisma=n.is_melisma,
        )
        for n in notes
    ]

    if not reconciled or not official_chars:
        lyrical_count = sum(1 for n in reconciled if not n.is_melisma and n.lyric)
        stats = {
            "official_char_count": len(official_chars),
            "vocal_note_count": len(reconciled),
            "lyrical_note_count": lyrical_count,
            "effective_sung_chars": lyrical_count,
            "notes_per_sung_char": round(len(reconciled) / max(1, lyrical_count), 3),
            "melisma_note_count": sum(1 for n in reconciled if n.is_melisma),
            "matched_chars": 0,
            "missing_official_chars": list(official_chars),
            "ignored_slices_from_log": ignored_slices,
            "max_chars_per_note": max((len(n.lyric) for n in reconciled), default=0),
        }
        return reconciled, stats

    # Mode 1: Pinyin CSV (Vocal2Midi PinyinASR)
    if _is_pinyin_mode(reconciled):
        return _reconcile_pinyin_notes(
            reconciled=reconciled,
            official_lines=official_lines,
            official_chars=official_chars,
            log_chunks=log_chunks,
            ignored_slices=ignored_slices,
        )

    # Idempotency guard: if notes are already 100% reconciled single official Traditional chars
    # (e.g. including repeated chorus/verse sections from a previous reconciliation pass), keep as-is
    # without falling back to `hanzi_dp` (which would strip repeated chorus/verse sections).
    official_set = set(official_chars)
    non_mel = [n for n in reconciled if not n.is_melisma]
    if non_mel and all(len(n.lyric) == 1 and n.lyric in official_set for n in non_mel):
        emitted_stream = "".join(n.lyric for n in non_mel)
        missing_lines = [ln for ln in official_lines if ln not in emitted_stream]
        missing_official_chars = [ch for ln in missing_lines for ch in ln]
        stats = {
            "mode": "already_reconciled",
            "official_char_count": len(official_chars),
            "vocal_note_count": len(reconciled),
            "lyrical_note_count": len(non_mel),
            "effective_sung_chars": len(non_mel),
            "notes_per_sung_char": round(len(reconciled) / max(1, len(non_mel)), 3),
            "melisma_note_count": len(reconciled) - len(non_mel),
            "matched_chars": len(non_mel),
            "missing_official_chars": missing_official_chars,
            "missing_official_lines": missing_lines,
            "ignored_slices_from_log": ignored_slices,
            "max_chars_per_note": 1,
        }
        return reconciled, stats

    # Mode 2: Hanzi CSV (Simplified or Traditional Chinese)
    lyrical_indices: list[int] = []
    vocal_trad_chars: list[str] = []
    for idx, n in enumerate(reconciled):
        if n.is_melisma:
            n.lyric = ""
            continue
        cjk = _CJK_RE.findall(_to_traditional(n.lyric))
        if cjk:
            lyrical_indices.append(idx)
            vocal_trad_chars.append(cjk[0])
        elif n.lyric:
            n.is_melisma = True
            n.lyric = ""
        else:
            lyrical_indices.append(idx)
            vocal_trad_chars.append("")

    matcher = difflib.SequenceMatcher(None, vocal_trad_chars, official_chars, autojunk=False)
    blocks = matcher.get_matching_blocks()

    exact_matched_count = 0
    missing_official_chars: list[str] = []

    prev_a = 0
    prev_b = 0
    for blk in blocks:
        a_start, b_start, size = blk.a, blk.b, blk.size

        gap_a_indices = lyrical_indices[prev_a:a_start]
        gap_b_chars = official_chars[prev_b:b_start]

        n_a = len(gap_a_indices)
        n_b = len(gap_b_chars)

        if n_a == n_b:
            for ni, off_ch in zip(gap_a_indices, gap_b_chars):
                reconciled[ni].lyric = off_ch
                reconciled[ni].is_melisma = False
        elif n_a > n_b:
            if n_b == 0:
                for ni in gap_a_indices:
                    reconciled[ni].lyric = ""
                    reconciled[ni].is_melisma = True
            else:
                ranked = sorted(
                    range(n_a),
                    key=lambda k: (reconciled[gap_a_indices[k]].end - reconciled[gap_a_indices[k]].start),
                    reverse=True,
                )
                chosen_positions = sorted(ranked[:n_b])
                chosen_set = set(chosen_positions)
                b_cursor = 0
                for k, ni in enumerate(gap_a_indices):
                    if k in chosen_set:
                        reconciled[ni].lyric = gap_b_chars[b_cursor]
                        reconciled[ni].is_melisma = False
                        b_cursor += 1
                    else:
                        reconciled[ni].lyric = ""
                        reconciled[ni].is_melisma = True
        else:
            lo_note_idx = lyrical_indices[prev_a - 1] + 1 if prev_a > 0 else 0
            hi_note_idx = lyrical_indices[a_start] if a_start < len(lyrical_indices) else len(reconciled)
            candidate_indices = [
                i
                for i in range(lo_note_idx, hi_note_idx)
                if (i in gap_a_indices) or reconciled[i].is_melisma
            ]
            candidate_indices.sort()
            if len(candidate_indices) >= n_b:
                gap_a_set = set(gap_a_indices)
                melisma_cands = [i for i in candidate_indices if i not in gap_a_set]
                deficit = n_b - n_a
                melisma_ranked = sorted(
                    melisma_cands,
                    key=lambda i: (reconciled[i].end - reconciled[i].start),
                    reverse=True,
                )
                selected = sorted(gap_a_indices + melisma_ranked[:deficit])
                for ni, off_ch in zip(selected, gap_b_chars):
                    reconciled[ni].lyric = off_ch
                    reconciled[ni].is_melisma = False
            else:
                for ni, off_ch in zip(candidate_indices, gap_b_chars):
                    reconciled[ni].lyric = off_ch
                    reconciled[ni].is_melisma = False
                missing_official_chars.extend(gap_b_chars[len(candidate_indices):])

        for k in range(size):
            ni = lyrical_indices[a_start + k]
            reconciled[ni].lyric = official_chars[b_start + k]
            reconciled[ni].is_melisma = False
            exact_matched_count += 1

        prev_a = a_start + size
        prev_b = b_start + size

    for n in reconciled:
        if n.is_melisma:
            n.lyric = ""
        else:
            if len(n.lyric) > 1:
                n.lyric = n.lyric[0]
            if n.lyric and n.lyric not in official_set:
                n.lyric = ""
                n.is_melisma = True

    lyrical_count = sum(1 for n in reconciled if not n.is_melisma and n.lyric)
    melisma_count = sum(1 for n in reconciled if n.is_melisma)
    max_chars_per_note = max((len(n.lyric) for n in reconciled), default=0)

    stats = {
        "mode": "hanzi_dp",
        "official_char_count": len(official_chars),
        "vocal_note_count": len(reconciled),
        "lyrical_note_count": lyrical_count,
        "effective_sung_chars": lyrical_count,
        "notes_per_sung_char": round(len(reconciled) / max(1, lyrical_count), 3),
        "melisma_note_count": melisma_count,
        "matched_chars": lyrical_count,
        "exact_dp_matches": exact_matched_count,
        "missing_official_chars": missing_official_chars,
        "ignored_slices_from_log": ignored_slices,
        "max_chars_per_note": max_chars_per_note,
    }
    return reconciled, stats

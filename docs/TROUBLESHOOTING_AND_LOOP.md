# 實戰問題紀錄、程式碼解方與自動化閉環（Closed-Loop）架構

本文件整理 `leabook-music` 在真實製作 6 首原創中文歌曲（《親愛的小楊桃》、《蹦蹦跳跳的我》、《如果》、《像魚一樣跳躍》、《我們的故事》、《想回去的地方，不叫家》）與 YouTube 測試歌曲（《暖暖》）過程中遇到的 **11 個實戰工程問題**、對應的**程式碼解方與自動化驗證閘門**，以及串聯 3 個 Skill 與**方向 B（本機 0 CU 歌聲轉譜 + 16 分音符圓滑線引擎）**的完整**閉環工作流（Closed-Loop）**。

---

## 一、三技能閉環工作流（Closed-Loop Pipeline，含方向 B 升級）

整個系統由 3 個職責單一、可獨立重跑的 Skill（加上方向 B 本機 0 CU 歌聲／節拍精準引擎）組成閉環：

```text
  ┌─────────────────────────────────────────────────────────────────────┐
  │  Skill 1: yt-dlp-downloader（選用，本機 0 CU）                       │
  │  • 下載 YouTube 音訊 .mp3（自動 --js-runtimes node + UTF-8 檔名）    │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  Skill 2: colab-song-transcribe（雲端 Colab L4，多首單次批次 ~0.09 CU）│
  │  • 支援多 --input 單次批次執行，免重複冷啟動                         │
  │  • SheetSage2 (venv #1) → events.json（和弦、調性、備用人聲與小節線） │
  │  • Demucs + WhisperX (venv #2, 兩段式 cu126 安裝) → lyrics_chars.json │
  │  • SHA-256 驗證下載 → 強制 colab stop 關機                          │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  方向 B 進階歌聲與節拍引擎（本機 0 CU，隔離環境 outputs/tools_dirb/） │
  │  • Demucs 分離乾淨人聲 → Xiantaidu/Vocal2Midi --quant-step 0        │
  │    產出 vocal_notes.csv（真實歌聲音符）+ asr_match_log.json          │
  │  • CPJKU/beat_this → beat_this.json（統一小節線與拍點時間軸）        │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  Skill 3: jianpu-guitar-engraver（本機 CPU，0 CU，~1 秒重編閉環）     │
  │  入口：python -m jianpu.verify_and_engrave_loop                      │
  │                                                                     │
  │   [1] regularize_downbeats() + BeatGridMapper（去倍頻、去靜音、0 漂移）│
  │   [2] vocal2midi_adapter（尾段 ad-lib 修正 + 中點切分，嚴守 1 字 1 音）│
  │   [3] 16 分音符以拍為界拆解 + 圓滑線 ( ... ) 一字多音（H: 嚴禁 _）   │
  │   [4] Gate 1 — lyrics_verifier（100% 純度 + 0 漏句 + max_chars==1） │
  │   [5] Gate 2 — timing_verifier（beat_grid=ON + max_drift <= 0.25 拍）│
  │   [6] Gate 3 — render_pdf（強制每行 4 小節 \break + PNG 視覺預覽）    │
  │                                                                     │
  │   任一 Gate FAIL / 視覺檢查需微調 ──▶ 修正參數或 .jly ──┐            │
  │   ▲                                                     │ (0 CU, 1s)│
  │   └─────────────────────── 自動重跑閉環 ◀───────────────┘            │
  │                                                                     │
  │   全部 PASS ──▶ 輸出並彙整最終 PDF 至 outputs/C_easy_pdfs/           │
  └─────────────────────────────────────────────────────────────────────┘
```

---

## 二、實戰問題與程式碼解方總表

| # | 遇到的問題 | 根本原因 | 程式碼解方與防護閘門 |
| :-: | :--- | :--- | :--- |
| **1** | **YouTube 下載跳出 JS Runtime 警告或 Windows 亂碼** | `yt-dlp` 2026 起需要外部 JS runtime（未裝 `deno` 時需顯式開啟 `--js-runtimes node`），且 Windows CP950 易因繁中歌名報錯。 | 建立 `yt-dlp-downloader` skill 與 `yt_download.py`：自動偵測 `deno`/`node`、啟用 `--windows-filenames` 與 `sys.stdout.reconfigure(encoding="utf-8")`。 |
| **2** | **Colab `venv_lyrics` 報 `PyTorch CUDA 12.8 vs TorchAudio CUDA 12.6`** | 單條 `uv pip install ... --index-strategy unsafe-best-match` 使 `uv` 從 PyPI 抓了 `torch==2.8.0+cu128` 卻從 PyTorch 索引抓 `torchaudio==2.8.0+cu126`。 | `colab/job_remote.py` 改為兩段式安裝：先單獨從 `--index-url https://download.pytorch.org/whl/cu126` 預裝 `torch/torchvision/torchaudio`（複用 `UV_CACHE_DIR`），再裝 `whisperx/demucs`。 |
| **3** | **多首歌曲逐一開關 Colab 太慢且浪費 CU** | 每次啟動都要重新建置兩個 venv 與下載數 GB 權重。 | 使用 `supervise.py` 重複傳入多個 `--input` 參數，單次 L4 Session 一次轉完 5 首歌（實測 5 分鐘僅耗 `0.09 CU`）。 |
| **4** | **已提供官方歌詞仍出現 ASR 錯字（如「我啤酒」、「笑聲淚水乾開」）或數字導致 LilyPond 崩潰** | `supervise.py` 僅自動偵測 `.txt`（忽略 `.pdf`），使雲端退回純語音辨識；且歌詞開頭的日期數字（`07 ... 1140428`）與 `[Verse]` 標記會讓 LilyPond `\lyricsto` 語法報錯。 | 新增 `jianpu/lyrics_verifier.py`：`extract_official_lyric_lines()` 自動支援 `.txt`/`.pdf` 並清除中繼資料與括號替代字；確立規則「**ASR 僅用於定位，輸出必須 100% 來自官方歌詞**」。 |
| **5** | **副歌出現 18 個連續「—」空白，且樂句尾字被截斷（如「如果時間倒」少「轉」）** | (a) WhisperX VAD 漏偵測大聲副歌；(b) `0.30s` 時間容差掉字；(c) 8 分音符量化起拍碰撞吃掉音符；(d) 舊版對齊在字數 > 音符數時直接截斷。 | 改為**音符優先對齊（`align_official_lyrics_to_note_spans`）**＋**起拍碰撞順移**＋**零漏字群組（Zero-Drop Grouping）**＋**強制逐句完整性檢查（`missing_lines == 0`、`max_internal_dash_run <= 12`）**。 |
| **6** | **樂譜未照 4 小節一行排版（LilyPond 自動排成 5～6 小節）** | `jianpu-ly` 預設交由 LilyPond 自動換行，導致每行小節數不一、和弦進行無法直欄對齊。 | `jianpu/render_pdf.py` 新增 `inject_bars_per_line(bars_per_line=4)`：在 `%{ bar 5/9/13... %}` 前自動注入 `\break`，其餘小節線注入 `\noBreak`。 |
| **7** | **拍子對不上歌曲、每行開頭出現半拍偏移和弦（`N.C. C` / `G C`）、曲尾累積漂移近一整小節** | `build_jianpu.py` 從 `t = 0.0` 以單一整數 BPM 硬除，忽略開頭靜音（實測 `0.26s～1.85s`）與曲中微幅速度波動（累積誤差達 `-2.795s`）。 | 新增 `jianpu/timing_verifier.py`：`BeatGridMapper` 過濾開頭假短小節，依真實 `downbeats` 做分段線性映射（`max_drift = 0.000 拍`），並內建 `verify_timing_alignment()` 閘門。 |
| **8** | **SheetSage2 混音過切 1.6x 假音符 + 8 分網格快字碰撞擠雙字 + WhisperX 語音模型飄移** | SheetSage2 直接對全混音推論容易將伴奏雜訊切出多餘短音符；8 分音符網格無法容納快速連字而被迫同音擠雙字；WhisperX 語音時間軸在大動態副歌易飄移。 | 升級**方向 B（本機 0 CU，`outputs/tools_dirb/`）**：以 `Demucs` 分離乾淨人聲 → `Xiantaidu/Vocal2Midi --quant-step 0` 抽取未量化真實歌聲音符（`notes_per_sung_char ≈ 1.02–1.22`）→ `CPJKU/beat_this` 統一節拍與小節線 → `build_jianpu.py` 升級 **16 分音符網格**（`--grid-subdivision 16`）以拍為界拆解時值。 |
| **9** | **`jianpu-ly` 輸出雙字黏在同一音符（非預期跳音延唱）** | 在 `jianpu-ly` 的 `H:` 歌詞模式中，底線 `_` 的語義是「將兩個字黏在同一音符上」，而非 LilyPond 傳統歌詞的「跳過延音音符」。 | 確立鐵律：**一字多音（轉音／滑音）一律改用簡譜圓滑線 `( ... )` 包裹音符，`H:` 歌詞行嚴禁輸出 `_`**，並由單元測試與品質閘門強制驗證。 |
| **10** | **`PinyinASR` 曲末 ad-lib 誤跳回第 1 句開頭（如「再回來」誤配成「如果人」），或單句少 1 音符導致漏字／擠雙字** | 曲末即興尾音或重複句在拼音搜尋時若缺乏尾段窗口限制，會誤匹配到全曲第 1 句；個別樂句若 `Vocal2Midi` 少切 1 音符，硬塞會破壞 1 字 1 音。 | `jianpu/vocal2midi_adapter.py` 實作**尾段 ad-lib 拼音相似度防誤配修正**（優先比對鄰近尾句而非跳回第 1 句），以及單句音符不足時的**局部升格轉音／中點切分最長音符**，嚴守 `max_chars_per_note == 1` 與 0 漏句。 |
| **11** | **`beat_this` 在部分抒情曲出現半小節倍頻（如《我們的故事》被切成 113 個半小節）** | 慢板抒情曲強弱拍對比平緩，導致 `beat_this` 將第 3 拍誤判為下一個 downbeat，使小節數暴增近 2 倍。 | `jianpu/timing_verifier.py` 新增 `regularize_downbeats()` 自動偵測半小節倍頻並去倍頻還原真實 4/4 小節（《我們的故事》由 113 半小節自動還原為 66 小節），維持 `max_downbeat_drift_beats == 0.000`。 |
| **12** | **高密度 16 分音符快唱／饒舌樂句強制 4 小節一行時超出 A4 右邊界被裁切（如《想回去的地方，不叫家》、《像魚一樣跳躍》）** | 每小節含 12～16 個全形中文字時，4 小節合計 50～64 字寬度超過 A4 可印寬度，而 `\noBreak` 阻止 LilyPond 換行導致直接溢出右邊界。 | `jianpu/render_pdf.py` 加入對稱 `left-margin = 10\mm` / `right-margin = 10\mm`，並於 `inject_bars_per_line()` 依 `\note-mod` 視覺權重（`max_visual_weight_per_line=34.0`）自動將高密度 4 小節樂句**對稱拆為 2 + 2 小節**；**交件前必檢所有頁數 PNG 右邊界留白（每頁 `>= 4.0%`、0 裁切）**。 |

---

## 三、一鍵執行閉環指令（本機 0 CU）

```powershell
# 方向 B 單首執行完整閉環（16 分網格 + Vocal2Midi + beat_this + 3 重自動驗證 → 4 小節/行 PDF + PNG）
.\.venv\Scripts\python.exe -m jianpu.verify_and_engrave_loop `
  --events outputs\run_batch5\results\if-normals-story\events.json `
  --asr-lyrics outputs\run_batch5\results\if-normals-story\lyrics_chars.json `
  --official-lyrics inputs\if-normals-story.txt `
  --vocal-csv outputs\run_batch5\results\if-normals-story\vocal_notes.csv `
  --asr-match-log outputs\run_batch5\results\if-normals-story\asr_match_log.json `
  --beat-this-json outputs\run_batch5\results\if-normals-story\beat_this.json `
  --grid-subdivision 16 `
  --out-dir outputs\run_batch5\results\if-normals-story `
  --title "如果" `
  --play-key C `
  --difficulty easy `
  --bars-per-line 4 `
  --copy-pdf-to outputs\C_easy_pdfs\如果_C調簡易吉他譜.pdf

# 執行所有單元測試（24/24 PASS：lyrics_verifier + timing_verifier + direction_b_engine）
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

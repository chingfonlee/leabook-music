# 實戰問題紀錄、程式碼解方與自動化閉環（Closed-Loop）架構

本文件整理 `leabook-music` 在真實製作 6 首原創中文歌曲（《親愛的小楊桃》、《蹦蹦跳跳的我》、《如果》、《像魚一樣跳躍》、《我們的故事》、《想回去的地方，不叫家》）與 YouTube 測試歌曲（《暖暖》）過程中遇到的 **7 個實戰工程問題**、對應的**程式碼解方與自動化驗證閘門**，以及串聯 3 個 Skill 的完整**閉環工作流（Closed-Loop）**。

---

## 一、三技能閉環工作流（Closed-Loop Pipeline）

整個系統由 3 個職責單一、可獨立重跑的 Skill 組成閉環：

```text
  ┌─────────────────────────────────────────────────────────────────────┐
  │  Skill 1: yt-dlp-downloader（選用，本機 0 CU）                       │
  │  • 下載 YouTube 音訊 .mp3（自動 --js-runtimes node + UTF-8 檔名）    │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  Skill 2: colab-song-transcribe（雲端 Colab L4，多首單次批次 ~0.09 CU）│
  │  • 支援多 --input 單次批次執行，免重複冷啟動                         │
  │  • SheetSage2 (venv #1) → events.json（含真實 downbeats 與人聲軌道）  │
  │  • Demucs + WhisperX (venv #2, 兩段式 cu126 安裝) → lyrics_chars.json │
  │  • SHA-256 驗證下載 → 強制 colab stop 關機                          │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  Skill 3: jianpu-guitar-engraver（本機 CPU，0 CU，~1 秒重編閉環）     │
  │  入口：python -m jianpu.verify_and_engrave_loop                      │
  │                                                                     │
  │   [1] BeatGridMapper（真實 downbeats 分段映射，去開頭靜音、0 漂移）   │
  │   [2] Note-First Official Lyrics（ASR 僅定位，100% 採官方歌詞不掉字） │
  │   [3] Gate 1 — lyrics_verifier（100% 純度 + 0 漏句 + 曲中無大段空白） │
  │   [4] Gate 2 — timing_verifier（beat_grid=ON + max_drift <= 0.25 拍）│
  │   [5] Gate 3 — render_pdf（強制每行 4 小節 \break + PNG 視覺預覽）    │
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
| **7** | **拍子對不上歌曲、每行開頭出現半拍偏移和弦（`N.C. C` / `G C`）、曲尾累積漂移近一整小節** | `build_jianpu.py` 從 `t = 0.0` 以單一整數 BPM 硬除，忽略開頭靜音（實測 `0.26s～1.85s`）與曲中微幅速度波動（累積誤差達 `-2.795s`）。 | 新增 `jianpu/timing_verifier.py`：`BeatGridMapper` 過濾開頭假短小節，依 SheetSage2 真實 `downbeats` 做分段線性映射（`max_drift = 0.000 拍`、`chord_on_beat = 100%`），並內建 `verify_timing_alignment()` 閘門。 |

---

## 三、一鍵執行閉環指令（本機 0 CU）

```powershell
# 單首執行完整閉環（Beat-Grid 映射 → 官方歌詞零漏字對齊 → 3 重自動驗證 → 4 小節/行 PDF + PNG）
.\.venv\Scripts\python.exe -m jianpu.verify_and_engrave_loop `
  --events outputs\run_batch5\results\if-normals-story\events.json `
  --asr-lyrics outputs\run_batch5\results\if-normals-story\lyrics_chars.json `
  --official-lyrics inputs\if-normals-story.txt `
  --out-dir outputs\run_batch5\results\if-normals-story `
  --title "如果" `
  --play-key C `
  --difficulty easy `
  --bars-per-line 4 `
  --copy-pdf-to outputs\C_easy_pdfs\如果_C調簡易吉他譜.pdf

# 執行所有單元測試（驗證歌詞純度、逐句完整性、拍點對齊）
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*_verifier.py" -v
```

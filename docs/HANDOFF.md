# leabook-music 專案交接紀錄（Session Handoff）

- **更新日期**：2026-12-02
- **專案路徑**：`C:\Users\user\claudecode\leabook-music`
- **Git 狀態**：`main` 分支，最新已 push commit `a9050b5`（`feat: add beat-grid warping, note-first official lyrics verifier, 4-bars-per-line layout, and closed-loop QA pipeline`）
- **遠端倉庫**：`https://github.com/chingfonlee/leabook-music.git`
- **詳細排錯與閉環架構文件**：[`docs/TROUBLESHOOTING_AND_LOOP.md`](./TROUBLESHOOTING_AND_LOOP.md)

---

## 一、本階段已完成項目

### 1. 本機與雲端工具鏈建置
- **本機環境（Windows）**：
  - Python venv：`C:\Users\user\claudecode\leabook-music\.venv\Scripts\python.exe`（已裝 `jianpu-ly`）
  - GNU LilyPond `2.24.4`、FFmpeg `8.1`、`yt-dlp 2026.08.19`、`node v22.23.4`
- **全域 Skills（`C:\Users\user\.gemini\config\skills\`）**：
  1. `yt-dlp-downloader`：本機 YouTube MP3/MP4 下載器（自動 `--js-runtimes node`、Windows 檔名相容、UTF-8）
  2. `colab-song-transcribe`：Colab L4 雲端批次轉錄（`SheetSage2` + `Demucs` + `WhisperX`，已修兩段式 `cu126` 安裝、單次多首批次、自動關機）
  3. `jianpu-guitar-engraver`：本機 0 CU 簡譜排版與品質閘門（含 `timing_verifier.py`、`lyrics_verifier.py`、`verify_and_engrave_loop.py`、`render_pdf.py`）
  4. `song-to-jianpu-loop`：串聯上述三技能的一鍵端對端閉環 Skill（**已由獨立 Sub Agent 透過程式碼實測 6/6 PASS，0 CU**）

### 2. 已完成的 6 首原創歌曲 C 調簡易吉他譜（統一彙整）
來源：`C:\Users\user\claudecode\leabook-MV\01-src\books\_songs`（全部 6 首 `.mp3`、原始 `.pdf` 歌詞與整理後的純文字 `.txt` 官方歌詞皆已複製到專案 `inputs/`；`.mp3` 與 `outputs/` 由 `.gitignore` 排除不進版控）。

**統一彙整 PDF 資料夾（皆為最新版本，每行 4 小節、Beat-Grid 0 漂移、100% 官方歌詞完整）**：
`C:\Users\user\claudecode\leabook-music\outputs\C_easy_pdfs\`

| 歌名 | 原調 → 彈奏調 | 開頭靜音修正 | 拍點驗證 | 官方歌詞驗證 | 檔名 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **親愛的小楊桃** | `B 大調` → `1=C` | `1.85s` | 正拍 100%、漂移 `0.000 拍` | 20/20 句完整 (`419/419` 字) | `親愛的小楊桃_C調簡易吉他譜.pdf` |
| **蹦蹦跳跳的我** | `E 小調` → `1=C`（Capo 7 合原曲） | `0.95s` | 正拍 100%、漂移 `0.000 拍` | 24/24 句完整 (`192/192` 字) | `蹦蹦跳跳的我_C調簡易吉他譜.pdf` |
| **如果** | `C 大調` → `1=C` | `0.31s` | 正拍 100%、漂移 `0.000 拍` | 22/22 句完整 (`361/361` 字) | `如果_C調簡易吉他譜.pdf` |
| **像魚一樣跳躍** | `C 大調` → `1=C`（尾段升半音 `Db`） | `0.26s` | 正拍 100%、漂移 `0.000 拍` | 22/22 句完整 (`387/387` 字) | `像魚一樣跳躍_C調簡易吉他譜.pdf` |
| **我們的故事** | `C 大調` → `1=C` | `0.43s` | 正拍 100%、漂移 `0.000 拍` | 21/21 句完整 (`402/402` 字) | `我們的故事_C調簡易吉他譜.pdf` |
| **想回去的地方，不叫家** | `Bb 大調` → `1=C` | `1.01s` | 正拍 100%、漂移 `0.000 拍` | 64/64 句完整 (`1018/1018` 字) | `想回去的地方，不叫家_C調簡易吉他譜.pdf` |

> 各首歌的原始轉錄檔（`events.json`、`lyrics_chars.json`、`score.abc`、`*.mid`、可編輯 `.jly`、`*_loop_report.json` 與 PNG 預覽圖）皆完整保留於：
> - `outputs\run_dear_xiao_yangtao\results\dear-xiao-yangtao\`
> - `outputs\run_batch5\results\<song-id>\`
> - 另有一首 YouTube 測試歌《暖暖》位於根目錄 `暖暖.mp3` 與 `outputs\run_nuannuan\`。

---

## 二、新 Session 必須遵守的核心工程規則（已寫入程式碼）

1. **官方歌詞鐵律（`jianpu/lyrics_verifier.py`）**：
   - 只要有官方歌詞（`.txt` / `.pdf`），**ASR（`lyrics_chars.json`）僅供時間定位參考**。
   - 採用 **Note-First Alignment + Zero-Drop Grouping**，嚴格驗證 **100% 官方字元純度**、**`missing_lines == []`（不可漏任何一句／一字）**、**曲中不可有 `> 12` 個連續 `—`**。
2. **真實小節線對齊鐵律（`jianpu/timing_verifier.py`）**：
   - 一律使用 `BeatGridMapper` 依 SheetSage2 真實 `downbeats` 分段映射，自動去除開頭短靜音假小節，確保 `max_downbeat_drift_beats == 0.000`。
3. **固定每行 4 小節排版（`jianpu/render_pdf.py`）**：
   - 預設 `--bars-per-line 4`，於 `%{ bar 5/9/13... %}` 前插入 `\break`，行內小節線插入 `\noBreak`。
4. **Colab 成本與穩定性規則（`colab/job_remote.py` / `supervise.py`）**：
   - `venv_lyrics` 維持兩段式 `cu126` 安裝避免 CUDA 12.8/12.6 ABI 衝突。
   - 多首歌曲務必以重複 `--input` 單次 Session 批次執行（5 首僅約 `0.09 CU`），並以 `--no-pdf` 交由本機 `verify_and_engrave_loop.py` 進行閉環排版。

---

## 三、新 Session 快速接手指令（皆為本機 0 CU）

```powershell
# 1. 驗證三技能與本機依賴是否就緒（0 CU）
.\.venv\Scripts\python.exe "C:\Users\user\.gemini\config\skills\song-to-jianpu-loop\scripts\run_song_to_jianpu_loop.py" --preflight

# 2. 跑完整驗證器單元測試（目前 8/8 PASS）
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*_verifier.py" -v

# 3. 單首重新執行閉環排版（例如改為標準彈唱版或更換彈奏調，~1 秒）
.\.venv\Scripts\python.exe -m jianpu.verify_and_engrave_loop `
  --events outputs\run_batch5\results\if-normals-story\events.json `
  --asr-lyrics outputs\run_batch5\results\if-normals-story\lyrics_chars.json `
  --official-lyrics inputs\if-normals-story.txt `
  --out-dir outputs\run_batch5\results\if-normals-story `
  --title "如果" --play-key C --difficulty easy --bars-per-line 4 `
  --copy-pdf-to outputs\C_easy_pdfs\如果_C調簡易吉他譜.pdf

# 4. 手動微調 .jly 歌詞/和弦後 1 秒重編 PDF + PNG
.\.venv\Scripts\python.exe -m jianpu.render_pdf path\to\song_C_easy.jly --output-dir path\to --bars-per-line 4 --png
```

---

## 四、後續可延伸方向（Next Steps）

- **精細微調個別歌曲**：
  - 《像魚一樣跳躍》第 34 小節後原曲升半音至 `Db` 大調，若希望全曲不轉調免按封閉和弦，可直接在 `.jly` 或腳本中將後半段也轉回 C 大調。
  - 若需產出「標準彈唱版（`--difficulty standard`，保留 `maj7 / m7 / sus4`）」或「自動最佳 Capo 版（`--play-key "" --capo auto`）」，皆可直接用現有 `events.json` 在本機 0 CU 批次重出。
- **新歌批次轉譜**：將新歌 `.mp3` 與官方歌詞 `.txt` 放入 `inputs/`，直接呼叫 `song-to-jianpu-loop` 的 `transcribe` → `engrave` 閉環即可。
- **將本交接檔納入版控**：若希望遠端 GitHub 同步保留 `docs/HANDOFF.md`，下一次 commit/push 即可一併送出。

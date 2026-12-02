# leabook-music 專案交接紀錄（Session Handoff）

- **更新日期**：2026-12-03
- **專案路徑**：`C:\Users\user\claudecode\leabook-music`
- **Git 狀態**：`main` 分支（已推送至 `77bf24b` 後同步本次交接檔，完整包含方向 B 16 分音符引擎、圓滑線、`beat_this` 去倍頻與 `2+2` 防裁切排版）
- **遠端倉庫**：`https://github.com/chingfonlee/leabook-music.git`
- **詳細排錯與閉環架構文件**：[`docs/TROUBLESHOOTING_AND_LOOP.md`](./TROUBLESHOOTING_AND_LOOP.md)

---

## 一、本階段已完成項目

### 1. 本機與雲端工具鏈建置
- **本機環境（Windows 11 + RTX 3050 4GB + 16 核 CPU）**：
  - Python 主 venv：`C:\Users\user\claudecode\leabook-music\.venv\Scripts\python.exe`（已裝 `jianpu-ly`、`pypinyin`）
  - 方向 B 本機隔離環境（0 CU）：`C:\Users\user\claudecode\leabook-music\outputs\tools_dirb\`
    - `.venv_audio`（CUDA）：`Demucs (htdemucs)` + `CPJKU/beat_this`
    - `.venv_v2m`（CPU/DML）：`Xiantaidu/Vocal2Midi`（`PinyinASR` + `TiFA` + `GAME` + `RMVPE` 公開 ONNX 權重，位於 `outputs\tools_dirb\Vocal2Midi\`）
    - 批次工具腳本：`outputs\tools_dirb\run_batch5_audio.py`、`run_batch5_dirb.py`
  - GNU LilyPond `2.24.4`、FFmpeg `8.1`、`yt-dlp 2026.08.19`、`node v22.23.4`
- **全域 Skills（`C:\Users\user\.gemini\config\skills\`）**：
  1. `yt-dlp-downloader`：本機 YouTube MP3/MP4 下載器（自動 `--js-runtimes node`、Windows 檔名相容、UTF-8）
  2. `colab-song-transcribe`：Colab L4 雲端批次轉錄（`SheetSage2` + `Demucs` + `WhisperX`，提供和弦/調性/備用人聲與詞時間軸）
  3. `jianpu-guitar-engraver`：本機 0 CU 簡譜排版與品質閘門（含 `timing_verifier.py`、`lyrics_verifier.py`、`vocal2midi_adapter.py`、`verify_and_engrave_loop.py`、`render_pdf.py`，支援方向 B 16 分音符 + 圓滑線引擎）
  4. `song-to-jianpu-loop`：串聯上述三技能與方向 B 本機進階歌聲對齊模式的一鍵端對端閉環 Skill（**6/6 PASS，單元測試 24/24 PASS，本機 0 CU**）

### 2. 已完成的 6 首原創歌曲 C 調簡易吉他譜（方向 B 16 分網格最新成品）
來源：`C:\Users\user\claudecode\leabook-MV\01-src\books\_songs`（全部 6 首 `.mp3`、原始 `.pdf` 歌詞與整理後的純文字 `.txt` 官方歌詞皆已複製到專案 `inputs/`；`.mp3` 與 `outputs/` 由 `.gitignore` 排除不進版控）。

**統一彙整 PDF 資料夾（皆為方向 B 最新版本：16 分音符網格 + 圓滑線 `( ... )`、`beat_this` 小節線、`max_chars_per_note = 1`、100% 官方繁中純度、0 漏句、0.000 漂移、4 小節/行＋高密度自動 2+2 防裁切、全 16/16 頁右邊界 `4.7%` 零溢出）**：
`C:\Users\user\claudecode\leabook-music\outputs\C_easy_pdfs\`

| 歌名（`song-id`） | 原調 → 彈奏調 | 小節數（`beat_this`） | 音符數 / 實唱字（官方） | `notes_per_sung_char` | 拍點與和弦驗證 | 品質閘門 | 檔名 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **如果** (`if-normals-story`) | `C 大調` → `1=C` | `58` | `296` / `256`（單遍 `173`） | `1.156` | 漂移 `0.000`、和弦落拍 `100%` | `max_chars=1`、0 漏句、2 頁（零裁切） | `如果_C調簡易吉他譜.pdf` |
| **蹦蹦跳跳的我** (`bouncing-jumping-me`) | `E 小調` → `1=C`（Capo 7 合原曲） | `58` | `240` / `197`（官方 `192`） | `1.218` | 漂移 `0.000`、和弦落拍 `100%` | `max_chars=1`、0 漏句、2 頁（零裁切） | `蹦蹦跳跳的我_C調簡易吉他譜.pdf` |
| **親愛的小楊桃** (`dear-xiao-yangtao`) | `B 大調` → `1=C` | `74` | `430` / `393`（單遍 `260`） | `1.094` | 漂移 `0.000`、和弦落拍 `98%` | `max_chars=1`、0 漏句、3 頁（零裁切） | `親愛的小楊桃_C調簡易吉他譜.pdf` |
| **像魚一樣跳躍** (`leap-like-a-fish`) | `C 大調` → `1=C`（尾段升半音 `Db`） | `63` | `407` / `374`（單遍 `304`） | `1.088` | 漂移 `0.000`、和弦落拍 `98%` | `max_chars=1`、0 漏句、3 頁（零裁切） | `像魚一樣跳躍_C調簡易吉他譜.pdf` |
| **我們的故事** (`the-people-i-love-the-songs-i-love`) | `C 大調` → `1=C` | `66`（去倍頻後） | `279` / `273`（官方 `273`） | `1.022` | 漂移 `0.000`、和弦落拍 `90%` | `max_chars=1`、0 漏句、2 頁（零裁切） | `我們的故事_C調簡易吉他譜.pdf` |
| **想回去的地方，不叫家** (`the-place-i-want-to-go-back-to-isnt-called-home`) | `Bb 大調` → `1=C` | `83` | `616` / `556`（官方 `558`） | `1.108` | 漂移 `0.000`、和弦落拍 `100%` | `max_chars=1`、0 漏句、4 頁（零裁切） | `想回去的地方，不叫家_C調簡易吉他譜.pdf` |

> 各首歌的原始轉錄與方向 B 中繼檔皆完整保留於：
> - **SheetSage2 和弦／調性原檔**：`outputs\run_dear_xiao_yangtao\results\dear-xiao-yangtao\events.json` 與 `outputs\run_batch5\results\<song-id>\events.json`
> - **方向 B 最新成品與中繼檔**（`vocals.wav`、`beat_this.json`、`vocal2midi_notes.csv`、`asr_match_log.txt`、`full_textgrid.TextGrid`、可編輯 `.jly`、`*_loop_report.json` 與 PNG 預覽圖）：`outputs\poc_direction_b\<song-id>\`
> - 另有一首 YouTube 測試歌《暖暖》位於根目錄 `暖暖.mp3` 與 `outputs\run_nuannuan\`。

---

## 二、新 Session 必須遵守的核心工程規則（已寫入程式碼）

1. **官方歌詞鐵律（`jianpu/lyrics_verifier.py`）**：
   - 只要有官方歌詞（`.txt` / `.pdf`），**ASR（`lyrics_chars.json` 或 `PinyinASR`）僅供時間定位參考**。
   - 採用 **Note-First Alignment + 100% 官方繁中校驗**，嚴格驗證 **100% 官方字元純度**、**`missing_lines == []`（不可漏任何一句／一字）**、**`max_chars_per_note == 1`（嚴禁雙字擠單音）**、**曲中不可有 `> 12` 個連續 `—`**。
2. **16 分音符以拍為界拆解 + 圓滑線 `( ... )` 一字多音（`jianpu/build_jianpu.py`）**：
   - 預設採用 `--grid-subdivision 16`（16 分音符網格），跨拍長音以拍為界拆解並正確處理附點與切分音，徹底消除 8 分網格快字碰撞。
   - **一字多音（轉音／滑音）一律以簡譜圓滑線 `( ... )` 包裹**，讓 `jianpu-ly` 自動將單字掛載於圓滑線起始音符。**嚴禁在 `H:` 歌詞行輸出 `_`**（在 `jianpu-ly` 的 `H:` 模式中 `_` 會將兩個字黏在同一音符上，而非跳過延音音符）。
3. **方向 B 統一時間軸與對齊保護（`jianpu/vocal2midi_adapter.py` + `jianpu/timing_verifier.py`）**：
   - 人聲一律以 `Demucs` 分離後交由 `Xiantaidu/Vocal2Midi --quant-step 0` 抽取未量化音高音符，並以 `CPJKU/beat_this` 作為統一小節線與拍點基準（保留 SheetSage2 和弦與調性資訊）。
   - `timing_verifier.py` 內建 `regularize_downbeats()` 自動偵測並去除 `beat_this` 在抒情曲中偶發的半小節倍頻（如《我們的故事》113 半小節還原為 66 真實 4/4 小節），並以 `BeatGridMapper` 確保 `max_downbeat_drift_beats == 0.000`。
   - `vocal2midi_adapter.py` 內建曲末 ad-lib 拼音相似度防誤配修正（防止 `PinyinASR` 曲尾誤跳回第 1 句開頭）以及單句少 1 音符時的局部升格轉音／中點切分最長音符機制，確保每句 100% 不漏字且 `max_chars_per_note == 1`。
4. **防裁切每行 4 小節排版與全頁左右邊界程式化必檢（`jianpu/render_pdf.py`）**：
   - 預設 `--bars-per-line 4` 與左右 `10\mm` 邊界；當高密度 16 分音符／饒舌 4 小節樂句視覺權重超過 `34.0` 時，自動對稱拆為 **2 + 2 小節**防止超出 A4 右邊界。
   - **交件必檢事項**：不可只看第 1 頁，務必執行 `jianpu-guitar-engraver` Skill 內建的 PowerShell 像素掃描確認**所有渲染出的 PNG 頁面**均滿足 `left_margin >= 3.5%` 且 `right_margin >= 3.5%`（零裁切），並目視抽檢高密度副歌與曲末尾段。
5. **Colab 成本與穩定性規則（`colab/job_remote.py` / `supervise.py`）**：
   - `venv_lyrics` 維持兩段式 `cu126` 安裝避免 CUDA 12.8/12.6 ABI 衝突。
   - 多首歌曲務必以重複 `--input` 單次 Session 批次執行（5 首僅約 `0.09 CU`），並以 `--no-pdf` 交由本機 `verify_and_engrave_loop.py` 進行閉環排版。

---

## 三、新 Session 快速接手指令（皆為本機 0 CU）

```powershell
# 1. 驗證三技能與本機依賴是否就緒（0 CU）
.\.venv\Scripts\python.exe "C:\Users\user\.gemini\config\skills\song-to-jianpu-loop\scripts\run_song_to_jianpu_loop.py" --preflight

# 2. 跑完整單元測試（目前 24/24 PASS：lyrics_verifier + timing_verifier + direction_b_engine）
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# 3. 方向 B 單首執行完整閉環（16 分網格 + Vocal2Midi + beat_this + 3 重閘門 + 4 小節/行防裁切 PDF + PNG，~1 秒）
# （方向 B 前處理工具位於本機隔離環境 outputs\tools_dirb\）
.\.venv\Scripts\python.exe -m jianpu.verify_and_engrave_loop `
  --events outputs\run_batch5\results\if-normals-story\events.json `
  --official-lyrics inputs\if-normals-story.txt `
  --vocal-csv outputs\poc_direction_b\if-normals-story\vocal2midi_notes.csv `
  --asr-match-log outputs\poc_direction_b\if-normals-story\asr_match_log.txt `
  --beat-this-json outputs\poc_direction_b\if-normals-story\beat_this.json `
  --grid-subdivision 16 `
  --out-dir outputs\poc_direction_b\if-normals-story `
  --title "如果" --play-key C --difficulty easy --bars-per-line 4 `
  --copy-pdf-to outputs\C_easy_pdfs\如果_C調簡易吉他譜.pdf

# 4. 手動微調 .jly 歌詞/和弦後 1 秒重編 PDF + PNG
.\.venv\Scripts\python.exe -m jianpu.render_pdf path\to\song_C_easy.jly --output-dir path\to --bars-per-line 4 --png
```

---

## 四、後續可延伸方向（Next Steps）

- **精細微調個別歌曲**：
  - 《像魚一樣跳躍》原曲為 `Db` 大調，已以 `Capo 1` / `1=C` 輸出；若需針對特定段落手動潤飾音高或和弦，可直接編輯 `outputs\poc_direction_b\<song-id>\*_C_easy.jly` 後 1 秒重編 PDF。
  - 若需產出「標準彈唱版（`--difficulty standard`，保留 `maj7 / m7 / sus4`）」或「自動最佳 Capo 版（`--play-key "" --capo auto`）」，皆可直接用現有 `events.json` + `outputs\poc_direction_b\` 中繼檔在本機 0 CU 批次重出。
- **新歌批次轉譜**：將新歌 `.mp3` 與官方歌詞 `.txt` 放入 `inputs/`，Colab 跑一次 `SheetSage2` 取和弦／調性，再用本機 `outputs\tools_dirb\`（`Demucs` + `beat_this` + `Vocal2Midi`）與 `verify_and_engrave_loop.py` 0 CU 產出驗證版簡譜。

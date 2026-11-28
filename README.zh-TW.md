# leabook-music

**[English](./README.md)** | **[繁體中文](./README.zh-TW.md)**

端到端 **「歌曲音訊 → 數字簡譜＋吉他和弦＋繁體中文歌詞 PDF」** 自動轉譜與排版管線。

將任意 `.mp3` / `.wav` 歌曲自動轉為出版級、可手動微調的吉他彈唱簡譜，內建**最佳移調夾（Capo）自動計算**、**新手／標準／原曲三段和弦難度簡化**、**人聲八度自動置中**與**繁體中文逐字對齊**。

---

## 專案目的與設計理念

目前開源界沒有任何單一 AI 模型能直接從混音音訊一步產出「數字簡譜（1 2 3 4 5 6 7）＋吉他和弦＋中文歌詞」文件。現有工具多半只輸出五線譜（MusicXML）或只有歌詞與和弦（ChordPro）。

`leabook-music` 採用 **「雲端 GPU 轉譜 ＋ 本機 CPU 排版」兩段式架構**，兼顧辨識精度、低運算費用與後續手修彈性：

1. **階段一：Google Colab L4 雲端轉譜（透過 `colab` CLI 全自動監控與關機）**
   - 在 L4 GPU 上串接 `SheetSage2`（旋律／和弦／調性／拍號）＋ `Demucs`（人聲分離）＋ `WhisperX`（中文逐字對齊）。
   - 下載並完成 SHA-256 驗證後**立刻執行 `colab stop`**（實測一首 4 分鐘歌曲僅約 **0.16 CU**）。
2. **階段二：Windows / Linux 本機排版（0 CU、1 秒重編）**
   - 將結構化資料（`events.json` + `lyrics_chars.json`）轉成純文字可編輯的 `.jly` 檔。
   - 自動置中人聲八度、計算開放和弦比例最高的吉他 **Capo 格數**、依難度簡化和弦，最後透過 `jianpu-ly` + `GNU LilyPond` 產出出版級 PDF。
   - 日後只要修改 `.jly` 裡的錯字、和弦或 Capo 格數，本機 1 秒即可重出 PDF，完全不花 Colab 額度。

---

## 系統架構

```text
[歌曲音訊 .mp3/.wav (+ 選填繁體中文歌詞 .txt)]
                      │
                      ▼
┌──────────────────────────────────────────────────────────────────────┐
│  階段一：Google Colab L4（本地 supervise.py 監控、看門狗、強制關機）  │
│                                                                      │
│  • venv_sheetsage（鎖定 torch 2.8.0+cu126 + constraints）            │
│      m-a-p/SheetSage2 → events.json（調性/拍號/和弦/人聲主旋律）      │
│                         score.abc、chords.mid、melody_vocal.mid      │
│                                                                      │
│  • venv_lyrics（複用 UV_CACHE_DIR 裡的 torch 2.8.0+cu126 wheel）     │
│      Demucs (htdemucs) → 乾淨人聲 vocals.wav                         │
│      WhisperX (large-v3 + wav2vec2-zh-cn) + OpenCC 繁簡 1 對 1 映對  │
│                        → lyrics_chars.json（繁中逐字時間軸）          │
│                                                                      │
│  • 原子打包 .zip + SHA-256 驗證下載 → 立刻 `colab stop`              │
└──────────────────────────────────────────────────────────────────────┘
                      │
                      ▼  （以下皆為本機 CPU，0 CU、1 秒重編）
┌──────────────────────────────────────────────────────────────────────┐
│  階段二：本機簡譜與吉他排版引擎                                      │
│                                                                      │
│  • build_jianpu.py：首調簡譜轉換 ＋ 人聲中位數八度自動置中            │
│  • guitar_difficulty.py：最佳 Capo 計算（0..7 格）＋ 三段和弦簡化     │
│  • chord_mapper.py：標準／Harte 和弦 → LilyPond \chordmode           │
│  • render_pdf.py：jianpu-ly + GNU LilyPond + 繁中字型注入            │
│                                                                      │
│  產出：<song>_easy.pdf、*_standard.pdf、可編輯 .jly 與 PNG 預覽      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 核心特色

- **人聲與樂器分離**：直接採用 SheetSage2 的 `track == 0` 人聲旋律軌道，前奏／間奏自動跳過不誤貼歌詞。
- **繁體中文 1 對 1 強制對齊**：送入 `wav2vec2-zh-cn` 前以 `OpenCC` 做繁轉簡，對齊取得時間戳後再依字元索引還原為原始繁體中文，徹底解決繁體缺字（OOV）問題。
- **人聲八度自動置中**：依主旋律中位數自動挑選基準八度，讓主歌落在清爽的中音區 `1..7`，減少多餘的高低八度點。
- **吉他最佳 Capo 與三段難度簡化**：
  - `--capo auto`：依各和弦實際時長加權掃描 `Capo 0 ~ 7`，自動挑出開放和弦（`C, G, D, A, E, Am, Em, Dm`）比例最高的彈奏調（例如原曲 `1=A` 自動轉 `Capo 2 / Play G`，開放和弦比例可達 87%），下方首調簡譜數字完全不變。
  - `--difficulty easy | standard | original | both`：預設 `both` 會同時產出**新手簡易版（`_easy.pdf`）**與**標準彈唱版（`_standard.pdf`）**。
- **防版本衝突與穩定性工程**：
  - 雙隔離 `uv venv` ＋ 明確鎖定 `constraints_*.txt` ＋ 固定 WhisperX commit ＋ 共用 `UV_CACHE_DIR`（避免 `torchaudio` ABI 衝突與重複下載 2.5 GB PyTorch）。
  - 每個 venv 建置完即刻執行 `import + CUDA` 預檢（Preflight Check），異常時在下載大型權重前快速失敗。
  - 遠端強制 `MPLBACKEND=Agg`、`QT_QPA_PLATFORM=offscreen`；本機呼叫 `colab.exe` 自動清除 `PYTHONHOME`/`VIRTUAL_ENV` 避免 Windows SRE 衝突。
  - 採用 Detached 啟動、20 秒 GPU 心跳、雙重看門狗、CU 預算上限與 `finally` 強制關機。

---

## 目錄結構

```text
leabook-music/
├── colab/
│   ├── supervise.py          # 本地監控器（--dry-run / --smoke-test / 正式批次轉譜 + 強制關機）
│   ├── job_remote.py         # Colab L4 遠端啟動器（雙 uv venv + 20s heartbeat + 原子打包）
│   ├── run_sheetsage2.py     # venv #1：m-a-p/SheetSage2 轉譜
│   └── run_lyrics_align.py   # venv #2：Demucs + WhisperX + OpenCC 繁簡映對
├── jianpu/
│   ├── chord_mapper.py           # 標準／Harte 和弦 → LilyPond chordmode
│   ├── guitar_difficulty.py      # 吉他最佳 Capo 自動計算 ＋ 三段難度簡化 (easy/standard/original)
│   ├── lyrics_verifier.py        # 音符優先官方歌詞對齊（零漏字）＋ 100% 官方純度／逐句完整性閘門
│   ├── timing_verifier.py        # BeatGridMapper 真實小節線分段映射（0 漂移）＋ 拍點對齊驗證器
│   ├── build_jianpu.py           # events.json + lyrics_chars.json → .jly（支援 --official-lyrics / --capo）
│   ├── render_pdf.py             # .jly → .ly → .pdf / .png（固定每行 4 小節 + 繁中字型注入）
│   └── verify_and_engrave_loop.py # 一鍵閉環排版與三重自動驗證入口（0 CU）
├── docs/
│   └── TROUBLESHOOTING_AND_LOOP.md # 實戰問題紀錄、程式碼解方與三技能閉環架構
├── examples/
│   └── sample_tw.jly             # 16 小節繁體中文簡譜測試範例
├── tests/
│   ├── test_pipeline_offline.py
│   ├── test_lyrics_verifier.py
│   └── test_timing_verifier.py
├── inputs/                   # 放置你的 .mp3/.wav 音訊與選填 .txt 歌詞
└── outputs/                  # 產出結果（已加入 .gitignore）
```

---

## 快速開始

### 1. 本機環境安裝（Windows）

```powershell
# 安裝 GNU LilyPond
winget install --id LilyPond.LilyPond --exact

# 建立專案虛擬環境並安裝 jianpu-ly
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe jianpu-ly

# （使用 Colab L4 時）安裝並登入 google-colab-cli >= 0.8.0
uv tool install google-colab-cli
```

### 2. 本機離線測試（不開 Colab、0 CU）

```powershell
.venv\Scripts\python.exe tests\test_pipeline_offline.py
.venv\Scripts\python.exe colab\supervise.py --dry-run
```

### 3. Colab L4 開關機煙霧測試（確認 L4 正常後立刻關機，約 0.00 CU）

```powershell
.venv\Scripts\python.exe colab\supervise.py --smoke-test --workdir outputs\smoke_test
```

### 4. 正式轉譜（自動同時產出新手簡易版與標準彈唱版 PDF）

```powershell
# 把音訊放入 inputs/（若附上同名歌詞 .txt 可大幅提升歌詞精準度）
.venv\Scripts\python.exe colab\supervise.py `
  --input inputs\song.mp3 `
  --lyrics inputs\song.txt `
  --capo auto --difficulty both
```

### 5. 本機切換 Capo／難度或手修 `.jly` 後 1 秒重出 PDF（0 CU）

```powershell
# 免重跑 AI，直接在本機切換 Capo 或難度
.venv\Scripts\python.exe -m jianpu.build_jianpu `
  --events outputs\colab_run\results\song\events.json `
  --lyrics outputs\colab_run\results\song\lyrics_chars.json `
  --out outputs\colab_run\results\song\song_easy.jly `
  --title "歌名" --capo auto --difficulty easy --render-pdf --png

# 手動修改 .jly 歌詞／和弦／音符後重新編譯 PDF
.venv\Scripts\python.exe jianpu\render_pdf.py outputs\colab_run\results\song\song_easy.jly --output-dir outputs\colab_run\results\song --png
```

---

## 致謝與上游授權

- [m-a-p/SheetSage2](https://huggingface.co/m-a-p/SheetSage2)（CC BY-NC，商用前請留意上游授權條款）
- [Demucs](https://github.com/facebookresearch/demucs) 與 [WhisperX](https://github.com/m-bain/whisperx)
- [ssb22/jianpu-ly](https://github.com/ssb22/jianpu-ly) 與 [GNU LilyPond](https://lilypond.org/)

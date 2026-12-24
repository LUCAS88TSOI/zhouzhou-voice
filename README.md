# ZhouZhou Voice / 州州語音

Free, open-source Cantonese voice typing for Windows 10 and 11. Hold CapsLock, speak, and release: your words appear in the app you are using. Speech recognition runs on your own PC by default.

**[Download for Windows](https://github.com/LUCAS88TSOI/zhouzhou-voice-releases/releases/latest/download/zhouzhou-voice-latest-win64.zip)** (ZIP, about 400 MB) · [All versions](https://github.com/LUCAS88TSOI/zhouzhou-voice-releases/releases)

![Main window with recognized text in Cantonese, English and Mandarin](docs/images/main-window.png)

A small indicator shows that it is recording:

![Recording indicator](docs/images/recording.png)

- Recognizes Cantonese, Mandarin, English, Japanese and Korean, including mixed Chinese and English
- Writes Traditional Chinese by default
- [Local speech-to-text API](#local-cantonese-speech-to-text-api) that other apps and AI agents can call
- Custom hotwords for names and technical terms
- Optional LLM polishing through an OpenAI-compatible API. When it is on, the recognized text is sent to the provider you set.
- Optional cloud speech recognition through OpenRouter. It is off by default. When it is on, your audio is uploaded.
- Transcribes audio and video files to SRT, TXT or JSON

---

Windows 10／11 廣東話語音輸入工具，免費，原始碼公開。長按 CapsLock 說廣東話、普通話或英文，放開後文字即輸入到目前的程式。預設在本機識別，不需上網或登記帳號。舊名「CC語音」。

## 功能特色

- **本機識別**：預設在本機識別，不需要網路。可選 OpenRouter 雲端識別，開啟後音訊會上傳
- **多語言**：支援廣東話、普通話、英文、日文、韓文，可中英夾雜
- **自訂熱詞**：加入人名和專有名詞，提升識別準確率
- **LLM 潤色**（可選）：把口語改成書面語。開啟後，識別出的文字會傳送到你設定的服務商
- **文件轉錄**：拖放音訊或影片，輸出 SRT、TXT 或 JSON
- **本機 API**：其他程式和 AI 助手可調用[本機語音識別接口](#local-cantonese-speech-to-text-api)

## 快速開始

1. [下載最新版 ZIP](https://github.com/LUCAS88TSOI/zhouzhou-voice-releases/releases/latest/download/zhouzhou-voice-latest-win64.zip) 並解壓縮
2. 執行 `zhouzhou-voice.exe`，程式會縮到系統托盤（螢幕右下角時鐘旁）
3. 長按 CapsLock 說話，放開即輸入文字

Windows 如顯示安全提示，請看下方「常見問題」。

### 使用方式

| 操作 | 效果 |
|------|------|
| 長按 CapsLock + 說話 + 放開 | 語音轉文字，自動貼上 |
| 短按 CapsLock | 正常切換大小寫（不觸發語音） |
| 托盤右鍵 | 選單：設置、複製結果、文件轉錄、退出 |
| 托盤雙擊 | 打開主視窗（查看識別結果） |
| 拖放文件到主視窗 | 轉錄音視頻文件為字幕 |

---

## Local Cantonese speech-to-text API

ZhouZhou Voice can serve its speech recognition model to other apps and AI agents on the same PC, through an OpenAI-compatible endpoint. The server is off by default.

1. Open Settings and select the 語音識別 (speech recognition) tab.
2. Under 伺服器模式 (server mode), select 開放本機語音識別接口.
3. Save. The app restarts.

```powershell
curl.exe -F "file=@recording.wav" http://127.0.0.1:18765/v1/audio/transcriptions
```

The response is `{"text": "..."}`. Audio and video formats other than 16 kHz WAV are converted with FFmpeg, which the Windows download includes.

| Endpoint | Result |
|---|---|
| `POST /v1/audio/transcriptions` | Transcribes the `file` field. `response_format` can be `json` or `text`. Other formats return 400. |
| `GET /v1/models` | The model in use |
| `GET /health` | 200 when the model is ready, 503 when it is not |

- Not supported yet: SRT, timestamps, streaming, and the `model`, `language` and `prompt` fields.
- The server accepts connections from this PC only and does not check the API key.
- To use it in Spokenly, add an OpenAI Compatible provider with the URL `http://127.0.0.1:18765/v1` and any key.

繁體中文：在「設置」的「語音識別」分頁勾選「開放本機語音識別接口」並儲存，其他程式便可使用本機的廣東話模型。可同時保留 CapsLock 語音輸入；勾選「精簡模式」則只提供接口。

AI agents: see [AGENTS.md](AGENTS.md).

---

## 開發環境設置

### 系統需求

- Windows 10/11 (64-bit)
- Python 3.12+
- FFmpeg（文件轉錄功能需要）

### 安裝依賴

```bash
pip install -r requirements.txt
```

### 下載 ASR 模型

將 SenseVoice int8 模型放到 `models/sensevoice/`：
- `model.onnx` — SenseVoice int8 量化模型（約 229MB）。下載包內的檔名是 `model.int8.onnx`，請改名
- `tokens.txt` — 字典文件

模型來源：[sherpa-onnx SenseVoice 模型](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models)

### 開發模式啟動

```bash
python main.py
```

或使用啟動腳本：

```bash
start.bat
```

---

## 打包（Nuitka）

### 執行打包

```bash
build\build.bat
```

打包完成後輸出在 `dist\main.dist\`，build.bat 會自動複製模型文件。

### 打包結果

| 項目 | 數值 |
|------|------|
| exe 大小 | ~25 MB |
| dist 資料夾（含兩個 SenseVoice 模型） | ~740 MB |
| 編譯器 | MinGW64 gcc 14.2（Nuitka 自動下載） |

---

## 目錄結構

```
zhouzhou-voice/
├── main.py                 # 程式入口
├── start.bat               # 開發模式啟動腳本
├── requirements.txt        # Python 依賴清單
│
├── app/
│   ├── app.py              # 應用主類（串接所有模組）
│   └── lifecycle.py        # 生命週期管理
│
├── core/
│   ├── asr_engine.py       # sherpa-onnx SenseVoice 封裝
│   ├── asr_process.py      # ASR 子進程（multiprocessing）
│   ├── audio_recorder.py   # 麥克風錄音（sounddevice）
│   ├── model_catalog.py    # ASR 模型清單與元數據
│   ├── model_downloader.py # 模型下載工具
│   ├── recording_db.py     # 錄音歷史（SQLite）
│   └── text_processor.py   # 文字後處理（標點、空格、繁體）
│
├── hotword/
│   ├── defaults/           # 預設熱詞文件（只在原始碼執行時自動複製）
│   │   ├── hot.txt         # 廣東話預設熱詞（~130 個）
│   │   ├── hot-rule.txt    # 預設替換規則
│   │   └── hot-rectify.txt # 糾錯歷史範本
│   ├── phoneme.py          # 音素匹配（pypinyin）
│   ├── rules.py            # 規則替換（正則/等值）
│   ├── rectify.py          # 糾錯歷史
│   └── manager.py          # 熱詞管理器 + 文件監控
│
├── llm/
│   ├── builtin_key.py      # 內建金鑰佔位（免費額度已停用，需自行配置 API Key）
│   ├── provider.py         # LLM 服務商配置
│   ├── client.py           # OpenAI 兼容 API 客戶端
│   ├── processor.py        # LLM 處理 + 串流輸出
│   └── roles/              # 角色定義
│       ├── default.py      # 預設潤色
│       ├── writing_mode.py # 書面語模式
│       ├── translator.py   # 翻譯模式
│       ├── assistant.py    # 助手模式
│       ├── instruction_mode.py  # 指令模式
│       └── dev_mode.py     # 開發模式
│
├── gui/
│   ├── main_window.py      # 主視窗（QStackedWidget）
│   ├── tray_icon.py        # 系統托盤
│   ├── settings_panel.py   # 設定面板（6 頁籤，可嵌入）
│   ├── mic_test_dialog.py  # 麥克風測試對話框
│   ├── recording_indicator.py  # 錄音狀態指示
│   ├── update_dialog.py    # 自動更新對話框
│   └── widgets/            # 自訂 UI 組件
│       ├── shortcut_input.py    # 快捷鍵輸入
│       ├── provider_combo.py    # 服務商下拉
│       ├── asr_tab.py           # ASR 設定頁籤
│       ├── role_tab.py          # 角色設定頁籤
│       ├── hotword_tab.py       # 熱詞設定頁籤
│       ├── history_tab.py       # 錄音歷史頁籤
│       └── audio_player.py      # 音頻播放器
│
├── transcribe/
│   ├── file_transcriber.py # FFmpeg + 分段 ASR
│   └── srt_writer.py       # SRT/TXT/JSON 輸出
│
├── utils/
│   ├── logger.py           # 日誌系統
│   ├── config.py           # 配置管理器（JSON + dataclass）
│   ├── paths.py            # 統一路徑（APP_ROOT / MODELS_DIR / APP_VERSION）
│   ├── hotkey.py           # pynput 快捷鍵監聽
│   ├── keyboard.py         # 鍵盤模擬
│   ├── clipboard.py        # Win32 剪貼板
│   ├── startup.py          # 開機自啟管理
│   └── updater.py          # 自動更新檢測與下載
│
├── models/sensevoice/      # ASR 模型（不進 git）
├── assets/                 # 圖標資源
├── build/                  # 打包腳本
│   ├── build.bat           # Nuitka 打包腳本（唯一入口）
│   └── verify_build.py     # 打包後驗證腳本
├── dist/                   # 打包輸出（不進 git）
└── docs/                   # 文檔
    └── ARCHITECTURE.md     # 系統架構設計
```

---

## 配置

配置文件位置：`%APPDATA%\zhouzhou-voice\config.json`

首次啟動自動生成預設配置。可在托盤右鍵 → 設置 中修改：

- **快捷鍵** — 預設 CapsLock，可改為其他鍵
- **LLM 服務商** — 預設關閉，可選 OpenAI、Google、SiliconFlow、OpenRouter 或自定義服務，需自備 API Key
- **輸出選項** — 繁體/簡體、標點保留、自動換行等

---

## 技術棧

| 模組 | 技術 | 授權 |
|------|------|------|
| 語音識別 | sherpa-onnx + SenseVoice | Apache 2.0 |
| GUI | PySide6 (Qt) | LGPL v3 |
| 快捷鍵 | pynput | LGPL v3 |
| 錄音 | sounddevice | MIT |
| 打包 | Nuitka | Apache 2.0 |

---

## 常見問題

### Windows 顯示安全警告，或防毒軟件隔離檔案怎麼辦？

程式沒有代碼簽名，SmartScreen 會在首次執行時顯示警告。

1. 只從[發佈頁](https://github.com/LUCAS88TSOI/zhouzhou-voice-releases/releases/latest)下載，並核對頁面列出的 SHA-256：`certutil -hashfile zhouzhou-voice-latest-win64.zip SHA256`
2. 確認一致後，點擊「更多資訊」→「仍要執行」。
3. 檔案被隔離時，不要關閉防毒軟件，也不要加入排除清單。請到 [Issues](https://github.com/LUCAS88TSOI/zhouzhou-voice/issues) 回報版本號和偵測名稱。

---

## 贊助支持

州州語音免費開源，由業餘時間維護更新。如果佢幫到你，歡迎用 PayMe 請我飲杯咖啡 ☕，畀啲動力我繼續做落去 🙏

<a href="https://payme.hsbc/289b982f31514bdfafa7d3e597aa1ab2"><img src="assets/payme-qr.jpg" alt="PayMe 贊助 QR Code — Lucas Tsoi" width="240"></a>

👉 一鍵開啟：**[用 PayMe 贊助](https://payme.hsbc/289b982f31514bdfafa7d3e597aa1ab2)**　·　完全自願，多謝你嘅支持 ❤️

---

## AI 助手

- 使用或設定程式：[`AGENTS.md`](AGENTS.md)
- 開發：[`CLAUDE.md`](CLAUDE.md) 和 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## 文檔索引

| 文檔 | 用途 |
|------|------|
| `README.md` | 你正在看的這個 — 快速上手 |
| `CHANGELOG.md` | 版本更新日誌 |
| `CONTRIBUTING.md` | 貢獻指南（開發設置、測試、規範） |
| `AGENTS.md` | AI 助手使用及開發指引（英文） |
| `CLAUDE.md` | 專案總覽（架構、資料流、開發規則） |
| `docs/ARCHITECTURE.md` | 系統架構（模組設計、數據流） |
| `requirements.txt` | Python 依賴清單 |
| `build/build.bat` | Nuitka 打包腳本 |

---

## 授權 (License)

本專案以 **GNU AGPL-3.0-or-later** 授權，完整條款見 [`LICENSE`](LICENSE)。

AGPL-3.0 屬強 copyleft：若你修改本程式並對外提供服務（包含網路服務），須一併公開你的修改源碼。

> **開放核心（Open-Core）**：`llm/roles/` 內的 LLM 潤色提示詞為**開源 baseline**，可直接使用，也可在「設定 → 角色」中自行覆寫（覆寫內容存於 `%APPDATA%\zhouzhou-voice\config.json`，不進 repo）。專案維護者後續優化的提示詞版本可能以私有 overlay 形式發佈，不影響本開源版的完整可用性。

商業授權（雙許可）需求請聯絡專案維護者。

---

## 貢獻 (Contributing)

歡迎 Issue 與 Pull Request。送出前請：

1. 閱讀 `CLAUDE.md` 了解架構與開發規則
2. 確保 `pytest` 全部通過
3. 遵循專案風格：所有 GUI 更新經 `QMetaObject.invokeMethod()` 回主線程；config 用 `dataclasses.replace()`（frozen dataclass）；統一用 `logger` 而非 `print()`
4. commit message 採用 `<type>: <description>` 格式（feat / fix / refactor / docs / test / chore）

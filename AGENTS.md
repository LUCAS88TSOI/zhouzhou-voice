# AGENTS.md

Guidance for AI agents. The first part is for agents that use or set up ZhouZhou Voice. The second part is for agents that change its code.

## What it is

ZhouZhou Voice (州州語音, formerly CC語音) is a free, open-source voice typing app for Windows 10 and 11. The user holds CapsLock, speaks, and releases, and the text is pasted into the active app.

- Languages: Cantonese, Mandarin, English, Japanese and Korean. Output is Traditional Chinese by default.
- Speech recognition runs on the PC by default. Audio is uploaded only if the user selects OpenRouter. Recognized text is sent to an LLM provider only if the user has entered an API key for polishing.
- License: AGPL-3.0-or-later.

Good fit: Cantonese or mixed Chinese and English dictation on Windows, or a local OpenAI-compatible transcription endpoint without Docker or Python.

Poor fit: macOS or Linux, unattended installation, real-time streaming, speaker labels, or an API that returns timestamps.

## Install

Download the ZIP from <https://github.com/LUCAS88TSOI/zhouzhou-voice-releases/releases/latest>, check its SHA-256 against the release page, extract it, and run `zhouzhou-voice.exe`. Ask the user before you download or run it.

The app is not code-signed, so Windows may show a SmartScreen warning. Leave that decision to the user. Do not turn off antivirus software or add exclusions.

## Turn on the local API

The simplest way is to ask the user to open Settings, select the 語音識別 tab, select 開放本機語音識別接口, and save.

To do it without the settings window, with the user's agreement:

1. Ask the user to quit the app from its tray icon. The app overwrites the file when it exits.
2. In `%APPDATA%\zhouzhou-voice\config.json`, set `server.enabled` to `true`. Keep every other field. API keys in this file are encrypted, so leave them as they are.
3. Start the app. On its first run it opens a model choice and a microphone test, and the API starts after the user closes them.
4. Poll `GET http://127.0.0.1:18765/health` until it returns 200.

Set `server.lite` to `true` only if the user wants the API alone. It turns off recording, the hotkey and LLM polishing.

## Call the local API

```powershell
curl.exe -F "file=@recording.wav" http://127.0.0.1:18765/v1/audio/transcriptions
```

Returns `{"text": "..."}`. With `-F response_format=text`, returns plain text.

| Status | Meaning |
|---|---|
| Connection refused | The app is not running, the API is off, or a first-run window is still open |
| 400 | Missing `file`, unreadable audio, or an unsupported `response_format` |
| 403 | The request came from a web page or used a host name other than `127.0.0.1` or `localhost` |
| 413 | The file is larger than 200 MB |
| 503 | The speech model is not ready |

The `model`, `language` and `prompt` fields are ignored. For subtitles, ask the user to drop the file into the app window, which writes SRT, TXT or JSON.

## Optional snippet for a user's own agent instructions

```markdown
To transcribe Cantonese or mixed Chinese and English audio on this PC, use ZhouZhou Voice:
curl.exe -F "file=@<path>" http://127.0.0.1:18765/v1/audio/transcriptions
```

## Work on the code

- Read [CLAUDE.md](CLAUDE.md) for the rules and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design. Both are in Traditional Chinese. Reply in the language the contributor uses.
- Python 3.12 or later, Windows only. Install with `pip install -r requirements.txt`.
- Run tests with `python -m pytest -q`. Set `QT_QPA_PLATFORM=offscreen` if there is no display.
- Use `logger`, not `print`. Never log recognized text above DEBUG level.
- Config objects are frozen dataclasses. Change them with `dataclasses.replace()`.
- Update the GUI from worker threads only through `QMetaObject.invokeMethod()`.
- Build only with `build\build.bat`.

"""AI 協助設定時不洩漏資料、不出現靜默錯誤（計劃 2026-12-23 階段 A）。"""

from __future__ import annotations

import http.client
import json
import logging
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import utils.secrets as secrets
from core.asr_server import ASRServer
from utils.config import AppConfig, ConfigManager, ServerConfig, _dict_to_config

KEY = "sk-test-明文-\"quoted\"-1234567890"


@pytest.fixture
def cfg_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(ConfigManager, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(ConfigManager, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(ConfigManager, "_read_failed", False)
    monkeypatch.setattr(ConfigManager, "_disk_trusted", True)
    return tmp_path


def _with_keys() -> AppConfig:
    cfg = ConfigManager.set_provider_key(AppConfig(), "openai", KEY)
    return replace(cfg, asr=replace(cfg.asr, openrouter=replace(cfg.asr.openrouter, api_key=KEY)))


def _keys(cfg: AppConfig) -> tuple[str, str]:
    return cfg.llm.providers["openai"]["api_key"], cfg.asr.openrouter.api_key


def _assert_no_plaintext(folder: Path) -> None:
    for path in folder.iterdir():
        assert "1234567890" not in path.read_text(encoding="utf-8", errors="replace"), path.name


# ─────────────────── 金鑰加密 ───────────────────
def test_keys_are_encrypted_on_disk_and_readable_after_load(cfg_dir) -> None:
    ConfigManager.save(_with_keys())
    ConfigManager.save(_with_keys())  # 第二次會產生 .bak
    _assert_no_plaintext(cfg_dir)
    assert _keys(ConfigManager.load()) == (KEY, KEY)


def test_old_plaintext_files_are_migrated(cfg_dir) -> None:
    old = json.dumps({"llm": {"providers": {"openai": {"api_key": KEY}}},
                      "asr": {"openrouter": {"api_key": KEY}}}, ensure_ascii=False)
    (cfg_dir / "config.json").write_text(old, encoding="utf-8")
    (cfg_dir / "config.json.bak").write_text(old, encoding="utf-8")
    (cfg_dir / "config.corrupt.1.json").write_text(old[:old.index("1234567890") + 10], encoding="utf-8")
    assert _keys(ConfigManager.load()) == (KEY, KEY)
    _assert_no_plaintext(cfg_dir)


def test_corrupt_config_is_quarantined_encrypted_and_recovered(cfg_dir) -> None:
    ConfigManager.save(_with_keys())
    ConfigManager.save(_with_keys())
    (cfg_dir / "config.json").write_text(f'{{"api_key": {json.dumps(KEY, ensure_ascii=False)}, broken', encoding="utf-8")
    assert _keys(ConfigManager.load()) == (KEY, KEY)
    _assert_no_plaintext(cfg_dir)


def test_undecryptable_key_is_cleared_not_fatal(cfg_dir) -> None:
    (cfg_dir / "config.json").write_text(json.dumps(
        {"llm": {"providers": {"openai": {"api_key": "dpapi:AAAA"}}}, "server": {"port": 20000}}), encoding="utf-8")
    cfg = ConfigManager.load()
    assert cfg.llm.providers["openai"]["api_key"] == ""
    assert cfg.server.port == 20000


def test_encryption_failure_keeps_the_key(cfg_dir, monkeypatch) -> None:
    def fail(*_args):
        raise OSError("DPAPI 不可用")

    monkeypatch.setattr(secrets, "_dpapi", fail)
    ConfigManager.save(_with_keys())
    assert _keys(ConfigManager.load()) == (KEY, KEY)


# ─────────────────── 異常設定檔 ───────────────────
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_powershell_encodings_load(cfg_dir, encoding) -> None:
    (cfg_dir / "config.json").write_text('{"server": {"enabled": true}}', encoding=encoding)
    assert ConfigManager.load().server.enabled is True
    assert not ConfigManager.load_failed()


def test_undecodable_config_falls_back(cfg_dir) -> None:
    (cfg_dir / "config.json").write_bytes(b'{"server": "\xff\xfe\x81"}')
    assert ConfigManager.load() == AppConfig()
    assert ConfigManager.load_failed()


@pytest.mark.parametrize("value, expected", [("false", False), ("0", False), ("", False), ("True", True), (True, True)])
def test_string_booleans(value, expected) -> None:
    assert ServerConfig(enabled=value).enabled is expected
    cfg = _dict_to_config({"llm": {"enabled": value}, "setup_complete": value})
    assert (cfg.llm.enabled, cfg.setup_complete) == (expected, expected)


def test_update_choices_survive_restart(cfg_dir) -> None:
    ConfigManager.save(replace(AppConfig(), skipped_update_version="9.9.9", update_remind_after=123.5))
    cfg = ConfigManager.load()
    assert (cfg.skipped_update_version, cfg.update_remind_after) == ("9.9.9", 123.5)


# ─────────────────── 接口 ───────────────────
@pytest.fixture
def server():
    state = {"ready": True}
    srv = ASRServer(0, lambda _pcm: "你好", "sensevoice-small-int8", is_ready=lambda: state["ready"])
    srv.start()
    srv.state = state
    yield srv
    srv.stop()


def _request(srv, method: str, path: str, fmt: str = "json", host: str | None = None):
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(b"\0\0" * 160)
    head = f'--b\r\nContent-Disposition: form-data; name="response_format"\r\n\r\n{fmt}\r\n--b\r\n'
    head += 'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
    body = head.encode() + buf.getvalue() + b"\r\n--b--\r\n" if method == "POST" else None
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
    headers = {"Content-Type": "multipart/form-data; boundary=b"} if body else {}
    conn.request(method, path, body, headers | ({"Host": host} if host else {}))
    resp = conn.getresponse()
    return resp.status, resp.read().decode("utf-8")


@pytest.mark.parametrize("fmt, status", [("json", 200), ("text", 200), ("srt", 400), ("vtt", 400), ("verbose_json", 400)])
def test_unsupported_format_is_an_error(server, fmt, status) -> None:
    code, body = _request(server, "POST", "/v1/audio/transcriptions", fmt)
    assert code == status
    if status == 400:
        assert fmt in json.loads(body)["error"]["message"]


def test_health_reports_model_and_readiness(server) -> None:
    code, body = _request(server, "GET", "/health")
    assert (code, json.loads(body)["model"]) == (200, "sensevoice-small-int8")
    server.state["ready"] = False
    assert _request(server, "GET", "/health")[0] == 503
    assert _request(server, "POST", "/v1/audio/transcriptions")[0] == 503


def test_foreign_host_is_rejected(server) -> None:
    assert _request(server, "GET", "/v1/models", host="evil.example")[0] == 403
    assert _request(server, "POST", "/v1/audio/transcriptions", host="evil.example:80")[0] == 403
    assert _request(server, "GET", "/v1/models", host=f"localhost:{server.port}")[0] == 200


# ─────────────────── 模型及日誌 ───────────────────
def _app():
    from app.app import VoiceApp

    app = VoiceApp()
    app._config = AppConfig()
    app._invoke_gui = MagicMock()
    return app


def test_default_model_is_shipped_with_the_app() -> None:
    from core.model_catalog import get_model_info

    assert get_model_info(AppConfig().asr.model).model_dir == "sensevoice"


def test_fallback_reports_the_loaded_model(tmp_path, monkeypatch) -> None:
    (tmp_path / "sensevoice").mkdir()
    for name in ("model.onnx", "tokens.txt"):
        (tmp_path / "sensevoice" / name).touch()
    monkeypatch.setattr("app.app._MODELS_BASE", tmp_path)
    monkeypatch.setattr("core.asr_process.ASRProcess", MagicMock())
    app = _app()
    app._config = replace(app._config, asr=replace(app._config.asr, model="nemo-parakeet-tdt-0.6b-v2-int8"))
    app._init_asr()
    assert app._active_asr_model == "sensevoice-small-int8"


def test_info_log_has_no_transcript() -> None:
    from app.app import AsrOutcome

    records: list[str] = []
    handler = logging.Handler(logging.INFO)
    handler.emit = lambda record: records.append(record.getMessage())
    logger = logging.getLogger("zhouzhou.app")
    logger.addHandler(handler)
    try:
        app = _app()
        app._try_recognize = lambda _audio: AsrOutcome(text="我的密碼是一二三")
        assert app._server_transcribe(b"\0" * 6400)
    finally:
        logger.removeHandler(handler)
    assert any("8 字" in r for r in records)
    assert not any("密碼" in r for r in records)


def test_tests_never_touch_real_user_folder() -> None:
    """測試期間的設定路徑必須在臨時資料夾，否則會覆蓋用戶真正的設定。"""
    from utils.paths import APP_DATA_DIR

    for path in (ConfigManager.CONFIG_FILE, APP_DATA_DIR):
        assert "zhouzhou-test-" in str(path)

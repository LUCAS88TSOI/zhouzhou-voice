"""
伺服器模式：OpenAI 兼容嘅本機語音轉文字接口（俾 Spokenly 調用）。

驗證：
  1. POST /v1/audio/transcriptions（multipart file）→ {"text": ...}
  2. response_format=text → 純文字
  3. GET /v1/models → 列出模型
  4. 16kHz WAV 唔經 ffmpeg 直接解碼成 float32
  5. 缺 file / 未知路徑 / 識別失敗 → 正確 HTTP 錯誤碼
  6. 只綁 127.0.0.1
"""
from __future__ import annotations

import io
import json
import os
import sys
import urllib.error
import urllib.request
import uuid
import wave

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.asr_server import ASRServer, decode_audio  # noqa: E402


def _wav_bytes(samples: np.ndarray, rate: int = 16000, channels: int = 1) -> bytes:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    if channels == 2:
        pcm = np.repeat(pcm, 2)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _multipart(fields: dict, file_bytes: bytes | None) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        )
    if file_bytes is not None:
        parts.append(
            (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
             f'filename="audio.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
            + file_bytes + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


@pytest.fixture
def server():
    calls: list[bytes] = []

    def transcribe(pcm: bytes) -> str:
        calls.append(pcm)
        return "你好世界"

    srv = ASRServer(port=0, transcribe=transcribe, model_name="sensevoice")
    srv.start()
    srv.calls = calls
    yield srv
    srv.stop()


def _post(srv, fields, file_bytes):
    body, ctype = _multipart(fields, file_bytes)
    req = urllib.request.Request(
        f"http://127.0.0.1:{srv.port}/v1/audio/transcriptions",
        data=body, headers={"Content-Type": ctype, "Authorization": "Bearer x"},
    )
    return urllib.request.urlopen(req, timeout=10)


class TestDecodeAudio:
    def test_wav_16k_mono_decodes_without_ffmpeg(self, monkeypatch):
        import core.asr_server as mod
        monkeypatch.setattr(mod, "_ffmpeg_decode", lambda data: pytest.fail("唔應該用 ffmpeg"))
        samples = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
        out = np.frombuffer(decode_audio(_wav_bytes(samples)), dtype=np.float32)
        assert len(out) == 1600
        assert np.allclose(out, samples, atol=1e-3)

    def test_wav_stereo_is_mixed_down(self, monkeypatch):
        import core.asr_server as mod
        monkeypatch.setattr(mod, "_ffmpeg_decode", lambda data: pytest.fail("唔應該用 ffmpeg"))
        samples = np.full(800, 0.25, dtype=np.float32)
        out = np.frombuffer(decode_audio(_wav_bytes(samples, channels=2)), dtype=np.float32)
        assert len(out) == 800
        assert np.allclose(out, 0.25, atol=1e-3)

    def test_other_rate_falls_back_to_ffmpeg(self, monkeypatch):
        import core.asr_server as mod
        monkeypatch.setattr(mod, "_ffmpeg_decode", lambda data: b"FFMPEG")
        assert decode_audio(_wav_bytes(np.zeros(100, np.float32), rate=48000)) == b"FFMPEG"

    def test_non_wav_falls_back_to_ffmpeg(self, monkeypatch):
        import core.asr_server as mod
        monkeypatch.setattr(mod, "_ffmpeg_decode", lambda data: b"FFMPEG")
        assert decode_audio(b"\x00\x00\x00\x20ftypM4A ") == b"FFMPEG"


class TestEndpoints:
    def test_binds_loopback_only(self, server):
        assert server.host == "127.0.0.1"

    def test_transcription_returns_json_text(self, server):
        resp = _post(server, {"model": "whatever"}, _wav_bytes(np.zeros(1600, np.float32)))
        assert resp.status == 200
        assert json.loads(resp.read()) == {"text": "你好世界"}
        assert len(server.calls) == 1
        assert len(server.calls[0]) == 1600 * 4

    def test_response_format_text(self, server):
        resp = _post(server, {"response_format": "text"}, _wav_bytes(np.zeros(160, np.float32)))
        assert resp.read().decode("utf-8") == "你好世界"

    def test_path_without_v1_also_works(self, server):
        body, ctype = _multipart({}, _wav_bytes(np.zeros(160, np.float32)))
        req = urllib.request.Request(
            f"http://127.0.0.1:{server.port}/audio/transcriptions",
            data=body, headers={"Content-Type": ctype},
        )
        assert json.loads(urllib.request.urlopen(req, timeout=10).read())["text"] == "你好世界"

    def test_missing_file_is_400(self, server):
        with pytest.raises(urllib.error.HTTPError) as exc:
            _post(server, {"model": "x"}, None)
        assert exc.value.code == 400

    def test_browser_origin_is_rejected(self, server):
        body, ctype = _multipart({}, _wav_bytes(np.zeros(160, np.float32)))
        req = urllib.request.Request(
            f"http://127.0.0.1:{server.port}/v1/audio/transcriptions", data=body,
            headers={"Content-Type": ctype, "Origin": "https://evil.example"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req, timeout=5)
        assert exc.value.code == 403
        assert server.calls == []

    def test_unknown_path_is_404(self, server):
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{server.port}/nope", timeout=5)
        assert exc.value.code == 404

    def test_models_endpoint(self, server):
        data = json.loads(urllib.request.urlopen(
            f"http://127.0.0.1:{server.port}/v1/models", timeout=5).read())
        assert data["object"] == "list"
        assert data["data"][0]["id"] == "sensevoice"

    def test_transcribe_failure_is_500_with_message(self):
        def boom(pcm: bytes) -> str:
            raise RuntimeError("ASR 未就緒")

        srv = ASRServer(port=0, transcribe=boom, model_name="m")
        srv.start()
        try:
            with pytest.raises(urllib.error.HTTPError) as exc:
                _post(srv, {}, _wav_bytes(np.zeros(160, np.float32)))
            assert exc.value.code == 500
            assert "ASR 未就緒" in json.loads(exc.value.read())["error"]["message"]
        finally:
            srv.stop()

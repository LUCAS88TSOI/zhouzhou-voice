"""
州州語音 - 本機 OpenAI 兼容 ASR 接口（伺服器模式）

俾 Spokenly 等支援「OpenAI Compatible」供應商嘅 App 調用本機 sherpa-onnx 模型。
只綁 127.0.0.1，唔驗證 Key（本機用）。

    POST /v1/audio/transcriptions  multipart(file, response_format?) → {"text": ...}
        response_format 只支援 json、text，其他回 400（不可靜默回錯格式）
    GET  /v1/models                → {"object": "list", "data": [{"id": <model>}]}
    GET  /health                   → 200 {"status": "ok", ...}；模型未就緒回 503

用法：
    srv = ASRServer(port=18765, transcribe=fn, model_name="sensevoice")
    srv.start(); ...; srv.stop()
"""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
import threading
import wave
from collections.abc import Callable
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from utils.logger import get_logger
from utils.paths import APP_VERSION

logger = get_logger("asr_server")

SAMPLE_RATE = 16000
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
_TRANSCRIBE_PATHS = ("/v1/audio/transcriptions", "/audio/transcriptions")
_MODELS_PATHS = ("/v1/models", "/models")
_RESPONSE_FORMATS = ("json", "text")
_LOCAL_HOSTS = {"127.0.0.1", "localhost"}


# ─── 音頻解碼 ──────────────────────────────────────────────

def _ffmpeg_decode(data: bytes) -> bytes:
    """任意格式 → 16kHz mono float32（經暫存檔，m4a 等需要 seek）。"""
    from transcribe.file_transcriber import _get_creation_flags, resolve_ffmpeg_path

    exe = resolve_ffmpeg_path()
    if exe is None:
        raise RuntimeError("FFmpeg 不可用，只支援 16kHz WAV")
    with tempfile.TemporaryDirectory(prefix="zzv-") as tmp:
        src = Path(tmp) / "input"
        src.write_bytes(data)
        result = subprocess.run(
            [exe, "-v", "error", "-i", str(src), "-f", "f32le", "-ac", "1",
             "-ar", str(SAMPLE_RATE), "-"],
            capture_output=True, timeout=120, creationflags=_get_creation_flags(),
        )
    if result.returncode != 0:
        raise ValueError(f"音頻解碼失敗: {result.stderr.decode('utf-8', 'replace')[:200]}")
    return result.stdout


def decode_audio(data: bytes) -> bytes:
    """上傳音檔 → 16kHz mono float32 PCM bytes。16kHz 16-bit WAV 唔經 ffmpeg。"""
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(data)) as w:
                if w.getframerate() == SAMPLE_RATE and w.getsampwidth() == 2:
                    ch = w.getnchannels()
                    pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
                    mono = pcm.reshape(-1, ch).mean(axis=1) if ch > 1 else pcm
                    return (mono.astype(np.float32) / 32768.0).tobytes()
        except (wave.Error, EOFError, ValueError) as err:
            logger.debug("WAV 快速解碼失敗，改用 ffmpeg: %s", err)
    return _ffmpeg_decode(data)


def _parse_multipart(content_type: str, body: bytes) -> dict[str, bytes]:
    """解析 multipart/form-data → {欄位名: 內容}。"""
    msg = BytesParser(policy=HTTP).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body
    )
    if not msg.is_multipart():
        return {}
    return {
        part.get_param("name", header="content-disposition"): part.get_payload(decode=True) or b""
        for part in msg.iter_parts()
        if part.get_param("name", header="content-disposition")
    }


# ─── HTTP 伺服器 ───────────────────────────────────────────

class ASRServer:
    """本機 OpenAI 兼容語音轉文字伺服器（背景線程）。"""

    host = "127.0.0.1"

    def __init__(
        self, port: int, transcribe: Callable[[bytes], str], model_name: str,
        is_ready: Callable[[], bool] = lambda: True,
    ) -> None:
        self._transcribe = transcribe
        self._model_name = model_name
        self._is_ready = is_ready
        self._httpd = ThreadingHTTPServer((self.host, port), self._make_handler())
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return self._httpd.server_address[1]

    def set_model_name(self, model_name: str) -> None:
        """模型切換完成後更新本機接口嘅模型清單。"""
        self._model_name = model_name

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, name="asr-server", daemon=True,
        )
        self._thread.start()
        logger.info("ASR 伺服器已啟動: http://%s:%d/v1", self.host, self.port)

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        logger.info("ASR 伺服器已停止")

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                logger.debug("HTTP " + fmt, *args)

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code: int, obj: dict) -> None:
                self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8")

            def _error(self, code: int, message: str) -> None:
                self._json(code, {"error": {"message": message, "type": "invalid_request_error"}})

            def _host_ok(self) -> bool:
                """網頁可用 DNS rebinding 把自己的網域指向 127.0.0.1，所以要核對 Host。"""
                host = self.headers.get("Host")
                if host is None or host.rsplit(":", 1)[0].lower() in _LOCAL_HOSTS:
                    return True
                self._error(403, "Host is not allowed")
                return False

            def do_GET(self) -> None:  # noqa: N802
                if not self._host_ok():
                    return
                if self.path.rstrip("/") == "/health":
                    ready = server._is_ready()
                    self._json(200 if ready else 503, {
                        "status": "ok" if ready else "model_not_ready",
                        "model": server._model_name, "version": APP_VERSION,
                    })
                elif self.path.rstrip("/") in _MODELS_PATHS:
                    self._json(200, {"object": "list", "data": [
                        {"id": server._model_name, "object": "model", "owned_by": "zhouzhou-voice"},
                    ]})
                else:
                    self._error(404, "Not found")

            def do_POST(self) -> None:  # noqa: N802
                if not self._host_ok():
                    return
                if self.path.split("?")[0].rstrip("/") not in _TRANSCRIBE_PATHS:
                    self._error(404, "Not found")
                    return
                # 瀏覽器跨站請求一定帶 Origin；原生 App（Spokenly）唔會。
                # 拒絕佢，防止任何網頁偷偷 POST 去 127.0.0.1 食 CPU。
                if self.headers.get("Origin"):
                    self._error(403, "Browser requests are not allowed")
                    return
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = 0
                if length <= 0 or length > MAX_UPLOAD_BYTES:
                    self._error(413 if length > 0 else 400, "Invalid upload size")
                    return
                fields = _parse_multipart(
                    self.headers.get("Content-Type", ""), self.rfile.read(length),
                )
                audio = fields.get("file")
                if not audio:
                    self._error(400, "Missing 'file' field")
                    return
                fmt = (fields.get("response_format") or b"json").decode("utf-8", "replace").strip()
                if fmt not in _RESPONSE_FORMATS:
                    self._error(400, f"Unsupported response_format '{fmt}'. Supported: json, text")
                    return
                if not server._is_ready():
                    self._json(503, {"error": {"message": "Speech model is not ready", "type": "server_error"}})
                    return
                try:
                    text = server._transcribe(decode_audio(audio))
                except ValueError as err:
                    self._error(400, str(err))
                    return
                except Exception as err:
                    logger.error("伺服器識別失敗: %s", err, exc_info=True)
                    self._json(500, {"error": {"message": str(err), "type": "server_error"}})
                    return
                if fmt == "text":
                    self._send(200, text.encode("utf-8"), "text/plain; charset=utf-8")
                else:
                    self._json(200, {"text": text})

        return Handler

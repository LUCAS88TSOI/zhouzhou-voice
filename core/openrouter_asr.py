"""OpenRouter 語音轉文字，沿用本機 ASR 嘅請求同回應格式。"""

from __future__ import annotations

import base64
import io
import json
import os
import time
import wave
from collections.abc import Callable

import certifi
import numpy as np
import urllib3

from core.asr_process import ASRRequest, ASRResponse
from utils.config import OpenRouterASRConfig

OPENROUTER_TRANSCRIPTIONS_URL = "https://openrouter.ai/api/v1/audio/transcriptions"
OPENROUTER_SEGMENT_SECONDS = 30.0
OPENROUTER_TIMEOUT = 65.0
_POOL = urllib3.PoolManager(cert_reqs="CERT_REQUIRED", ca_certs=certifi.where())
_HTTP_ERRORS = {
    400: "模型拒絕音訊，請檢查雲端語音模型 ID 或換另一個轉錄模型",
    401: "API Key 無效，請檢查語音識別設定",
    402: "OpenRouter 帳戶餘額不足",
    403: "API Key 未獲授權使用此模型",
    404: "找不到轉錄模型或未有可用供應商，請檢查雲端語音模型 ID",
    413: "音訊超過供應商接收上限",
    429: "請求太頻密或已達用量上限，請稍後再試",
}


class OpenRouterASRError(RuntimeError):
    """可安全顯示嘅雲端轉錄錯誤。"""


class OpenRouterASR:
    """將一段 float32 PCM 轉成 WAV，再送往專用轉錄接口。"""

    is_running = True
    is_idle = False

    def __init__(self, config: OpenRouterASRConfig) -> None:
        self._model = config.model
        self._api_key = config.api_key or os.getenv("OPENROUTER_API_KEY", "").strip()

    def send_and_wait(
        self,
        request: ASRRequest,
        timeout: float = OPENROUTER_TIMEOUT,
        should_cancel: Callable[[], bool] | None = None,
    ) -> ASRResponse:
        if should_cancel is not None and should_cancel():
            raise InterruptedError
        if not self._api_key:
            raise OpenRouterASRError("請喺「語音識別」填寫 OpenRouter API Key")
        if any(not "!" <= char <= "~" for char in self._api_key):
            raise OpenRouterASRError("OpenRouter API Key 格式無效")

        started = time.monotonic()
        samples = np.frombuffer(request.audio_data, dtype="<f4")
        if not samples.size:
            return ASRResponse(task_id=request.task_id)
        pcm = (np.clip(np.nan_to_num(samples), -1.0, 1.0) * 32767).astype("<i2")
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wav:
            wav.setparams((1, 2, request.sample_rate, 0, "NONE", "not compressed"))
            wav.writeframes(pcm.tobytes())
        body = json.dumps({
            "model": self._model,
            "input_audio": {
                "data": base64.b64encode(wav_buffer.getvalue()).decode("ascii"),
                "format": "wav",
            },
        }).encode("utf-8")
        if should_cancel is not None and should_cancel():
            raise InterruptedError

        try:
            response = _POOL.request(
                "POST", OPENROUTER_TRANSCRIPTIONS_URL,
                body=body,
                headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                timeout=urllib3.Timeout(total=min(timeout, OPENROUTER_TIMEOUT), connect=5.0),
                retries=False,
                redirect=False,
            )
        except urllib3.exceptions.TimeoutError:
            raise TimeoutError("OpenRouter 語音識別逾時") from None
        except (urllib3.exceptions.HTTPError, OSError):
            raise OpenRouterASRError("無法連線到 OpenRouter，請檢查網絡") from None

        if should_cancel is not None and should_cancel():
            raise InterruptedError
        if response.status != 200:
            hint = _HTTP_ERRORS.get(response.status, "OpenRouter 服務暫時未能完成請求")
            raise OpenRouterASRError(f"{hint}（HTTP {response.status}）")
        try:
            data = json.loads(response.data)
        except ValueError:
            raise OpenRouterASRError("OpenRouter 回傳無效嘅轉錄結果") from None
        text = data.get("text") if isinstance(data, dict) else None
        if not isinstance(text, str):
            raise OpenRouterASRError("OpenRouter 回應缺少轉錄文字")
        return ASRResponse(
            task_id=request.task_id, text=text.strip(),
            duration=samples.size / request.sample_rate,
            recognition_seconds=time.monotonic() - started,
        )

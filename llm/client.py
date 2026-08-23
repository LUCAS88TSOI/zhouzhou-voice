"""
州州語音 - OpenAI 兼容 API 客戶端

使用 urllib3 連線池與任何 OpenAI 兼容端點通信。
支援串流（SSE）和非串流兩種模式。

設計原則：
- 連線池重用：同一 host 的請求復用 TCP+TLS 連線，省去重複握手
- 不可變輸入：ProviderInfo 是 frozen dataclass
- 容錯優先：所有錯誤被捕獲並記錄，永遠不會崩潰調用方
"""

from __future__ import annotations

import json
import socket
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import certifi
import urllib3

from llm.provider import ProviderInfo
from utils.logger import get_logger
from utils.secrets import redact, safe_url

logger = get_logger("llm.client")

# ─── 常數 ──────────────────────────────────────────────────

_DEFAULT_TIMEOUT: int = 30
_SSE_DONE_SENTINEL: str = "[DONE]"
_CHAT_COMPLETIONS_PATH: str = "/chat/completions"

# 串流總時長硬上限（最後防線）：read timeout 只約束「單次 socket read」，
# 服務商持續送 keep-alive 心跳時每次 read 都成功，總時長可以無限拉長。
# 呼叫端冇傳 should_stop（或用戶把 polish_timeout 設成 0=不限制）時，冇呢個
# 上限就會永遠卡死。取 read timeout 的倍數並設地板值，確保絕對唔會誤殺正常
# 長輸出（實測正常潤色 2–10s、檔案轉譯逐段數十秒）。
_STREAM_BUDGET_FACTOR: float = 10.0
_STREAM_BUDGET_FLOOR: float = 180.0
# 絕對天花板：手改 config 把 polish_timeout 設成 3600 時，倍數會令硬上限
# 放大到幾十小時，等於冇上限。任何情況下單次串流唔應該超過 5 分鐘。
_STREAM_BUDGET_CEILING: float = 300.0

# 逐塊讀取的大小，以及回應長度上限（惡意／故障端點可以無視 max_tokens，
# 持續送 bytes 令記憶體線性增長）
_SSE_READ_CHUNK_BYTES: int = 4096
_MAX_SSE_LINE_BYTES: int = 1 << 20      # 單行 1MB
_MAX_SSE_TOTAL_BYTES: int = 64 << 20    # 整個回應 64MB

# 全局連線池（所有 LLMClient 共享，重用 TCP+TLS 連線）
_POOL_MANAGER: urllib3.PoolManager = urllib3.PoolManager(
    num_pools=4,       # 最多 4 個不同 host 的連線池
    maxsize=2,         # 每個 host 最多 2 個持久連線
    retries=False,     # 不自動重試（LLM 請求不適合重試）
    timeout=urllib3.Timeout(connect=10, read=_DEFAULT_TIMEOUT),
    cert_reqs="CERT_REQUIRED",  # 強制 SSL 證書驗證
    ca_certs=certifi.where(),   # 使用 certifi 的根憑證
)


# ─── 請求/回應結構 ─────────────────────────────────────────

@dataclass(frozen=True)
class ChatRequest:
    """
    封裝一次 Chat Completion 請求的所有參數（不可變）。

    Attributes:
        messages:            對話訊息列表
        model:               模型名稱
        temperature:         採樣溫度
        max_tokens:          最大輸出 token 數
        stream:              是否串流回應
        top_p:               核採樣參數（None = 不發送）
        frequency_penalty:   頻率懲罰（None = 不發送）
        presence_penalty:    存在懲罰（None = 不發送）
        do_sample:           是否採樣（None = 不發送）
        provider_key:        服務商鍵名（容錯重試用）
    """

    messages: tuple[dict[str, str], ...]
    model: str
    temperature: float
    max_tokens: int
    stream: bool = True
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    do_sample: bool | None = None
    provider_key: str = ""
    # A（逃生門）＋ B（思考深度）合成嘅額外參數，直接合併入 payload，
    # 可覆蓋上方內建參數（用戶明示指細控制權交畀佢）。
    extra_params: dict[str, Any] = field(default_factory=dict)

    _OPTIONAL_PARAMS: tuple[str, ...] = (
        "top_p", "frequency_penalty", "presence_penalty", "do_sample",
    )
    # 結構性 key 唔可以畀 A（逃生門）覆蓋——{"stream": false} 會令程式收到
    # 非串流但照解析 SSE，輸出靜默空白。temperature/max_tokens 等先係
    # 「生成參數」，先至係逃生門嘅合法範圍。
    _STRUCTURAL_KEYS: frozenset[str] = frozenset({"model", "messages", "stream"})

    def to_payload(self, exclude: frozenset[str] | None = None) -> dict[str, Any]:
        """轉為 API 請求的 JSON body，可排除指定可選參數。"""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(self.messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": self.stream,
        }
        skip = exclude or frozenset()
        for name in self._OPTIONAL_PARAMS:
            if name in skip:
                continue
            value = getattr(self, name)
            if value is not None:
                payload[name] = value
        # 額外參數最後合併——A 逃生門有權覆蓋內建（例如用戶指明 temperature）。
        # 但結構性 key（model/messages/stream）停用，避免破壞串流契約。
        for name, value in self.extra_params.items():
            if name in skip or name in self._STRUCTURAL_KEYS:
                continue
            payload[name] = value
        # 剝除（exclude）要**無條件**套用——唔可以只跳過 optional/extra，否則
        # A 覆蓋咗內建 temperature 後，exclude={"temperature"} 重試仍會送出內建
        # 值，實際並冇剝走（reviewer 揪出）。
        for name in skip:
            payload.pop(name, None)
        return payload


@dataclass(frozen=True)
class ChatResponse:
    """
    非串流模式的回應結構（不可變）。

    Attributes:
        content:       模型回覆文字
        total_tokens:  消耗的 token 總數
        finish_reason: 結束原因（如 "stop"、"length"）
    """

    content: str
    total_tokens: int
    finish_reason: str


# ─── 客戶端 ────────────────────────────────────────────────

class LLMClient:
    """
    OpenAI 兼容 API 客戶端（使用 urllib3 連線池）。

    支援任何遵循 OpenAI Chat Completions API 格式的端點，
    包括 SiliconFlow、DeepSeek、Groq 等。

    連線池在模組層級共享，同一 host 的請求復用 TCP+TLS 連線，
    省去每次 100-300ms 的握手開銷。

    用法::

        client = LLMClient(provider, temperature=0.3, max_tokens=1024)

        # 串流模式
        for chunk in client.chat(messages, stream=True):
            print(chunk, end="")

        # 非串流模式
        result = client.chat_sync(messages)
    """

    def __init__(
        self,
        provider: ProviderInfo,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        do_sample: bool = True,
        timeout: int = _DEFAULT_TIMEOUT,
        thinking_params: dict[str, Any] | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> None:
        self._provider = provider
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._top_p = top_p
        self._frequency_penalty = frequency_penalty
        self._presence_penalty = presence_penalty
        self._do_sample = do_sample
        self._timeout = timeout
        self._thinking_params = dict(thinking_params or {})
        self._extra_params = dict(extra_params or {})
        self._endpoint = self._build_endpoint(provider.api_url)
        # iter 3 Bug C：`_param_warnings` 維持存在僅作為 deprecated 相容層
        # （舊呼叫者讀 client.param_warnings），但新的 chat_with_warnings /
        # chat_sync_with_warnings API 各自用獨立 list 收集，避免跨 thread 污染。
        self._param_warnings: list[str] = []

        # 預建構 headers（每次請求重用）
        self._headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {provider.api_key}",
        }

        logger.info(
            "LLMClient 初始化: endpoint=%s, model=%s, temp=%.2f, max_tokens=%d",
            safe_url(self._endpoint),
            provider.model,
            temperature,
            max_tokens,
        )

    @property
    def param_warnings(self) -> list[str]:
        """上次請求中被移除的參數警告。"""
        return list(self._param_warnings)

    # ─── 公開方法 ──────────────────────────────────────────

    def chat(
        self,
        messages: list[dict[str, str]],
        stream: bool = True,
    ) -> Generator[str, None, None]:
        """
        串流模式：逐 chunk 產生模型回覆文字。

        iter 3 Bug C：此方法為向後相容包裝；新程式碼應使用
        `chat_with_warnings()` 取得 per-call warnings，避免跨 thread 污染。

        Args:
            messages: 對話訊息列表
            stream:   是否串流（預設 True）

        Yields:
            模型回覆的文字片段

        Raises:
            RuntimeError: HTTP 請求失敗、超時或解析錯誤時拋出，包含具體原因
        """
        gen, warnings = self.chat_with_warnings(messages, stream=stream)
        # 向後相容：warnings 同步寫回 instance state（舊呼叫者讀 param_warnings）
        self._param_warnings = warnings
        yield from gen

    def chat_with_warnings(
        self,
        messages: list[dict[str, str]],
        stream: bool = True,
        meta: dict[str, Any] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[Generator[str, None, None], list[str]]:
        """
        串流模式 per-call 版本：返回 (generator, warnings_list)。

        warnings_list 是此次呼叫專屬的 list，不存 instance state，
        多 thread 並發呼叫互不污染。

        容錯重試：若 HTTP 400 錯誤，自動移除不支援的可選參數後重試一次；
        重試時的警告會 append 到返回的 warnings_list。

        Args:
            meta: 若給定，generator 耗盡後會寫入 meta["finish_reason"]，
                  讓呼叫端能偵測 max_tokens 截斷。
            should_stop: 若給定，逐 SSE 行檢查（包括 keep-alive／註解行）。
                  部分服務商在正式輸出前會持續送心跳行防止代理逾時斷線；
                  若只喺「收到內容 chunk」後才檢查逾時，這類心跳會令
                  should_stop 永遠冇機會被檢查，polish_timeout 形同虛設
                  （逐次 socket read 都喺 read timeout 內完成，唔會拋例外）。
                  逾時中止時會在 meta["stopped"] 標記 True（此標記內部一律
                  可用，即使呼叫端冇傳 meta 亦然，只係唔會反映到呼叫端）。
                  會逐 SSE 行呼叫（頻率約等於心跳行數），必須夠輕量、無副
                  作用、唔可以拋例外（拋出會被當成串流解析錯誤處理）。

        Returns:
            (generator, warnings_list)
            - generator: 逐 chunk yield 文字
            - warnings_list: 本次呼叫的警告（由此函數主動 append）

        Raises:
            RuntimeError: HTTP 請求失敗、超時或解析錯誤時拋出
        """
        warnings: list[str] = []
        gen = self._stream_chat_impl(messages, stream, warnings, meta, should_stop)
        return gen, warnings

    def _stream_chat_impl(
        self,
        messages: list[dict[str, str]],
        stream: bool,
        warnings: list[str],
        meta: dict[str, Any] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Generator[str, None, None]:
        """內部實作：串流 chat，把警告 append 到外部傳入的 list。"""
        request = self._build_chat_request(messages, stream)

        headers = {
            **self._headers,
            "Accept": "text/event-stream",
        }
        payload = json.dumps(request.to_payload()).encode("utf-8")

        try:
            response = _POOL_MANAGER.urlopen(
                "POST",
                self._endpoint,
                body=payload,
                headers=headers,
                preload_content=False,  # 串流：不預載全部內容
                timeout=urllib3.Timeout(
                    connect=10,
                    read=self._timeout,
                ),
            )
        except urllib3.exceptions.ReadTimeoutError:
            # 唔好講成「網路連線失敗」—— 呢個 case 網路完全冇事，係服務商
            # 遲遲未送 HTTP header（模型排隊／推理中）。舊訊息令用戶去查網路
            # 同 API Key，查極都查唔到（2026-08-23 用戶回報）。
            msg = _slow_provider_msg(self._timeout)
            logger.error(msg)
            raise RuntimeError(msg)
        except urllib3.exceptions.HTTPError as err:
            msg = redact(f"網路連線失敗：{err}", self._provider.api_key)
            logger.error(msg)
            raise RuntimeError(msg)
        except (socket.timeout, TimeoutError):
            msg = f"連線逾時（{self._timeout} 秒）"
            logger.error(msg)
            raise RuntimeError(msg)

        # HTTP 400 → 容錯重試（移除不支援的可選參數）
        if response.status == 400:
            error_body = self._read_response_body(response)
            response.release_conn()
            excluded = self._identify_unsupported_params(request, error_body)
            if excluded:
                for p in sorted(excluded):
                    warnings.append(f"已自動移除參數 {p}（服務商不支援）")
                logger.warning("容錯重試：移除參數 %s", excluded)
                retry_payload = json.dumps(request.to_payload(exclude=excluded)).encode("utf-8")
                try:
                    response = _POOL_MANAGER.urlopen(
                        "POST",
                        self._endpoint,
                        body=retry_payload,
                        headers=headers,
                        preload_content=False,
                        timeout=urllib3.Timeout(connect=10, read=self._timeout),
                    )
                except urllib3.exceptions.HTTPError as err:
                    msg = redact(f"網路連線失敗：{err}", self._provider.api_key)
                    logger.error(msg)
                    raise RuntimeError(msg)
                except (socket.timeout, TimeoutError):
                    msg = f"連線逾時（{self._timeout} 秒）"
                    logger.error(msg)
                    raise RuntimeError(msg)

        # 檢查 HTTP 狀態碼
        if response.status != 200:
            body = self._read_response_body(response)
            body = redact(body, self._provider.api_key)
            response.release_conn()

            if response.status == 401:
                msg = "API Key 無效（HTTP 401）"
            elif response.status == 403:
                msg = "權限不足（HTTP 403）"
            elif response.status == 404:
                msg = f"API 端點不存在（HTTP 404）：{safe_url(self._endpoint)}"
            elif response.status == 429:
                msg = "請求過於頻繁或配額用盡（HTTP 429）"
            elif response.status >= 500:
                msg = f"伺服器錯誤（HTTP {response.status}）"
            else:
                msg = f"HTTP {response.status} 錯誤：{body[:200]}"

            logger.error(msg)
            raise RuntimeError(msg)

        # 內部永遠有 meta 可寫：呼叫端冇傳 meta 時都要知道「係咪逾時中止」，
        # 否則 finally 判斷唔到要 close() 定 release_conn()（code review MEDIUM）。
        # 有傳 meta 時 _local_meta 就係同一個物件，寫入照舊會反映到呼叫端。
        _local_meta: dict[str, Any] = meta if meta is not None else {}
        # 最後防線：即使呼叫端完全冇傳 should_stop，串流總時長仍受硬上限約束
        deadline = time.monotonic() + min(
            max(self._timeout * _STREAM_BUDGET_FACTOR, _STREAM_BUDGET_FLOOR),
            _STREAM_BUDGET_CEILING,
        )
        completed = False
        try:
            yield from self._parse_sse_stream(
                response, _local_meta, should_stop, deadline,
            )
            completed = True
        except Exception as err:
            msg = f"串流解析錯誤：{err}"
            logger.error(msg)
            raise RuntimeError(msg)
        finally:
            if completed and not _local_meta.get("stopped"):
                # `[DONE]` 之後仲有 chunked terminator 未讀 —— release_conn()
                # 唔檢查連線是否已排空，未排空就放返池等於留低髒連線。
                # drain_conn() 係 urllib3 官方做法：讀走殘留（正常情況只得幾個
                # bytes）。端點喺 [DONE] 之後死唔閉嘴時最壞卡一個 read timeout，
                # 有界，之後 release 一條已斷的連線亦無害。
                drain = getattr(response, "drain_conn", None)
                if drain is not None:
                    try:
                        drain()
                    except Exception:
                        pass
                response.release_conn()
            else:
                # 任何提早中止（逾時、外層 break 觸發 GeneratorExit、解析例外）
                # 都代表連線仲有未讀資料（服務商仲喺度產生 token）。
                # release_conn() 唔會關閉 socket，只會將「未讀完」嘅連線放返
                # 連線池 —— 下個請求可能複用到呢條骯髒連線、解析到殘留 SSE
                # 內容。必須 close() 確保連線唔會被重用。
                try:
                    response.close()
                except Exception:
                    pass

    def chat_sync(self, messages: list[dict[str, str]]) -> str:
        """
        非串流模式：一次性取得完整回覆（向後相容包裝）。

        iter 3 Bug C：新程式碼應使用 `chat_sync_with_warnings()`。

        Returns:
            模型回覆的完整文字，出錯時返回空字串
        """
        content, warnings = self.chat_sync_with_warnings(messages)
        self._param_warnings = warnings  # 向後相容
        return content

    def chat_sync_with_warnings(
        self,
        messages: list[dict[str, str]],
    ) -> tuple[str, list[str]]:
        """
        非串流模式 per-call 版本：返回 (content, warnings_list)。

        warnings_list 是此次呼叫專屬，不存 instance state。
        """
        warnings: list[str] = []
        content = self._chat_sync_impl(messages, warnings)
        return content, warnings

    def _chat_sync_impl(
        self,
        messages: list[dict[str, str]],
        warnings: list[str],
    ) -> str:
        """內部實作：非串流 chat，警告 append 到外部 list。

        注意：此路徑只有 per-read timeout，冇串流路徑嘅 wall-clock 硬上限
        （`_STREAM_BUDGET_*`）。目前生產程式碼一律走 stream=True，日後若為
        某服務商切 stream=False，逾時防線會一次過失效，要一併補上。
        """
        request = self._build_chat_request(messages, stream=False)

        headers = {
            **self._headers,
            "Accept": "application/json",
        }
        payload = json.dumps(request.to_payload()).encode("utf-8")

        try:
            response = _POOL_MANAGER.urlopen(
                "POST",
                self._endpoint,
                body=payload,
                headers=headers,
                preload_content=True,
                timeout=urllib3.Timeout(
                    connect=10,
                    read=self._timeout,
                ),
            )
        except urllib3.exceptions.HTTPError as err:
            logger.error("HTTP 請求失敗: %s", err)
            return ""
        except (socket.timeout, TimeoutError):
            logger.error("請求超時 (%d 秒): %s", self._timeout, self._endpoint)
            return ""

        # HTTP 400 → 容錯重試
        if response.status == 400:
            error_body = response.data.decode("utf-8", errors="replace")[:500]
            excluded = self._identify_unsupported_params(request, error_body)
            if excluded:
                for p in sorted(excluded):
                    warnings.append(f"已自動移除參數 {p}（服務商不支援）")
                logger.warning("容錯重試：移除參數 %s", excluded)
                retry_payload = json.dumps(request.to_payload(exclude=excluded)).encode("utf-8")
                try:
                    response = _POOL_MANAGER.urlopen(
                        "POST",
                        self._endpoint,
                        body=retry_payload,
                        headers=headers,
                        preload_content=True,
                        timeout=urllib3.Timeout(connect=10, read=self._timeout),
                    )
                except urllib3.exceptions.HTTPError as err:
                    logger.error("HTTP 請求失敗: %s", err)
                    return ""
                except (socket.timeout, TimeoutError):
                    logger.error("請求超時 (%d 秒): %s", self._timeout, self._endpoint)
                    return ""

        if response.status != 200:
            body = response.data.decode("utf-8", errors="replace")[:500]
            body = redact(body, self._provider.api_key)
            logger.error("HTTP %d 錯誤: %s", response.status, body)
            return ""

        try:
            parsed = self._parse_sync_response(response)
            return parsed.content
        except Exception as err:
            logger.error("回應解析失敗: %s", err)
            return ""

    def test_connection(self, timeout: int = 10) -> tuple[bool, str, float]:
        """
        Send a minimal request to verify the API key and endpoint work.

        量度由送出請求到收到回應（或失敗）的實際往返耗時，供 UI 顯示，
        讓用戶比較不同模型／供應商，揀出回應最快那個。

        Returns:
            (success, message, elapsed) — message 為人類可讀結果；
            elapsed 為網絡往返秒數（float）。失敗或逾時亦回報直到該刻為止
            的耗時，方便對比「邊個端點慢」。
        """
        request = ChatRequest(
            messages=({"role": "user", "content": "Hi"},),
            model=self._provider.model,
            temperature=0.1,
            max_tokens=8,
            stream=False,
        )

        headers = {
            **self._headers,
            "Accept": "application/json",
        }
        payload = json.dumps(request.to_payload()).encode("utf-8")

        start = time.perf_counter()
        try:
            response = _POOL_MANAGER.urlopen(
                "POST",
                self._endpoint,
                body=payload,
                headers=headers,
                preload_content=True,
                timeout=urllib3.Timeout(connect=10, read=timeout),
            )
        except urllib3.exceptions.HTTPError as err:
            elapsed = time.perf_counter() - start
            return False, redact(f"連線失敗：{err}", self._provider.api_key), elapsed
        except (socket.timeout, TimeoutError):
            elapsed = time.perf_counter() - start
            return False, f"連線超時（{timeout} 秒）：請檢查網路或 API URL", elapsed

        elapsed = time.perf_counter() - start
        body = response.data.decode("utf-8", errors="replace")
        # 防止 API 回應中意外洩露 API Key
        body = redact(body, self._provider.api_key)

        # 4xx：回應 body 由第三方端點控制，可能含 PII 或截斷／變形的 key，
        # 故只寫入（已 redact 的）log 供 debug，UI 一律用固定文案，避免敏感資料外洩。
        if response.status != 200:
            logger.warning("測試連接失敗 HTTP %d: %s", response.status, body[:200])
        if response.status == 401:
            return False, "API Key 無效（HTTP 401）", elapsed
        if response.status == 403:
            return False, "權限不足（HTTP 403）", elapsed
        if response.status == 404:
            return False, "端點不存在（HTTP 404）：確認 API URL 是否正確", elapsed
        if response.status == 429:
            return False, "請求過於頻繁（HTTP 429）：請稍後重試", elapsed
        if response.status != 200:
            return False, f"HTTP {response.status} 錯誤（詳見日誌）", elapsed

        try:
            parsed = self._parse_sync_response(response)
            reply_preview = (
                parsed.content[:50] if parsed.content else "(空回覆)"
            )
            # 成功回覆內容亦來自第三方，異常端點下可能含 key，一併 redact 再上 UI
            if self._provider.api_key:
                reply_preview = reply_preview.replace(
                    self._provider.api_key, "[REDACTED]"
                )
            return True, f"連接成功！模型回應：{reply_preview}", elapsed
        except Exception as err:
            return False, f"回應解析失敗：{err}", elapsed

    # ─── 內部方法 ──────────────────────────────────────────

    def _build_chat_request(
        self,
        messages: list[dict[str, str]],
        stream: bool,
    ) -> ChatRequest:
        """構建包含所有可選參數的 ChatRequest。"""
        extra = {**self._thinking_params, **self._extra_params}
        return ChatRequest(
            messages=tuple(messages),
            model=self._provider.model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            stream=stream,
            top_p=self._top_p,
            frequency_penalty=self._frequency_penalty,
            presence_penalty=self._presence_penalty,
            do_sample=self._do_sample,
            provider_key=self._provider.key,
            extra_params=extra,
        )

    @staticmethod
    def _identify_unsupported_params(
        request: ChatRequest,
        error_body: str,
    ) -> frozenset[str]:
        """
        識別請求中不被服務商支援的可選參數。

        優先嘗試從錯誤訊息中識別具體參數名；
        若無法識別，則根據 PROVIDER_PARAM_SUPPORT 矩陣判斷。
        """
        from utils.config import PROVIDER_PARAM_SUPPORT

        # 收集本次請求中實際發送的可選參數
        sent_optional: set[str] = set()
        for name in ChatRequest._OPTIONAL_PARAMS:
            if getattr(request, name) is not None:
                sent_optional.add(name)
        # A／B 送嘅額外參數同樣要納入剝除 —— 唔可以用戶填咗個唔支援嘅 key
        # 就令成個請求 400 卡死。注意 exclude 重試之後 to_payload 已跳過，
        # 呢度唔會再見到已剝走嘅 key（但保險起見照加）。
        sent_optional.update(request.extra_params.keys())

        if not sent_optional:
            return frozenset()

        # 嘗試從錯誤訊息中識別具體參數
        body_lower = error_body.lower()
        mentioned: set[str] = set()
        for name in sent_optional:
            if name in body_lower:
                mentioned.add(name)

        if mentioned:
            return frozenset(mentioned)

        # 無法從錯誤訊息識別 → 用支援矩陣判斷
        supported = PROVIDER_PARAM_SUPPORT.get(request.provider_key)
        if supported is not None:
            unsupported = sent_optional - supported
            if unsupported:
                return frozenset(unsupported)

        # provider_key 未知或全部都在支援集 → 移除所有可選參數
        return frozenset(sent_optional)

    @staticmethod
    def _build_endpoint(api_url: str) -> str:
        """構建完整的 chat/completions URL。"""
        parsed = urlparse(api_url)
        if parsed.scheme != "https":
            raise ValueError(
                f"不支援的 URL 協議：{parsed.scheme!r}（僅允許 https）"
            )
        base = api_url.rstrip("/")
        return f"{base}{_CHAT_COMPLETIONS_PATH}"

    @staticmethod
    def _parse_sse_stream(
        response: Any,
        meta: dict[str, Any] | None = None,
        should_stop: Callable[[], bool] | None = None,
        deadline: float | None = None,
    ) -> Generator[str, None, None]:
        """
        解析 SSE 串流回應。

        SSE 格式：
            data: {"choices": [{"delta": {"content": "hello"}}]}
            data: [DONE]

        每行以 "data: " 開頭，解析 JSON 並提取 delta.content。

        Args:
            meta: 若給定，串流結束時寫入 meta["finish_reason"]。
                  呼叫端據此判斷回覆是否被 max_tokens 截斷（"length"），
                  否則半截文字會被當成完整結果貼出去。
            should_stop: 若給定，每讀到一塊 bytes（唔係每行）就檢查一次；
                  逾時即中止讀取並在 meta["stopped"] 標記 True。
            deadline: 串流總時長硬上限（time.monotonic() 基準）。與 should_stop
                  獨立 —— 呼叫端冇傳 should_stop 時由它兜底，確保任何配置下
                  都唔會無限卡死。

        逐塊（唔係逐行）讀取的原因見 `_iter_raw_chunks`。
        """
        def _abort(reason: str) -> None:
            logger.warning("SSE 串流中止：%s", reason)
            if meta is not None:
                meta["stopped"] = True

        buffer = bytearray()
        total = 0

        for chunk in LLMClient._iter_raw_chunks(response):
            if deadline is not None and time.monotonic() >= deadline:
                _abort("超過串流總時長硬上限")
                return

            if should_stop is not None and should_stop():
                logger.info("SSE 串流讀取中偵測到 should_stop，中止讀取")
                if meta is not None:
                    meta["stopped"] = True
                return

            total += len(chunk)
            if total > _MAX_SSE_TOTAL_BYTES:
                _abort(f"回應累計超過 {_MAX_SSE_TOTAL_BYTES} bytes")
                return

            buffer.extend(chunk)

            while True:
                idx, skip = LLMClient._find_line_end(buffer)
                if idx < 0:
                    break
                raw_line = bytes(buffer[:idx])
                del buffer[: idx + skip]

                content, reason, is_done, reasoning = (
                    LLMClient._parse_sse_line(raw_line)
                )
                has_delta = bool(content) or bool(reasoning)
                if reasoning and meta is not None:
                    # 累計思考輸出長度：用戶問「我調嘅思考深度到底有冇生效」，
                    # 有冇收到 reasoning_content 就係最直接嘅實證。
                    meta["reasoning_chars"] = (
                        meta.get("reasoning_chars", 0) + len(reasoning)
                    )
                if is_done:
                    logger.debug("SSE 串流結束: 收到 [DONE]")
                    return
                if reason and meta is not None:
                    meta["finish_reason"] = reason
                if has_delta:
                    # 包括推理模型思考輸出：唔會 yield 出去，但一定要算進度，
                    # 否則長思考會撞停滯上限被殺（2026-08-23 實測卡死點）。
                    _notify_progress(should_stop)
                if content:
                    yield content

            # 對端只送 bytes 唔送換行 → buffer 會無限增長
            if len(buffer) > _MAX_SSE_LINE_BYTES:
                _abort(f"單行超過 {_MAX_SSE_LINE_BYTES} bytes（對端可能唔送換行）")
                return

        # 串流自然結束，但最後一行冇換行結尾
        if buffer:
            content, reason, is_done, _reasoning = LLMClient._parse_sse_line(
                bytes(buffer)
            )
            if not is_done:
                if reason and meta is not None:
                    meta["finish_reason"] = reason
                if content:
                    yield content

    @staticmethod
    def _iter_raw_chunks(response: Any) -> Generator[bytes, None, None]:
        r"""逐塊讀取原始 bytes —— 刻意唔用 `for line in response`。

        urllib3 `HTTPResponse.__iter__` 會喺內部 buffer 到見 `\n` 先 yield 一行。
        對端只要持續送「唔含換行」嘅 bytes（每次 socket read 都喺 read timeout
        內成功），我哋個迴圈本體就永遠唔會執行 —— deadline 同 should_stop 一次
        都檢查唔到，照樣無限卡死，而且 urllib3 內部 buffer 會無限增長。

        呢個唔止係惡意端點：SSE 規範容許裸 `\r` 做行結束符，一個合法但用 `\r`
        嘅服務商／代理就會踩中同一條路徑。

        測試用假物件冇 `stream()` 時退回逐行迭代（該路徑只有行級保護）。
        該路徑沿用舊契約「一次迭代＝一行」：真 urllib3 會連 `\n` 一齊 yield，
        假物件唔一定會，所以缺行結束符時補返一個，令下游統一用同一套分行邏輯。
        """
        stream = getattr(response, "stream", None)
        if stream is None:
            for line in response:
                yield line if line.endswith((b"\n", b"\r")) else line + b"\n"
            return
        yield from stream(_SSE_READ_CHUNK_BYTES, decode_content=True)

    @staticmethod
    def _find_line_end(buffer: bytearray) -> tuple[int, int]:
        r"""搵下一個行結束符，回傳 (位置, 要跳過的位元組數)。

        支援 `\n`、`\r`、`\r\n` 三種（SSE 規範全部容許）。冇完整行時回 (-1, 0)。
        """
        idx_n = buffer.find(b"\n")
        idx_r = buffer.find(b"\r")
        if idx_n < 0 and idx_r < 0:
            return -1, 0
        if idx_n < 0:
            idx = idx_r
        elif idx_r < 0:
            idx = idx_n
        else:
            idx = min(idx_n, idx_r)
        skip = 2 if buffer[idx:idx + 2] == b"\r\n" else 1
        return idx, skip

    @staticmethod
    def _parse_sse_line(raw_line: bytes) -> tuple[str, str, bool, str]:
        """解析單行 SSE → (content, finish_reason, is_done, reasoning)。

        `reasoning` = 推理模型嘅思考輸出（`delta.reasoning_content`）。佢唔會
        併入結果，但有兩個用途：(1) 證明「模型真係喺度做嘢」，唔好被停滯逾時
        誤殺（見 llm/deadline.py）；(2) 統計字數，畀用戶確認思考模式有冇生效。
        註解行、空 delta、`[DONE]` 一律返空字串。
        """
        line = raw_line.decode("utf-8", errors="replace").strip()

        if not line or not line.startswith("data:"):
            return "", "", False, False

        data_str = line[len("data:"):].strip()
        if data_str == _SSE_DONE_SENTINEL:
            return "", "", True, False

        try:
            data = json.loads(data_str)
        except json.JSONDecodeError:
            logger.debug("SSE 行 JSON 解析跳過: %s", data_str[:80])
            return "", "", False, False

        return (
            _extract_delta_content(data),
            _extract_finish_reason(data),
            False,
            _extract_delta_reasoning(data),
        )

    @staticmethod
    def _parse_sync_response(response: Any) -> ChatResponse:
        """解析非串流回應的完整 JSON。"""
        if hasattr(response, "data"):
            body = response.data.decode("utf-8", errors="replace")
        else:
            body = response.read().decode("utf-8", errors="replace")

        data = json.loads(body)

        choices = data.get("choices", [])
        if not choices:
            logger.warning("API 回應無 choices: %s", body[:200])
            return ChatResponse(
                content="", total_tokens=0, finish_reason="error"
            )

        first_choice = choices[0]
        message = first_choice.get("message", {})
        content = message.get("content", "")
        finish_reason = first_choice.get("finish_reason", "unknown")

        usage = data.get("usage", {})
        total_tokens = usage.get("total_tokens", 0)

        return ChatResponse(
            content=content,
            total_tokens=total_tokens,
            finish_reason=finish_reason,
        )

    @staticmethod
    def _read_response_body(response: Any) -> str:
        """安全讀取 HTTP 回應 body。"""
        try:
            if hasattr(response, "data"):
                return response.data.decode("utf-8", errors="replace")
            raw = response.read()
            return raw.decode("utf-8", errors="replace")[:500]
        except Exception:
            return "(無法讀取回應內容)"


# ─── 工具函數 ──────────────────────────────────────────────

def _slow_provider_msg(timeout: int | float) -> str:
    """服務商喺 read timeout 內連 HTTP header 都未送出時嘅人話訊息。"""
    return (
        f"服務商 {int(timeout)} 秒內都未開始回應（模型可能排隊或推理中）。"
        "可到 設定 → LLM 調高「潤色停滯逾時」，或換一個較快的模型。"
    )


def _extract_delta_content(data: dict[str, Any]) -> str:
    """
    從 SSE JSON 中提取 delta content。

    支援的路徑: choices[0].delta.content
    """
    choices = data.get("choices")
    if not choices or not isinstance(choices, list):
        return ""

    delta = choices[0].get("delta", {})
    return delta.get("content", "") or ""


def _extract_delta_reasoning(data: dict[str, Any]) -> str:
    """提取推理模型嘅思考輸出。

    支援的路徑: choices[0].delta.reasoning_content（DeepSeek / SiliconFlow）
    同 choices[0].delta.reasoning（部分 OpenAI 相容端點）。

    刻意**唔會**併入潤色結果 —— 思考過程唔係用戶想貼出去嘅文字；
    它唯一的用途係證明「模型正在做嘢」，令停滯逾時唔好誤殺。
    """
    choices = data.get("choices")
    if not choices or not isinstance(choices, list):
        return ""

    first = choices[0]
    if not isinstance(first, dict):
        return ""
    delta = first.get("delta", {})
    if not isinstance(delta, dict):
        return ""
    for key in ("reasoning_content", "reasoning"):
        value = delta.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _notify_progress(should_stop: Callable[[], bool] | None) -> None:
    """通知 should_stop「串流有進度」（duck typing，普通 lambda 直接跳過）。

    見 llm/deadline.PolishDeadline。清理／通知失敗唔可以拖冧串流解析，
    所以整段包 try/except。
    """
    notify = getattr(should_stop, "notify_progress", None)
    if callable(notify):
        try:
            notify()
        except Exception as err:  # pragma: no cover - 防禦性
            logger.warning("進度通知異常: %s", err)


def _extract_finish_reason(data: dict[str, Any]) -> str:
    """從 SSE JSON 中提取 choices[0].finish_reason（中途 chunk 為 null）。"""
    choices = data.get("choices")
    if not choices or not isinstance(choices, list):
        return ""

    return choices[0].get("finish_reason") or ""

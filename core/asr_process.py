"""
州州語音 - ASR 子進程管理

管理語音識別模型的獨立子進程，透過 Queue 進行通信。
模型崩潰不影響主程式（進程隔離設計）。

通信模式：
    queue_in:  主進程 → ASR（識別請求）
    queue_out: ASR → 主進程（識別結果）

用法：
    asr = ASRProcess(model_dir)
    asr.start()                        # 啟動子進程，等待模型載入
    response = asr.send_and_wait(ASRRequest(...))
    asr.stop()                         # 停止子進程
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from multiprocessing import Event, Process, Queue
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from utils.logger import get_logger

if TYPE_CHECKING:
    from utils.config import QwenASRConfig

logger = get_logger("asr_process")


# ─── IPC 資料結構 ──────────────────────────────────────────

@dataclass
class ASRRequest:
    """主進程 → ASR 子進程 的識別請求。"""
    task_id: str
    audio_data: bytes       # float32, 16kHz, mono
    sample_rate: int = 16000
    is_final: bool = True
    seg_duration: float = 5.0
    seg_overlap: float = 1.0
    offset: float = 0.0
    hotwords: str = ""
    adaptive_budget: bool = False


@dataclass
class ASRResponse:
    """ASR 子進程 → 主進程 的識別結果。"""
    task_id: str
    text: str = ""
    tokens: List[str] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)
    duration: float = 0.0
    is_final: bool = True
    error: str = ""
    queue_seconds: float = 0.0
    load_seconds: float = 0.0
    recognition_seconds: float = 0.0


# 載入結果哨兵：子進程無論成敗都必須回一個，start() 據此判定
# （不能用 is_alive()——失敗的子進程送出錯誤後還在收尾，看起來仍活著）
LOAD_OK_TASK_ID = "__load_ok__"
LOAD_ERROR_TASK_ID = "__load_error__"


def new_task_id() -> str:
    """產生唯一任務 ID。"""
    return uuid.uuid4().hex[:12]


# ─── ASR 子進程管理器 ──────────────────────────────────────

class ASRProcess:
    """
    ASR 子進程管理器。

    負責：
    - 啟動/停止 ASR 子進程
    - 透過 Queue 發送請求和接收結果
    - 監測子進程健康狀態
    - 支援崩潰後重啟
    """

    MODEL_LOAD_TIMEOUT = 120  # 模型載入超時（秒）
    LOAD_ACK_TIMEOUT = 10     # ready_event 後等載入結果哨兵的秒數

    def __init__(
        self,
        model_dir: str | Path,
        model_info=None,  # Optional[ModelInfo]，避免頂層 import
        idle_timeout: float = 0,
        qwen_config: QwenASRConfig | None = None,
    ) -> None:
        self._model_dir = Path(model_dir)
        self._model_info = model_info
        self._qwen_config = qwen_config
        self._process: Optional[Process] = None
        self._queue_in: Queue = Queue()
        self._queue_out: Queue = Queue()
        self._ready_event: Event = Event()
        # 序列化 send_and_wait — 避免 live 錄音與文件轉錄 worker 同時
        # 進入共享通道時，_drain_stale() 把對方等待的回應清掉。
        self._call_lock = threading.RLock()
        self._idle_timeout = idle_timeout
        self._idle_timer: threading.Timer | None = None
        self._idle = False

    @property
    def is_running(self) -> bool:
        """子進程是否在運行。"""
        process = self._process
        return process is not None and process.is_alive()

    @property
    def is_idle(self) -> bool:
        """子進程因閒置而卸載，下次請求可重新載入。"""
        return self._idle

    def start(self) -> None:
        """
        啟動 ASR 子進程並等待模型載入完成。

        Raises:
            RuntimeError: 模型載入超時或子進程異常退出
        """
        with self._call_lock:
            self._start_worker()
            self._schedule_idle()

    def _start_worker(self) -> None:
        if self.is_running:
            logger.warning("ASR 子進程已在運行")
            return

        if self._process is not None:
            self._stop_worker()
        logger.info("正在啟動 ASR 子進程，模型: %s", self._model_dir)
        self._ready_event.clear()
        # restart() 情境下，崩潰前的識別回應可能還留在 queue 裡；不先清掉的話
        # 下面讀載入哨兵時會先讀到它，重啟必定被誤判為失敗。
        self._drain_stale()

        process = Process(
            target=_worker_main,
            args=(
                self._model_dir,
                self._model_info,
                self._queue_in,
                self._queue_out,
                self._ready_event,
                self._qwen_config,
            ),
            daemon=True,
            name="asr-worker",
        )
        process.start()
        self._process = process
        logger.info("ASR 子進程已啟動 (PID: %d)", process.pid)

        # 等待模型載入完成
        if not self._ready_event.wait(timeout=self.MODEL_LOAD_TIMEOUT):
            self._stop_worker()
            raise RuntimeError(
                f"ASR 模型載入超時（{self.MODEL_LOAD_TIMEOUT} 秒）"
            )

        # 用子進程明確回報的哨兵判定成敗，不用 is_alive()：
        # 子進程送出 __load_error__ 後還在 bootstrap 收尾，is_alive() 幾乎
        # 必然為 True，會把載入失敗誤判成「載入完成」（R5）。
        resp = self._await_load_ack()

        if resp is None or resp.task_id != LOAD_OK_TASK_ID:
            error_msg = (
                f"ASR 模型載入失敗: {resp.error}"
                if resp is not None and resp.error
                else "ASR 子進程在模型載入期間異常退出"
            )
            self._stop_worker()
            raise RuntimeError(error_msg)
        self._idle = False

        logger.info("ASR 模型載入完成")

    def _await_load_ack(self) -> Optional[ASRResponse]:
        """
        讀取載入結果哨兵，跳過任何殘留的舊識別回應。

        Returns:
            載入成功／失敗的 ASRResponse；逾時或無法確認時回 None
        """
        deadline = time.monotonic() + self.LOAD_ACK_TIMEOUT
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.error("等待 ASR 載入結果逾時")
                return None
            try:
                resp = self._queue_out.get(timeout=remaining)
            except queue.Empty:
                logger.error("等待 ASR 載入結果逾時")
                return None
            except Exception as exc:
                logger.error("讀取 ASR 載入結果失敗: %s", exc)
                return None

            if resp is None:
                continue
            if resp.task_id in (LOAD_OK_TASK_ID, LOAD_ERROR_TASK_ID):
                return resp
            logger.warning("丟棄載入前的過期 ASR 回應: task_id=%s", resp.task_id)

    def send(self, request: ASRRequest) -> None:
        """
        發送識別請求。

        Args:
            request: ASR 識別請求

        Raises:
            RuntimeError: 子進程未運行
        """
        if not self.is_running:
            raise RuntimeError("ASR 子進程未運行")
        self._queue_in.put(request)

    def receive(self, timeout: Optional[float] = None) -> Optional[ASRResponse]:
        """
        接收識別結果。

        Args:
            timeout: 等待超時（秒），None 表示無限等待

        Returns:
            ASRResponse 或 None（超時）
        """
        try:
            return self._queue_out.get(timeout=timeout)
        except queue.Empty:
            return None

    def send_and_wait(
        self,
        request: ASRRequest,
        timeout: float = 30.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> ASRResponse:
        """
        發送請求並等待結果（同步操作）。

        發送前清空過期響應，接收後驗證 task_id，
        防止超時後殘留的舊結果污染下一次識別。

        Args:
            request: 識別請求
            timeout: 等待超時（秒）
            should_cancel: 可選取消檢查；回傳 True 時立即停止等待

        Returns:
            ASRResponse

        Raises:
            TimeoutError: 等待超時
            InterruptedError: 呼叫端要求取消
        """
        queued_at = time.monotonic()
        deadline = queued_at + timeout
        while True:
            if should_cancel is not None and should_cancel():
                raise InterruptedError("ASR request cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"ASR 回應超時（{timeout} 秒）")
            if self._call_lock.acquire(timeout=min(remaining, 0.1)):
                break

        queue_seconds = time.monotonic() - queued_at
        load_seconds = 0.0
        try:
            if self._idle:
                load_started = time.monotonic()
                try:
                    self._start_worker()
                except Exception:
                    self._idle = False
                    raise
                load_seconds = time.monotonic() - load_started
                deadline += load_seconds
                if should_cancel is not None and should_cancel():
                    raise InterruptedError("ASR request cancelled")
            self._drain_stale()
            self.send(request)

            while True:
                if should_cancel is not None and should_cancel():
                    raise InterruptedError("ASR request cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"ASR 回應超時（{timeout} 秒）")
                response = self.receive(timeout=min(remaining, 0.1))
                if response is None:
                    continue
                if response.task_id == request.task_id:
                    response.queue_seconds = queue_seconds
                    response.load_seconds = load_seconds
                    return response
                logger.warning(
                    "丟棄過期 ASR 回應: task_id=%s", response.task_id,
                )
        finally:
            self._schedule_idle()
            self._call_lock.release()

    def _drain_stale(self) -> None:
        """清空 queue_out 中所有過期響應。"""
        drained = 0
        while True:
            try:
                self._queue_out.get_nowait()
                drained += 1
            except queue.Empty:
                break
        if drained:
            logger.warning("清空 %d 個過期 ASR 回應", drained)

    def stop(self) -> None:
        """
        停止子進程。

        優雅關閉 → 終止 → 強制殺死（三級遞進）。
        """
        with self._call_lock:
            self._cancel_idle_timer()
            self._idle = False
            self._stop_worker()

    def _cancel_idle_timer(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle(self) -> None:
        self._cancel_idle_timer()
        if self._idle_timeout <= 0 or not self.is_running:
            return

        def unload() -> None:
            with self._call_lock:
                if self._idle_timer is not timer:
                    return
                self._idle_timer = None
                if self.is_running:
                    self._idle = True
                    logger.info("ASR 閒置 %.0f 秒，卸載模型", self._idle_timeout)
                    self._stop_worker()

        timer = threading.Timer(self._idle_timeout, unload)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _stop_worker(self) -> None:
        process = self._process
        if process is None:
            return

        logger.info("正在停止 ASR 子進程...")

        # 1. 發送哨兵值（優雅關閉）
        if process.is_alive():
            try:
                self._queue_in.put(None)
            except Exception as exc:
                logger.warning("無法傳送 ASR 停止訊號，繼續等待子進程退出（%s）", type(exc).__name__)

        # 2. 等待優雅退出
        process.join(timeout=5)

        # 3. 終止
        if process.is_alive():
            logger.warning("ASR 子進程未回應，正在終止")
            process.terminate()
            process.join(timeout=3)

        # 4. 強制殺死
        if process.is_alive():
            logger.error("ASR 子進程仍然存活，強制殺死")
            process.kill()
            process.join()

        self._process = None
        for channel in (self._queue_in, self._queue_out):
            channel.cancel_join_thread()
            channel.close()
        self._queue_in = Queue()
        self._queue_out = Queue()
        logger.info("ASR 子進程已停止")

    def restart(self) -> None:
        """重啟子進程（用於崩潰恢復）。"""
        with self._call_lock:
            self.stop()
            self.start()


# ─── 子進程工作函數 ────────────────────────────────────────

def _worker_main(
    model_dir: Path,
    model_info,  # Optional[ModelInfo]
    queue_in: Queue,
    queue_out: Queue,
    ready_event: Event,
    qwen_config: QwenASRConfig | None = None,
) -> None:
    """
    ASR 工作循環（在子進程中運行）。

    流程：
    1. 載入模型
    2. 通知主進程「準備就緒」
    3. 循環處理請求，直到收到 None 哨兵值
    """
    from utils.logger import setup_logging
    setup_logging()  # 子進程也需要文件日誌

    from core.asr_engine import ASREngine

    engine = ASREngine(model_dir, model_info, qwen_config)

    try:
        engine.load_model()
    except Exception as err:
        logger.error("ASR 模型載入失敗: %s", err)
        queue_out.put(ASRResponse(
            task_id=LOAD_ERROR_TASK_ID,
            error=str(err),
        ))
        ready_event.set()
        return

    # 成功也要明確回報，讓主進程能區分「載入完成」與「載入失敗但還沒死透」
    queue_out.put(ASRResponse(task_id=LOAD_OK_TASK_ID))
    ready_event.set()

    # 主處理循環
    while True:
        try:
            request = queue_in.get(timeout=1.0)
        except queue.Empty:
            continue

        # 哨兵值 = 停止
        if request is None:
            break

        started = time.monotonic()
        try:
            result = engine.recognize(
                request.audio_data, request.sample_rate, hotwords=request.hotwords,
                adaptive_budget=request.adaptive_budget,
            )
            response = ASRResponse(
                task_id=request.task_id,
                text=result.text,
                tokens=list(result.tokens),
                timestamps=list(result.timestamps),
                duration=result.duration,
                is_final=request.is_final,
            )
        except Exception as err:
            response = ASRResponse(
                task_id=request.task_id,
                text="",
                is_final=request.is_final,
                error=str(err),
            )

        response.recognition_seconds = time.monotonic() - started
        queue_out.put(response)

    engine.close()

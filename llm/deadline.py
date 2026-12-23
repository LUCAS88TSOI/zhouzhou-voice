# 州州語音 - 潤色逾時判斷器
# 把「幾耐冇輸出」同「總共行咗幾耐」拆成兩個獨立上限。

from __future__ import annotations

import time
from typing import Callable

__all__ = ["PolishDeadline", "STALL", "TOTAL"]

STALL = "stall"
TOTAL = "total"


class PolishDeadline:
    """LLM 潤色的 should_stop：同時管「停滯」同「總時長」。

    點解要兩層（2026-08-23 實測）：推理模型（DeepSeek-V4-Flash、
    V3.1-Terminus 等）思考階段只送 `delta.reasoning_content`，一個
    `delta.content` 都冇。舊做法用單一「總時長 = polish_timeout」判斷，
    思考夠 10 秒就被當成「服務商喺度送心跳、根本冇做嘢」殺死 —— 用戶撳
    重新潤色，等足 10 秒，攞返嘅係未潤色原文。

    分開之後語義清晰：

    * **停滯上限**（`stall_seconds`）：連續咁耐冇任何 delta（content 或
      reasoning_content）就當佢死咗。真心跳／真卡死照樣即時中止。
    * **總時長上限**（`total_seconds`）：即使一路有輸出，都唔會無限行落去。

    `llm.client` 收到有效 delta 時會 duck-type 呼叫 `notify_progress()`，
    所以呢個物件可以直接當普通 `should_stop` callable 傳落去 —— 舊呼叫端
    傳 lambda 一樣行得通，只係冇停滯重置。

    判斷結果**黏性**（sticky）：一旦逾時就唔會因為之後有進度而翻生，
    否則同一個串流可以「死而復活」，中止流程做到一半又繼續。
    """

    __slots__ = ("_stall", "_total", "_clock", "_started", "_last", "_reason", "_cancel", "_cancel_first")

    def __init__(
        self,
        stall_seconds: float,
        total_seconds: float,
        clock: Callable[[], float] = time.monotonic,
        *,
        cancel: Callable[[], bool] | None = None,
        cancel_first: bool = False,
    ) -> None:
        self._cancel = cancel
        self._cancel_first = cancel_first
        self._clock = clock
        self._stall = max(0.0, float(stall_seconds))
        self._total = max(0.0, float(total_seconds))
        now = clock()
        self._started = self._last = now
        self._reason = ""

    # ─── 進度通知 ────────────────────────────────────────

    def notify_progress(self) -> None:
        """收到有效 delta（含推理模型思考輸出）時呼叫，重置停滯計時。"""
        if self._reason:
            return  # 已經判定逾時，唔准翻生
        self._last = self._clock()

    # ─── 逾時判斷 ────────────────────────────────────────

    def __call__(self) -> bool:
        # 檔案轉錄先檢查取消，互動潤色則保留已經發生的逾時原因。
        if self._cancel is None:
            return self._expired()
        if self._cancel_first:
            return self._cancel() or self._expired()
        return self._expired() or self._cancel()

    def _expired(self) -> bool:
        if self._reason:
            return True
        now = self._clock()
        if self._total > 0 and now - self._started >= self._total:
            self._reason = TOTAL
            return True
        if self._stall > 0 and now - self._last >= self._stall:
            self._reason = STALL
            return True
        return False

    @property
    def reason(self) -> str:
        """"" / "stall" / "total" —— 逾時原因，未逾時為空字串。"""
        return self._reason

    @property
    def stall_seconds(self) -> float:
        return self._stall

    @property
    def total_seconds(self) -> float:
        return self._total

    def describe(self) -> str:
        """人話版逾時原因，用於托盤通知。"""
        if self._reason == STALL:
            return f"連續 {self._stall:.0f} 秒冇回應"
        if self._reason == TOTAL:
            return f"超過 {self._total:.0f} 秒上限"
        return ""

"""
州州語音 - LLM 請求預覽 / 發送測試對話框

幫用戶「確定設定有生效」而唔會出錯（2026-08-23 用戶決策，B+A 方案）：

* **預覽**：顯示將送出嘅 payload（遮走 API Key）+ 每個參數來源（內建／
  思考深度 B／額外 A）+ 預判會被服務商剝走嘅參數。零風險，唔會真發。
* **發送測試**：用用戶真實設定真發一次，顯示 HTTP 狀態、實際收到思考字數、
  耗時、有冇參數被自動移除 —— 見到先真正確定有生效。

發送測試用 callback 注入（caller 持有 API Key），dialog 本身唔掂 Key，
純粹顯示，方便測試。
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import Q_ARG, QMetaObject, Qt, Slot
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from llm.client import ChatRequest
from llm.thinking import is_openai_luna, translate_thinking
from utils.config import PROVIDER_PARAM_SUPPORT, LLMConfig, parse_extra_params
from utils.logger import get_logger

logger = get_logger("llm_inspector")

# 遮走 key 樣嘅字串，避免 preview 意外洩漏（payload 本體唔含 api_key，
# 但保險起見過一次）
_KEY_HINT = "sk-"


@dataclass
class InspectorSummary:
    """一次「預覽」嘅完整結果。"""

    params: dict[str, Any]
    sources: dict[str, str]     # key -> 來源標籤
    would_strip: set[str] = field(default_factory=set)
    note: str = ""
    provider_name: str = ""
    model: str = ""
    provider_key: str = ""


def build_summary(
    llm: LLMConfig,
    provider_key: str,
    provider_name: str,
    model: str,
) -> InspectorSummary:
    """由 LLM 設定計算預覽（純函數，唔真發）。

    只讀 config、翻譯 thinking、parse extra、套用支援矩陣預判剝除。
    """
    thinking = translate_thinking(provider_key, model, llm.thinking_depth)
    extra = parse_extra_params(llm.extra_params_json)

    req = ChatRequest(
        messages=(),
        model=model,
        temperature=llm.temperature,
        max_tokens=llm.max_tokens, output_token_cap=llm.output_token_cap,
        stream=True,
        top_p=llm.top_p,
        frequency_penalty=llm.frequency_penalty,
        presence_penalty=llm.presence_penalty,
        do_sample=llm.do_sample,
        provider_key=provider_key,
        extra_params={**thinking.params, **extra},
    )
    payload = req.to_payload()

    sources = dict.fromkeys(payload, "內建")
    for key in payload.keys() - ChatRequest._STRUCTURAL_KEYS:
        if key in extra or (key == "max_completion_tokens" and "max_tokens" in extra):
            sources[key] = "額外參數 (A)"
        elif key in thinking.params:
            sources[key] = "思考深度 (B)"

    supported = PROVIDER_PARAM_SUPPORT.get(provider_key)
    notes = ["未調整的採樣參數沿用模型預設。"]
    would_strip = set()
    if supported is None:
        notes.append("未驗證此服務商，可用「發送測試」實測，可能收費。")
    else:
        if is_openai_luna(provider_key, model):
            notes.append("此模型沿用內建採樣設定，忽略採樣覆寫。")
        else:
            would_strip = (set(ChatRequest._DEFAULTS) - supported) - payload.keys()
        if would_strip:
            notes.append(f"已略過服務商唔支援的內建參數：{', '.join(sorted(would_strip))}。")
        unverified = (extra.keys() & payload.keys()) - supported - ChatRequest._STRUCTURAL_KEYS
        if unverified:
            would_strip.update(unverified)
            notes.append(f"手動參數可能唔支援，仍會送出：{', '.join(sorted(unverified))}。")
    if thinking.note and not (thinking.params.keys() & extra.keys()):
        notes.append(thinking.note)
    if llm.output_token_cap:
        notes.append(f"每次輸出上限 {llm.output_token_cap} tokens，包含長稿及備援。")
    else:
        notes.append("長稿可自動提高輸出上限，最高 32,768 tokens。")
    note = "\n".join(notes)

    return InspectorSummary(
        params=payload,
        sources=sources,
        would_strip=would_strip,
        note=note,
        provider_name=provider_name,
        model=model,
        provider_key=provider_key,
    )


def render_summary(summary: InspectorSummary) -> str:
    """把 summary 渲染成人話文字（測試與對話框共用）。"""
    lines: list[str] = []
    if summary.note:
        lines.append(summary.note)
        lines.append("")
    lines.append(f"服務商：{summary.provider_name} ｜ 模型：{summary.model}")
    lines.append("")
    lines.append("── 實際送出嘅請求 ──")
    lines.append(_redact(json.dumps(summary.params, ensure_ascii=False, indent=2)))
    lines.append("")
    lines.append("── 參數來源 ──")
    if summary.sources:
        for key, src in sorted(summary.sources.items()):
            value = summary.params.get(key)
            lines.append(f"[{src}] {key} = {_short(value)}")
    else:
        lines.append("（冇額外參數）")
    return _redact("\n".join(lines))


def _short(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 60 else text[:57] + "..."


def _redact(text: str) -> str:
    """把疑似 API key / 秘密字串遮走（payload 本體通常冇，保險用）。"""
    from utils.secrets import redact

    return redact(text, None)


class LLMInspectorDialog(QDialog):
    """預覽 dialog。`send_test` 係可選 callback：撳「發送測試」時呼叫。"""

    def __init__(
        self,
        summary: InspectorSummary,
        send_test: Callable[[Callable[[], bool]], dict[str, Any]] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._summary = summary
        self._send_test = send_test
        self._cancel_send = threading.Event()
        self.finished.connect(lambda _result: self._cancel_send.set())
        self.setWindowTitle("預覽實際請求")
        self.resize(760, 560)

        layout = QVBoxLayout(self)
        self._header = QLabel(textFormat=Qt.TextFormat.PlainText, wordWrap=True)
        layout.addWidget(self._header)

        self._payload_view = QPlainTextEdit(readOnly=True)
        self._payload_view.setFont(QFont("Consolas", 9))
        layout.addWidget(self._payload_view)

        self._result_view = QPlainTextEdit(readOnly=True, maximumHeight=140, placeholderText='（撳「發送測試」後顯示結果）')
        layout.addWidget(self._result_view)

        self._send_btn = QPushButton("發送測試", toolTip='會發出實際模型請求，可能收費。', clicked=self._on_send)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.addButton(self._send_btn, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._load(summary)

    def _load(self, summary: InspectorSummary) -> None:
        self._header.setText(
            f"服務商：{summary.provider_name} ｜ 模型：{summary.model}\n{summary.note}"
        )
        self._payload_view.setPlainText(render_summary(summary))

    def _on_send(self) -> None:
        if not self._send_test:
            self._result_view.setPlainText("未提供發送測試。")
            return
        self._send_btn.setEnabled(False)
        self._send_btn.setText("發送中...")
        self._cancel_send.clear()

        def run() -> None:
            try:
                text = _render_result(self._send_test(self._cancel_send.is_set))
            except Exception as exc:  # noqa: BLE001 —— dialog 唔好炸，顯示返錯誤
                text = f"發送失敗：{exc}"
            try:
                QMetaObject.invokeMethod(
                    self, "_finish_send", Qt.ConnectionType.QueuedConnection,
                    Q_ARG(str, text),
                )
            except RuntimeError:
                pass  # dialog 已關閉

        threading.Thread(target=run, daemon=True, name="llm-inspector-test").start()

    @Slot(str)
    def _finish_send(self, text: str) -> None:
        self._result_view.setPlainText(text)
        self._send_btn.setEnabled(True)
        self._send_btn.setText("發送測試")


def _render_result(result: dict[str, Any]) -> str:
    """發送測試結果 → 人話文字。"""
    lines: list[str] = []
    status = result.get("status", "?")
    lines.append(f"HTTP 狀態：{status}")
    if "error" in result:
        lines.append(f"錯誤：{result['error']}")
    if result.get("thinking_chars") is not None:
        lines.append(f"思考輸出：{result['thinking_chars']} 字")
    lines.append(f"耗時：{result.get('elapsed', 0.0):.1f}s")
    for w in result.get("warnings", []):
        lines.append(f"⚠ {w}")
    return "\n".join(lines)

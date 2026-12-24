"""
州州語音 - 自動更新對話框

啟動時發現新版本時彈出，顯示更新內容，支援一鍵下載安裝。
打包模式：下載 zip → 解壓核對 → 啟動安裝腳本 → 退出 app → 腳本替換文件 → 重啟。
開發模式：直接開瀏覽器下載。
"""

from __future__ import annotations

import errno
import hashlib
import threading
import time
import webbrowser
from pathlib import Path
from urllib.parse import urlsplit

import certifi
import urllib3

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from utils.logger import get_logger
from utils.paths import APP_DATA_DIR, APP_VERSION, IS_PACKAGED
from utils.update_installer import UpdateError, launch_installer, prepare_update
from utils.updater import RELEASES_URL, UpdateInfo, is_trusted_download_url

logger = get_logger("update_dialog")


_CANCELLED = "已取消"
_HTTP_ERRORS = urllib3.exceptions


def _friendly_error(err: Exception) -> str:
    """把例外轉成一句用戶看得明的原因；完整內容只寫入日誌。"""
    if isinstance(err, UpdateError):
        return str(err)
    if isinstance(err, _HTTP_ERRORS.NewConnectionError):
        return "無法連線到下載伺服器"
    if isinstance(err, _HTTP_ERRORS.TimeoutError):
        return "連線逾時，請檢查網絡後重試"
    if isinstance(err, _HTTP_ERRORS.SSLError):
        return "安全連線失敗"
    if isinstance(err, _HTTP_ERRORS.ProtocolError):
        return "下載途中連線中斷，請重試"
    if isinstance(err, OSError):
        return "磁碟空間不足" if err.errno == errno.ENOSPC else "無法寫入更新檔"
    return f"發生未預期的錯誤（{type(err).__name__}）"


class _DownloadRelay(QObject):
    """背景線程 → Qt 主線程的信號橋接。"""

    progress = Signal(int)        # 0-100
    detail = Signal(str)          # 狀態文字
    finished = Signal(bool, str)  # (success, error_or_path)
    prepared = Signal(bool, str)  # (success, error_or_new_root)


class UpdateDialog(QDialog):
    """自動更新對話框：顯示版本資訊 + 下載進度 + 一鍵更新。"""

    # 關閉時的使用者決定，由呼叫端讀取並寫回 config（U19）。
    # 沒有這個記錄的話，「稍後提醒」等於什麼都沒做，明天開機再彈一次。
    DECISION_SKIP = "skip"
    DECISION_LATER = "later"

    def __init__(self, info: UpdateInfo, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._info = info
        self._cancel = threading.Event()
        self._downloading = False
        self.decision: str = ""

        self.setWindowTitle("軟體更新")
        self.setFixedSize(460, 360)
        self.setWindowFlags(
            self.windowFlags()
            & ~Qt.WindowType.WindowContextHelpButtonHint
        )

        # Signal relay
        self._relay = _DownloadRelay()
        self._relay.progress.connect(self._on_progress)
        self._relay.detail.connect(lambda text: self._status.setText(text))
        self._relay.finished.connect(self._on_finished)
        self._relay.prepared.connect(self._on_prepared)

        self._build_ui()
        self._status.setWordWrap(True)

    # ── UI ──

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self, spacing=10)

        title = QLabel("新版本可用！", styleSheet='font-size: 18px; font-weight: bold;')
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(title)

        ver = QLabel(f"v{APP_VERSION}  →  v{self._info.remote_version}", styleSheet='font-size: 14px; color: #666;')
        ver.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(ver)

        lay.addSpacing(4)

        notes_label = QLabel("更新內容:", styleSheet='font-weight: bold;')
        lay.addWidget(notes_label)

        self._notes = QTextEdit(readOnly=True, maximumHeight=120)
        bullets = "\n".join(f"• {n}" for n in self._info.release_notes)
        self._notes.setPlainText(bullets or "（無更新說明）")
        lay.addWidget(self._notes)

        # Progress bar (hidden initially)
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setFixedHeight(20)
        self._progress.hide()
        lay.addWidget(self._progress)

        # Status label (hidden initially)
        self._status = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self._status.hide()
        lay.addWidget(self._status)

        lay.addStretch()

        # Buttons
        btn_row = QHBoxLayout()
        self._btn_skip = QPushButton("跳過此版本", toolTip='這個版本不再提示；有更新的版本時仍會通知')
        self._btn_skip.clicked.connect(lambda: self._decide(self.DECISION_SKIP))
        self._btn_later = QPushButton("稍後提醒（24 小時）")
        self._btn_later.clicked.connect(lambda: self._decide(self.DECISION_LATER))
        self._btn_update = QPushButton("立即更新", clicked=self._on_update_clicked)
        self._btn_update.setStyleSheet(
            "QPushButton { background: #0078d4; color: white; "
            "padding: 6px 20px; border-radius: 4px; font-weight: bold; }"
            "QPushButton:hover { background: #106ebe; }"
        )
        btn_row.addWidget(self._btn_skip)
        btn_row.addWidget(self._btn_later)
        btn_row.addStretch()
        self._btn_manual = QPushButton("手動下載")
        self._btn_manual.setToolTip("開啟下載頁，下載 ZIP 後解壓到新資料夾")
        self._btn_manual.clicked.connect(lambda: webbrowser.open(RELEASES_URL))
        self._btn_manual.hide()
        btn_row.addWidget(self._btn_manual)
        btn_row.addWidget(self._btn_update)
        lay.addLayout(btn_row)

    # ── Actions ──

    def _decide(self, decision: str) -> None:
        """記下使用者的選擇並關閉；呼叫端會把它寫回 config。"""
        self.decision = decision
        self.reject()

    def _on_update_clicked(self) -> None:
        if self._downloading:
            # Cancel
            self._cancel.set()
            return

        if not is_trusted_download_url(self._info.download_url):
            logger.warning("下載 URL 不可信: %s", self._info.download_url)
            return

        if not IS_PACKAGED:
            webbrowser.open(self._info.download_url)
            self.accept()
            return

        self._start_download()

    def _start_download(self) -> None:
        self._downloading = True
        self._cancel.clear()
        self._btn_update.setText("取消")
        self._btn_later.setEnabled(False)
        self._btn_manual.hide()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.show()
        self._status.setText("下載中...")
        self._status.show()

        threading.Thread(
            target=self._download_worker,
            args=(self._info.download_url, self._info.sha256, self._relay, self._cancel),
            daemon=True,
            name="update-download",
        ).start()

    @staticmethod
    def _download_worker(
        url: str, sha256: str, relay: _DownloadRelay, cancel: threading.Event,
    ) -> None:
        """在 daemon thread 中下載 zip，透過 relay 回報進度。"""
        dest = APP_DATA_DIR / "_update_tmp.zip"
        ok, result = False, _CANCELLED
        try:
            if len(sha256) != 64:
                raise UpdateError("版本資料缺少校驗碼")
            APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
            http = urllib3.PoolManager(
                num_pools=1, maxsize=1, retries=False,
                timeout=urllib3.Timeout(connect=10, read=30),
                cert_reqs="CERT_REQUIRED", ca_certs=certifi.where(),
            )
            resp = UpdateDialog._open_download(http, url)
            total = int(resp.headers.get("Content-Length", 0))
            if total < 1024:  # 小於 1KB 視為可疑
                raise UpdateError(f"更新檔大小異常（{total} bytes）")

            downloaded, last_report, digest = 0, 0.0, hashlib.sha256()
            with open(dest, "wb") as f:
                for chunk in resp.stream(65536):
                    if cancel.is_set():
                        break
                    f.write(chunk)
                    digest.update(chunk)
                    downloaded += len(chunk)
                    if time.monotonic() - last_report >= 0.2:
                        last_report = time.monotonic()
                        relay.progress.emit(int(downloaded * 100 / total))
                        relay.detail.emit(
                            f"下載中... {downloaded / 1024 ** 2:.1f} / {total / 1024 ** 2:.0f} MB"
                        )
            if not cancel.is_set():
                if digest.hexdigest() != sha256:
                    raise UpdateError("更新檔校驗碼不符，已刪除")
                ok, result = True, str(dest)
        except Exception as err:
            result = _friendly_error(err)
            logger.warning("更新下載失敗: %s", err, exc_info=True)

        if not ok:
            dest.unlink(missing_ok=True)
        relay.finished.emit(ok, result)

    @staticmethod
    def _open_download(http: urllib3.PoolManager, url: str) -> urllib3.BaseHTTPResponse:
        """手動跟蹤 redirect（GitHub releases URL 會返回 302），逐次核對主機。"""
        for hop in range(5):
            # 初始 URL 已在 _on_update_clicked 核對
            if hop and not is_trusted_download_url(url):
                raise UpdateError(f"下載來源不在可信清單（{urlsplit(url).netloc}）")
            resp = http.request("GET", url, preload_content=False, redirect=False)
            if resp.status == 200:
                return resp
            location = resp.headers.get("Location") if 300 <= resp.status < 400 else None
            if not location:
                raise UpdateError(f"下載伺服器回應 HTTP {resp.status}")
            url = location
        raise UpdateError("下載重新導向次數過多")

    @staticmethod
    def _prepare_worker(
        zip_path: str, relay: _DownloadRelay, cancel: threading.Event,
    ) -> None:
        """在 daemon thread 中解壓並核對更新檔。"""
        try:
            root = prepare_update(Path(zip_path), cancel)
            relay.prepared.emit(root is not None, str(root or _CANCELLED))
        except Exception as err:
            logger.warning("更新檔解壓失敗: %s", err, exc_info=True)
            relay.prepared.emit(False, _friendly_error(err))

    # ── Callbacks (main thread) ──

    def _on_progress(self, pct: int) -> None:
        self._progress.setValue(pct)

    def _on_finished(self, ok: bool, msg: str) -> None:
        if not ok or self._cancel.is_set():
            if ok:
                Path(msg).unlink(missing_ok=True)
            self._show_failure(msg)
            return

        logger.info("更新下載完成: %s", msg)
        self._status.setText("正在解壓及核對更新檔...")
        self._progress.setRange(0, 0)  # indeterminate
        threading.Thread(
            target=self._prepare_worker,
            args=(msg, self._relay, self._cancel),
            daemon=True,
            name="update-prepare",
        ).start()

    def _on_prepared(self, ok: bool, msg: str) -> None:
        if not ok or self._cancel.is_set():
            self._show_failure(msg)
            return
        try:
            launch_installer(Path(msg))
        except Exception as err:
            logger.error("啟動更新腳本失敗: %s", err, exc_info=True)
            self._show_failure("無法啟動安裝程式")
            return
        self._status.setText("即將重新啟動...")
        self._btn_update.setEnabled(False)
        QApplication.instance().quit()

    def _show_failure(self, reason: str) -> None:
        """回到可操作狀態；用戶自行取消時不當成錯誤。"""
        self._downloading = False
        self._btn_later.setEnabled(True)
        self._progress.setRange(0, 100)
        if self._cancel.is_set():
            self._progress.hide()
            self._status.hide()
            self._btn_update.setText("立即更新")
            return
        self._status.setText(f"更新失敗：{reason}")
        self._btn_update.setText("重試")
        self._btn_manual.show()

    # ── Close guard ──

    def reject(self) -> None:
        """Esc、跳過、稍後、關閉視窗都會經過這裡，一律停止下載。"""
        self._cancel.set()
        super().reject()

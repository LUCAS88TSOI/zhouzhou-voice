"""更新流程回歸測試（公開倉庫議題 6：下載停在 0%，沒有看得明的錯誤）。

以本機 HTTP 伺服器和真實安裝腳本測試，不用 mock 回應：舊測試把轉址寫死成
objects.githubusercontent.com，所以 GitHub 換了檔案主機也全部通過。
"""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

import utils.startup as startup
import utils.update_installer as installer
from utils.updater import UpdateInfo, is_trusted_download_url

_CHUNK = b"x" * 65536
_SHA256 = hashlib.sha256(_CHUNK * 100).hexdigest()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "https://evil.example.test/a.zip?sig=" + "s" * 900)
            self.end_headers()
            return
        if self.path == "/missing":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(_CHUNK) * 100))
        self.end_headers()
        try:
            for i in range(100):
                if self.path == "/truncated" and i == 5:
                    return
                self.wfile.write(_CHUNK)
                if self.path == "/slow":
                    time.sleep(0.05)
        except OSError:
            pass  # 測試取消下載時，用戶端可能先行關閉連線。


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.daemon_threads = True
    # daemon thread：測試結束時隨進程關閉
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_port}"


@pytest.fixture
def dialog(monkeypatch, tmp_path, server):
    from PySide6.QtWidgets import QApplication

    import gui.update_dialog as mod

    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(mod, "IS_PACKAGED", True)
    monkeypatch.setattr(mod, "APP_DATA_DIR", tmp_path)
    monkeypatch.setattr(
        mod, "is_trusted_download_url",
        lambda url: url.startswith(server) or is_trusted_download_url(url),
    )
    prepared: list[str] = []
    monkeypatch.setattr(
        mod.UpdateDialog, "_prepare_worker",
        staticmethod(lambda path, _relay, _cancel: prepared.append(path)),
    )

    def start(path: str, sha256: str = _SHA256):
        d = mod.UpdateDialog(UpdateInfo(True, "9.9.9", (), server + path, sha256))
        d._on_update_clicked()
        return d

    def wait(cond, seconds: float = 10) -> None:
        end = time.monotonic() + seconds
        while not cond() and time.monotonic() < end:
            qt.processEvents()
            time.sleep(0.01)
        assert cond()

    return start, wait, prepared


def _download_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "update-download"]


# ─────────────────── 下載 ───────────────────

def test_github_asset_host_is_trusted() -> None:
    base = "githubusercontent.com/github-production-release-asset/1/2?sig=x"
    assert is_trusted_download_url(f"https://release-assets.{base}")
    # 任何人都可上載內容的主機不可信
    assert not is_trusted_download_url(f"https://raw.{base}")
    assert not is_trusted_download_url(f"http://release-assets.{base}")


@pytest.mark.parametrize("path, expected", [
    ("/redirect", "evil.example.test"),
    ("/missing", "404"),
    ("/truncated", "連線中斷"),
])
def test_failure_is_readable_and_offers_manual_download(dialog, path, expected) -> None:
    start, wait, _ = dialog
    d = start(path)
    wait(lambda: d._btn_update.text() == "重試")
    text = d._status.text()
    assert expected in text
    assert len(text) < 60, text  # 舊版顯示 963 字，用戶只看到網址中段
    assert not d._btn_manual.isHidden()
    assert d._btn_later.isEnabled()


def test_success_moves_on_to_prepare(dialog) -> None:
    start, wait, prepared = dialog
    _d = start("/ok")
    wait(lambda: prepared)
    assert Path(prepared[0]).stat().st_size == len(_CHUNK) * 100


@pytest.mark.parametrize("sha256, expected", [("0" * 64, "校驗碼不符"), ("", "缺少校驗碼")])
def test_wrong_or_missing_checksum_is_rejected(dialog, tmp_path, sha256, expected) -> None:
    start, wait, prepared = dialog
    d = start("/ok", sha256)
    wait(lambda: d._btn_update.text() == "重試")
    assert expected in d._status.text()
    assert not prepared
    assert not list(tmp_path.glob("*.zip"))


@pytest.mark.parametrize("action", ["cancel", "esc", "skip", "close"])
def test_leaving_stops_download_and_never_installs(dialog, tmp_path, action) -> None:
    start, wait, prepared = dialog
    d = start("/slow")
    d.show()
    wait(lambda: "MB" in d._status.text())
    {"cancel": d._on_update_clicked, "esc": d.reject,
     "skip": d._btn_skip.click, "close": d.close}[action]()
    wait(lambda: not _download_threads() and not d._downloading)
    assert not prepared
    assert not list(tmp_path.glob("*.zip"))
    assert "失敗" not in d._status.text()


# ─────────────────── 解壓及安裝 ───────────────────

@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    """假的程式資料夾；路徑含中文、空格和 &。"""
    data, root = tmp_path / "陳 大文 & Co" / "data", tmp_path / "陳 大文 & Co" / "app"
    data.mkdir(parents=True)
    root.mkdir()
    (root / "VERSION").write_text("1.0")
    (root / "keep.txt").write_text("用戶自己的檔案", "utf-8")
    exe = root / "app.vbs"  # 不會彈出視窗的假主程式
    exe.write_text(
        'CreateObject("Scripting.FileSystemObject").CreateTextFile("started.txt")', "ascii"
    )
    monkeypatch.setattr(installer, "APP_DATA_DIR", data)
    monkeypatch.setattr(installer, "APP_ROOT", root)
    monkeypatch.setattr(installer, "APP_EXE", exe)
    return data, root


def _make_zip(data: Path, *, exe: bool = True) -> Path:
    path = data / "_update_tmp.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("main.dist/VERSION", "2.0")
        z.writestr("main.dist/sub/new.txt", "n" * 5000)
        if exe:
            z.writestr("main.dist/zhouzhou-voice.exe", "MZ")
    return path


def _install(monkeypatch, data: Path, root: Path) -> None:
    new_root = installer.prepare_update(_make_zip(data), threading.Event())
    old_app = subprocess.Popen(
        ["ping", "-n", "3", "127.0.0.1"], stdout=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    monkeypatch.setattr(installer.os, "getpid", lambda: old_app.pid)
    installer.launch_installer(new_root)
    time.sleep(0.8)
    assert (root / "VERSION").read_text() == "1.0", "舊程式未結束便開始複製"
    end = time.monotonic() + 45
    while (data / "_update.bat").exists() or not (root / "started.txt").exists():
        assert time.monotonic() < end, "安裝腳本沒有完成"
        time.sleep(0.1)
        old_app.poll()


def test_install_replaces_files_and_restarts(monkeypatch, sandbox) -> None:
    data, root = sandbox
    _install(monkeypatch, data, root)
    assert (root / "VERSION").read_text() == "2.0"
    assert (root / "sub/new.txt").exists()
    assert (root / "keep.txt").exists()
    assert list(data.iterdir()) == []
    assert installer.consume_update_failure() == ""


def test_locked_file_rolls_back_and_reports(monkeypatch, sandbox) -> None:
    data, root = sandbox
    (root / "sub").mkdir()
    (root / "sub/new.txt").write_text("old")
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.CreateFileW.restype = ctypes.c_void_p
    # 只容許他人讀取，模擬仍被佔用的 DLL
    handle = kernel32.CreateFileW(str(root / "sub/new.txt"), 0x80000000, 1, None, 3, 0, None)
    try:
        _install(monkeypatch, data, root)
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))
    assert (root / "VERSION").read_text() == "1.0"
    assert (root / "sub/new.txt").read_text() == "old"
    assert "已還原舊版" in installer.consume_update_failure()
    assert installer.consume_update_failure() == "", "同一次失敗只通知一次"


def test_corrupt_or_wrong_zip_is_rejected_before_exit(sandbox) -> None:
    data, _ = sandbox
    path = _make_zip(data)
    raw = bytearray(path.read_bytes())
    raw[raw.find(b"n" * 5000) + 100] ^= 0xFF
    path.write_bytes(raw)
    with pytest.raises(installer.UpdateError, match="損壞"):
        installer.prepare_update(path, threading.Event())
    with pytest.raises(installer.UpdateError, match="不完整"):
        installer.prepare_update(_make_zip(data, exe=False), threading.Event())
    assert list(data.iterdir()) == []


def test_cancel_during_extract_leaves_nothing(sandbox) -> None:
    data, _ = sandbox
    cancel = threading.Event()
    cancel.set()
    assert installer.prepare_update(_make_zip(data), cancel) is None
    assert list(data.iterdir()) == []


# ─────────────────── 開機自啟 ───────────────────

@pytest.mark.parametrize("exists, rewritten", [(True, False), (False, True)])
def test_repair_startup_only_when_target_missing(monkeypatch, tmp_path, exists, rewritten) -> None:
    exe = tmp_path / "my app" / "python.exe"
    exe.parent.mkdir()
    if exists:
        exe.touch()
    calls: list[bool] = []
    monkeypatch.setattr(startup.winreg, "OpenKey", lambda *_a: memoryview(b""))
    monkeypatch.setattr(startup.winreg, "QueryValueEx", lambda *_a: (f'"{exe}"', 1))
    monkeypatch.setattr(startup, "set_startup", calls.append)
    startup.repair_startup()
    assert bool(calls) is rewritten

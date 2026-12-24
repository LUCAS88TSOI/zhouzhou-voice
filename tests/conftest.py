"""全域測試安全網。"""

import os
import tempfile

import pytest

# 必須在載入任何程式模組之前執行：設定、歷史、日誌路徑都由用戶資料夾推算。
# 曾有測試用 monkeypatch.undo() 連路徑替換一併撤銷，把預設值寫進用戶真正的設定檔。
_TEST_HOME = tempfile.TemporaryDirectory(prefix="zhouzhou-test-", ignore_cleanup_errors=True)
os.environ["USERPROFILE"] = _TEST_HOME.name


@pytest.fixture(autouse=True)
def _no_real_app_restart(monkeypatch):
    """禁止測試真係 spawn 新程式進程（伺服器模式切換會呼叫 _restart_app）。

    好多舊測試用 MagicMock 做 config，`old.server != new.server` 必然成立；
    冇呢個安全網，跑測試會喺背景開一個真嘅州州語音。
    個別測試可以喺 instance 上再 mock `_restart_app` 嚟驗證有冇被呼叫。
    """
    monkeypatch.setattr("app.app.VoiceApp._restart_app", lambda self: None)

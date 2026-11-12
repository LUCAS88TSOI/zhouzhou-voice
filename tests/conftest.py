"""全域測試安全網。"""

import pytest


@pytest.fixture(autouse=True)
def _no_real_app_restart(monkeypatch):
    """禁止測試真係 spawn 新程式進程（伺服器模式切換會呼叫 _restart_app）。

    好多舊測試用 MagicMock 做 config，`old.server != new.server` 必然成立；
    冇呢個安全網，跑測試會喺背景開一個真嘅州州語音。
    個別測試可以喺 instance 上再 mock `_restart_app` 嚟驗證有冇被呼叫。
    """
    monkeypatch.setattr("app.app.VoiceApp._restart_app", lambda self: None)

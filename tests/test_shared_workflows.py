from unittest.mock import Mock

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from app.app import VoiceApp
from core.recording_db import RecordingDatabase, RecordingMeta
from gui.main_window import MainWindow
from llm.deadline import PolishDeadline


@pytest.mark.parametrize(("button", "choice"), [
    ("儲存並離開", "save"), ("放棄修改", "discard"), ("取消", "cancel"),
])
def test_unsaved_settings(monkeypatch, button, choice):
    qt = QApplication.instance() or QApplication([])
    parent = QWidget()

    def click(box):
        assert box.defaultButton().text() == "儲存並離開"
        next(b for b in box.buttons() if b.text() == button).click()

    monkeypatch.setattr(QMessageBox, "exec", click)
    assert MainWindow._ask_unsaved_settings(parent) == choice
    parent.deleteLater()
    qt.processEvents()


def test_previous_worker_cannot_release_new_generation():
    import threading

    app = object.__new__(VoiceApp)
    app._processing_lock = threading.Lock()
    app._flow_gen = 2
    app._is_repolishing = True
    app._end_exclusive(1)
    assert app._is_repolishing
    app._end_exclusive(2)
    assert not app._is_repolishing


def test_history_text_lookup_skips_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(RecordingDatabase, "DB_PATH", tmp_path / "records.db")
    db = RecordingDatabase()
    try:
        rid = db.insert(bytes(64000), 1, asr_text="原文")
        assert db.get_by_id(rid).audio_data
        record = db.get_by_id(rid, include_audio=False)
        assert isinstance(record, RecordingMeta) and record.asr_text == "原文"
        assert not hasattr(record, "audio_data")
    finally:
        db.close()


@pytest.mark.parametrize("cancel_first", [True, False])
def test_cancel_and_timeout_priority(cancel_first):
    now = Mock(side_effect=[0, 5])
    cancel = Mock(return_value=True)
    stop = PolishDeadline(1, 10, clock=now, cancel=cancel, cancel_first=cancel_first)
    assert stop()
    assert cancel.called == cancel_first
    assert stop.reason == ("" if cancel_first else "stall")

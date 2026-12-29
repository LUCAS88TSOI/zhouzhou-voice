"""異常分支保留診斷線索，不改變原有的後備行為。"""

from unittest import TestCase
from unittest.mock import Mock

from core import asr_process
from utils import updater


class TestFallbackLogging(TestCase):
    def test_closed_asr_queue_still_finishes_shutdown(self) -> None:
        asr = asr_process.ASRProcess(".")
        worker = Mock()
        worker.is_alive.side_effect = [True, False, False]
        asr._process = worker
        asr._queue_in.close()

        with self.assertLogs(asr_process.logger, level="WARNING") as logs:
            asr.stop()

        self.assertIn("ValueError", "\n".join(logs.output))
        self.assertFalse(asr.is_running)
        worker.terminate.assert_not_called()

    def test_version_fallback_does_not_log_raw_input(self) -> None:
        with self.assertLogs(updater.logger, level="DEBUG") as logs:
            self.assertTrue(updater._is_newer("2.private-value", "1.0"))

        output = "\n".join(logs.output)
        self.assertIn("版本", output)
        self.assertNotIn("private-value", output)

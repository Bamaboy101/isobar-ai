import importlib.util
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "kaggle_status", Path(__file__).resolve().parents[1] / "kaggle" / "status.py")
status = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(status)


def state(text):
    return status.classify(status.parse_status(text))


class KaggleStatusTests(unittest.TestCase):
    def test_every_complete_spelling_finishes(self):
        for text in ("complete", "COMPLETE", "KernelWorkerStatus.COMPLETE",
                     'bamaboy101/isobar has status "KernelWorkerStatus.COMPLETE"',
                     'bamaboy101/isobar has status "complete"'):
            self.assertEqual(state(text), "done", text)

    def test_error_and_cancel_stop(self):
        for text in ("ERROR", "error", "KernelWorkerStatus.ERROR", "CANCEL_REQUESTED",
                     'bamaboy101/isobar has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"'):
            self.assertEqual(state(text), "failed", text)

    def test_running_and_queued_keep_waiting(self):
        for text in ("running", "KernelWorkerStatus.RUNNING", 'x has status "KernelWorkerStatus.QUEUED"'):
            self.assertEqual(state(text), "running", text)


if __name__ == "__main__":
    unittest.main()

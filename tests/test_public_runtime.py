from datetime import datetime, timezone
import os
import unittest
from unittest.mock import patch
from services.public_runtime import PublicLimitError, consume_api_call, processing_slot


class PublicRuntimeTests(unittest.TestCase):
    @patch.dict(os.environ, {"APP_PUBLIC": "true"})
    def test_only_one_public_video_can_run_at_a_time(self):
        with processing_slot():
            with self.assertRaisesRegex(PublicLimitError, "Another video"):
                with processing_slot():
                    pass
        # The slot is released even when the previous context exits.
        with processing_slot():
            pass

    @patch.dict(os.environ, {"APP_PUBLIC": "true", "MAX_DAILY_GEMINI_CALLS": "2"})
    @patch("services.public_runtime.write_json")
    @patch("services.public_runtime.read_json")
    def test_daily_call_limit_blocks_before_provider_request(self, read, write):
        day = datetime.now(timezone.utc).date().isoformat()
        read.return_value = {"day": day, "count": 1}
        consume_api_call()
        self.assertEqual(write.call_args.args[1]["count"], 2)
        read.return_value = {"day": day, "count": 2}
        with self.assertRaisesRegex(PublicLimitError, "daily API"):
            consume_api_call()

    @patch.dict(os.environ, {"APP_PUBLIC": "false"})
    @patch("services.public_runtime.read_json")
    def test_local_runs_do_not_consume_public_allowance(self, read):
        consume_api_call()
        read.assert_not_called()

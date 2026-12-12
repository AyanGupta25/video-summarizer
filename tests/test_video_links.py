import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from services.pipeline import ProcessingError
from services.video_links import normalize_youtube_url, summarize_youtube


class VideoLinkTests(unittest.TestCase):
    def test_supported_youtube_links_are_canonicalized(self):
        expected = "https://www.youtube.com/watch?v=9hE5-98ZeCg"
        for link in (expected, "youtu.be/9hE5-98ZeCg?t=10", "https://m.youtube.com/watch?v=9hE5-98ZeCg&list=ignored",
                     "https://youtube.com/shorts/9hE5-98ZeCg", "https://youtube.com/embed/9hE5-98ZeCg"):
            with self.subTest(link=link):
                self.assertEqual(normalize_youtube_url(link), expected)

    def test_untrusted_hosts_and_non_video_links_are_rejected(self):
        for link in ("https://localhost/video.mp4", "file:///etc/passwd", "https://youtube.com.attacker.com/watch?v=9hE5-98ZeCg",
                     "https://youtube.com@127.0.0.1/watch?v=9hE5-98ZeCg", "https://youtube.com/playlist?list=123",
                     "https://youtube.com/watch?v=invalid", "https://youtube.com:1234/watch?v=9hE5-98ZeCg"):
            with self.subTest(link=link), self.assertRaises(ProcessingError):
                normalize_youtube_url(link)

    @patch("services.video_links._gemini_response")
    def test_video_uri_is_supplied_as_video_input_not_plain_text(self, generate):
        generate.return_value = {"status": "completed", "steps": [
            {"type": "thought", "summary": [{"text": "Do not display"}]},
            {"type": "model_output", "content": [{"type": "text", "text": "## Overview\nA verified video summary"}]}]}
        answer = summarize_youtube("https://youtu.be/9hE5-98ZeCg?t=123", "gemini-4-hydrogen", "test-key")
        self.assertNotIn("Do not display", answer)
        request = generate.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(payload["input"][1], {"type": "video", "uri": "https://www.youtube.com/watch?v=9hE5-98ZeCg"})
        self.assertFalse(payload["store"])
        self.assertNotIn("test-key", request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")

    @patch("services.video_links._gemini_response", return_value={"status": "completed", "steps": [
        {"type": "model_output", "content": [{"type": "text", "text": "VIDEO_UNAVAILABLE"}]}]})
    def test_unavailable_video_is_not_presented_as_a_summary(self, _):
        with self.assertRaisesRegex(ProcessingError, "could not access"):
            summarize_youtube("https://youtu.be/9hE5-98ZeCg", "model", "test-key")

    @patch("services.video_links._gemini_response", side_effect=HTTPError("https://example.com", 400, "bad video", {}, None))
    def test_restricted_video_has_actionable_error(self, _):
        with self.assertRaisesRegex(ProcessingError, "Try uploading"):
            summarize_youtube("https://youtu.be/9hE5-98ZeCg", "model", "test-key")

    @patch("services.video_links._gemini_response")
    def test_invalid_url_never_reaches_the_provider(self, generate):
        with self.assertRaises(ProcessingError):
            summarize_youtube("https://127.0.0.1/private", "model", "test-key")
        generate.assert_not_called()

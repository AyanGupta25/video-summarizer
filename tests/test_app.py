"""Exercise the complete UI flow without uploading private media or calling APIs."""
import io
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from services.pipeline import ProcessingError, Segment


class FakeUpload(io.BytesIO):
    name = "sample.mp4"
    size = 12


class AppTests(unittest.TestCase):
    def test_youtube_summary_and_switch_back_to_upload(self):
        source = str(Path(__file__).resolve().parents[1] / "app" / "main.py")
        with patch("streamlit.video"), patch("services.video_links.summarize_youtube", return_value="## Overview\nVideo notes") as summarize:
            app = AppTest.from_file(source).run(timeout=30)
            app.radio(key="video_source").set_value("YouTube link").run()
            app.text_input(key="youtube_url").set_value("https://youtu.be/9hE5-98ZeCg").run()
            app.text_input[1].set_value("test-key").run()
            app.button(key="summarize_link").click().run(timeout=30)
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["youtube_summary"], "## Overview\nVideo notes")
            self.assertEqual(summarize.call_args.args[0], "https://www.youtube.com/watch?v=9hE5-98ZeCg")
            app.radio(key="video_source").set_value("Upload a video").run()
            self.assertFalse(app.exception)
            self.assertNotIn("youtube_summary", app.session_state)

    def test_invalid_youtube_link_disables_summary_button(self):
        source = str(Path(__file__).resolve().parents[1] / "app" / "main.py")
        app = AppTest.from_file(source).run(timeout=30)
        app.radio(key="video_source").set_value("YouTube link").run()
        app.text_input(key="youtube_url").set_value("https://example.com/video.mp4").run()
        self.assertTrue(app.button(key="summarize_link").disabled)
        self.assertIn("single YouTube", app.error[0].value)

    @patch.dict(os.environ, {"GEMINI_API_KEY": "server-secret-must-never-reach-browser", "APP_PUBLIC": "true"})
    def test_server_key_is_not_sent_to_password_widget(self):
        source = str(Path(__file__).resolve().parents[1] / "app" / "main.py")
        app = AppTest.from_file(source).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.text_input[1].value, "")
        self.assertNotIn("server-secret-must-never-reach-browser", str([item.value for item in app.text_input]))
        self.assertTrue(app.text_input[0].disabled)
        self.assertEqual(app.selectbox[0].options, ["tiny", "base"])

    def test_invalid_gemini_access_stops_before_transcription(self):
        uploaded = FakeUpload(b"sample video")
        source = str(Path(__file__).resolve().parents[1] / "app" / "main.py")
        with patch("streamlit.file_uploader", return_value=uploaded), \
             patch("streamlit.video"), \
             patch("services.pipeline.load_recording_checkpoint", return_value=None), \
             patch("services.pipeline.check_gemini_connection", side_effect=ProcessingError("Invalid key")), \
             patch("services.pipeline.extract_audio") as extract, \
             patch("services.pipeline.transcribe_recording") as speech:
            app = AppTest.from_file(source).run(timeout=30)
            app.text_input[1].set_value("test-key").run()
            app.button(key="run_summary").click().run(timeout=30)
            self.assertFalse(app.exception)
            self.assertIn("Invalid key", app.error[0].value)
            extract.assert_not_called()
            speech.assert_not_called()

    def test_saved_transcript_restores_in_new_session_without_audio_processing(self):
        uploaded = FakeUpload(b"sample video")
        source = str(Path(__file__).resolve().parents[1] / "app" / "main.py")
        saved = ([Segment(0, 1, "Saved fact")], "en", 16000, True)
        with patch("streamlit.file_uploader", return_value=uploaded), \
             patch("streamlit.video"), \
             patch("services.pipeline.check_gemini_connection"), \
             patch("services.pipeline.load_recording_checkpoint", return_value=saved), \
             patch("services.pipeline.extract_audio") as extract, \
             patch("services.pipeline.transcribe_recording") as speech, \
             patch("services.pipeline.summarize", return_value="Saved fact summary"):
            app = AppTest.from_file(source).run(timeout=30)
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["segments"], saved[0])
            app.text_input[1].set_value("test-key").run()
            app.button(key="run_summary").click().run(timeout=30)
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["summary"], "Saved fact summary")
            extract.assert_not_called()
            speech.assert_not_called()

    def test_failed_summary_reuses_transcript_on_retry(self):
        uploaded = FakeUpload(b"sample video")
        source = str(Path(__file__).resolve().parents[1] / "app" / "main.py")
        with patch("streamlit.file_uploader", return_value=uploaded), \
             patch("streamlit.video"), \
             patch("services.pipeline.check_gemini_connection"), \
             patch("services.pipeline.extract_audio"), \
             patch("services.pipeline.load_recording_checkpoint", return_value=None), \
             patch("services.pipeline.transcribe_recording", return_value=([Segment(0, 1, "A test fact.")], "en")) as transcribe, \
             patch("services.pipeline.summarize", side_effect=[ProcessingError("Gemini temporarily unavailable"), "## Overview\nA test fact."]) as summarize:
            app = AppTest.from_file(source).run(timeout=30)
            app.text_input[1].set_value("test-key").run()
            app.button(key="run_summary").click().run(timeout=30)
            self.assertFalse(app.exception)
            self.assertIn("temporarily unavailable", app.error[0].value)
            self.assertTrue(app.session_state["segments"])
            # A regular script rerun must preserve the transcript and expose retry.
            app.run()
            self.assertEqual(app.button(key="run_summary").label, "Retry summary")
            app.button(key="run_summary").click().run(timeout=30)
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["summary"], "## Overview\nA test fact.")
            self.assertEqual(transcribe.call_count, 1)
            self.assertEqual(summarize.call_count, 2)


if __name__ == "__main__":
    unittest.main()

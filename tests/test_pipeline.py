import io
import json
from pathlib import Path
import tempfile
import subprocess
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from services.pipeline import (ProcessingError, Segment, chunk_transcript,
                               extract_audio, gemini_generate, summarize, timestamp, transcribe, whisper_model)


class PipelineTests(unittest.TestCase):
    @patch("services.pipeline._gemini_response")
    def test_output_limit_retries_with_larger_budget_and_low_thinking(self, response):
        response.side_effect = [
            {"candidates": [{"finishReason": "MAX_TOKENS"}]},
            {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "Complete summary"}]}}]},
        ]
        progress = Mock()
        self.assertEqual(gemini_generate("source", "gemini-4-hydrogen", "test-key", progress=progress), "Complete summary")
        requests = [json.loads(call.args[0].data) for call in response.call_args_list]
        self.assertEqual([r["generationConfig"]["maxOutputTokens"] for r in requests], [8192, 16384])
        self.assertEqual(requests[0]["generationConfig"]["thinkingConfig"], {"thinkingLevel": "LOW"})
        self.assertIn("larger token budget", progress.call_args.args[0])

    @patch("services.pipeline._gemini_response", return_value={"candidates": [{"finishReason": "MAX_TOKENS"}]})
    def test_output_limit_retry_is_bounded(self, response):
        with self.assertRaisesRegex(ProcessingError, "even after increasing"):
            gemini_generate("source", "gemini-4-hydrogen", "test-key")
        self.assertEqual(response.call_count, 2)

    @patch("services.pipeline.time.sleep")
    @patch("services.pipeline.urlopen")
    def test_temporary_gemini_error_recovers_without_transcription(self, connect, sleep):
        success = Mock()
        success.__enter__ = Mock(return_value=io.BytesIO(json.dumps({
            "candidates": [{"content": {"parts": [{"text": "Recovered summary"}]}}]
        }).encode()))
        success.__exit__ = Mock(return_value=False)
        connect.side_effect = [HTTPError("https://example.com", 503, "unavailable", {}, None), success]
        progress = Mock()
        self.assertEqual(gemini_generate("source", "model", "test-key", progress=progress), "Recovered summary")
        self.assertEqual(connect.call_count, 2)
        sleep.assert_called_once_with(2)
        self.assertIn("Retrying", progress.call_args.args[0])

    @patch("services.pipeline.time.sleep")
    @patch("services.pipeline.urlopen", side_effect=HTTPError("https://example.com", 503, "unavailable", {}, None))
    def test_temporary_gemini_retries_are_bounded(self, connect, sleep):
        with self.assertRaisesRegex(ProcessingError, "after 3 attempts"):
            gemini_generate("source", "model", "test-key")
        self.assertEqual(connect.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [2, 4])

    @patch("services.pipeline.gemini_generate", return_value="Summary")
    def test_short_transcript_needs_only_one_api_call(self, generate):
        summarize([Segment(0, 1, "Speech evidence")], "model", "test-key")
        generate.assert_called_once()
        self.assertIn("Speech evidence", generate.call_args.args[0])

    @patch("services.pipeline.whisper_model")
    def test_fast_transcription_preserves_segments_and_reports_progress(self, loader):
        from types import SimpleNamespace
        loader.return_value.transcribe.return_value = (
            iter([Segment(0, 10, " First idea. "), Segment(10, 20, "Second idea.")]),
            SimpleNamespace(duration=20, language="en"))
        progress = Mock()
        segments, language = transcribe(Path("input.wav"), language="en", progress=progress)
        self.assertEqual(language, "en")
        self.assertEqual(segments[0].text, "First idea.")
        self.assertEqual(len(segments), 2)
        options = loader.return_value.transcribe.call_args.kwargs
        self.assertEqual(options["beam_size"], 1)
        self.assertEqual(options["best_of"], 1)
        self.assertEqual(options["language"], "en")
        self.assertEqual(progress.call_args.args[:2], (20, 20))

    @patch("services.pipeline.whisper_model")
    def test_accuracy_mode_retains_beam_search(self, loader):
        from types import SimpleNamespace
        loader.return_value.transcribe.return_value = (
            iter([Segment(0, 1, "Speech")]), SimpleNamespace(duration=1, language="en"))
        transcribe(Path("input.wav"), fast=False)
        self.assertEqual(loader.return_value.transcribe.call_args.kwargs["beam_size"], 5)

    @patch("services.pipeline.whisper_model", side_effect=RuntimeError("model load error"))
    def test_model_load_failure_is_distinguished_from_decoding(self, _):
        with self.assertLogs("services.pipeline", level="ERROR"):
            with self.assertRaisesRegex(ProcessingError, "Could not load.*base.*RuntimeError"):
                transcribe(Path("unused.wav"))

    @patch("faster_whisper.WhisperModel")
    def test_cached_speech_model_load_does_not_download(self, constructor):
        whisper_model.cache_clear()
        try:
            whisper_model("base")
            self.assertTrue(constructor.call_args.kwargs["local_files_only"])
            self.assertEqual(constructor.call_count, 1)
        finally:
            whisper_model.cache_clear()

    @patch("faster_whisper.WhisperModel")
    def test_missing_speech_model_falls_back_to_download(self, constructor):
        from huggingface_hub.errors import LocalEntryNotFoundError
        whisper_model.cache_clear()
        constructor.side_effect = [LocalEntryNotFoundError("not cached"), object()]
        try:
            whisper_model("base")
            self.assertEqual(constructor.call_count, 2)
            self.assertNotIn("local_files_only", constructor.call_args.kwargs)
        finally:
            whisper_model.cache_clear()

    def test_long_segment_is_bounded_and_text_is_preserved(self):
        text = "a" * 2000
        chunks = chunk_transcript([Segment(65, 90, text)], max_chars=200)
        self.assertTrue(all(len(chunk) <= 200 for chunk in chunks))
        restored = "".join(line.split("] ", 1)[1] for chunk in chunks for line in chunk.splitlines())
        self.assertEqual(restored, text)
        self.assertIn("[00:01:05]", chunks[0])

    def test_hour_timestamps(self):
        self.assertEqual(timestamp(3661.9), "01:01:01")

    def test_whisper_audio_decoder_accepts_generated_wave(self):
        import wave
        from faster_whisper.audio import decode_audio

        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "silence.wav"
            with wave.open(str(audio), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(16000)
                output.writeframes(b"\x00\x00" * 16000)
            self.assertEqual(len(decode_audio(str(audio))), 16000)

    @patch("services.pipeline.urlopen", side_effect=URLError("offline"))
    def test_unavailable_model_server_has_actionable_error(self, _):
        with self.assertRaisesRegex(ProcessingError, "internet connection"):
            gemini_generate("test", "model", "test-key")

    @patch("services.pipeline.gemini_generate", return_value="Source notes [00:00:01]")
    def test_chunk_summaries_feed_final_summary(self, generate):
        summarize([Segment(1, 5, "Evidence. " * 2000)], "model", "test-key")
        self.assertGreater(generate.call_count, 2)
        self.assertIn("Source notes [00:00:01]", generate.call_args.args[0])

    @patch("services.pipeline.urlopen")
    def test_gemini_request_and_response(self, connect):
        connect.return_value.__enter__.return_value = io.BytesIO(json.dumps({
            "candidates": [{"content": {"parts": [{"text": "hidden", "thought": True}, {"text": "Summary"}]}, "finishReason": "STOP"}]
        }).encode())
        self.assertEqual(gemini_generate("source", "gemini-4-hydrogen", "test-key"), "Summary")
        request = connect.call_args.args[0]
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")
        self.assertNotIn("test-key", request.full_url)
        self.assertEqual(json.loads(request.data)["contents"][0]["parts"][0]["text"], "source")

    @patch("services.pipeline.urlopen")
    def test_key_required_before_network_request(self, connect):
        with self.assertRaisesRegex(ProcessingError, "API key"):
            summarize([Segment(0, 1, "Speech")], "gemini-4-hydrogen", "")
        connect.assert_not_called()

    @patch("services.pipeline.urlopen", side_effect=HTTPError("https://example.com", 429, "limit", {}, None))
    def test_quota_error_is_actionable(self, _):
        with self.assertRaisesRegex(ProcessingError, "quota"):
            gemini_generate("source", "gemini-4-hydrogen", "test-key")

    def test_empty_transcript_is_rejected(self):
        with self.assertRaises(ProcessingError):
            summarize([], "model", "test-key")

    def test_invalid_video_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "bad.mp4"
            source.write_bytes(b"not a video")
            with self.assertRaisesRegex(ProcessingError, "audio track"):
                extract_audio(source, Path(directory) / "audio.wav")

    def test_real_media_audio_extraction_and_missing_audio(self):
        import imageio_ffmpeg
        import wave

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video, audio = root / "sample.mp4", root / "audio.wav"
            subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=size=32x32:rate=1",
                            "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-t", "1",
                            "-c:v", "mpeg4", "-c:a", "aac", str(video)], check=True)
            extract_audio(video, audio)
            with wave.open(str(audio)) as recording:
                self.assertEqual(recording.getframerate(), 16000)
                self.assertEqual(recording.getnchannels(), 1)
                self.assertGreater(recording.getnframes(), 10000)
            muted = root / "muted.mp4"
            subprocess.run([ffmpeg, "-v", "error", "-i", str(video), "-an", "-c:v", "copy", str(muted)], check=True)
            with self.assertRaisesRegex(ProcessingError, "audio track"):
                extract_audio(muted, root / "muted.wav")


if __name__ == "__main__":
    unittest.main()

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from services.pipeline import (ProcessingError, Segment, load_recording_checkpoint,
                               summarize, transcribe_recording)


class LongRecordingTests(unittest.TestCase):
    @patch("services.pipeline.transcribe")
    def test_interrupted_transcription_resumes_blocks_and_preserves_timestamps(self, speech):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio, checkpoint = root / "audio.wav", root / "transcript.json"
            with wave.open(str(audio), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(16000)
                output.writeframes(b"\x00\x00" * (11 * 16000))
            speech.side_effect = [([Segment(0, 3, "First block")], "en"), ProcessingError("interrupted")]
            with self.assertRaisesRegex(ProcessingError, "interrupted"):
                transcribe_recording(audio, checkpoint=checkpoint, chunk_seconds=5)
            saved = load_recording_checkpoint(checkpoint)
            self.assertEqual(saved[2], 5 * 16000)
            self.assertFalse(saved[3])
            speech.reset_mock()
            speech.side_effect = [([Segment(0, 3, "Second block")], "en"), ([Segment(0, 1, "Last block")], "en")]
            segments, language = transcribe_recording(audio, checkpoint=checkpoint, chunk_seconds=5)
            self.assertEqual([s.start for s in segments], [0, 5, 10])
            self.assertEqual([s.text for s in segments], ["First block", "Second block", "Last block"])
            self.assertEqual(speech.call_count, 2)
            self.assertEqual(language, "en")
            speech.reset_mock()
            # A completed job restores without even opening its original audio.
            restored, _ = transcribe_recording(root / "removed.wav", checkpoint=checkpoint)
            self.assertEqual(restored, segments)
            speech.assert_not_called()

    @patch("services.pipeline.gemini_generate")
    def test_two_hour_transcript_uses_bounded_requests_and_multiple_reduction_passes(self, generate):
        segments = [Segment(i * 10, (i + 1) * 10, f"Unique point {i}. " + "networking evidence " * 20) for i in range(720)]
        note = "[00:00:00] Evidence-backed topic. " * 35
        generate.return_value = note
        summarize(segments, "model", "test-key")
        prompts = [call.args[0] for call in generate.call_args_list]
        self.assertGreater(len(prompts), 40)
        self.assertTrue(all(len(prompt) < 9000 for prompt in prompts))
        mapped = "\n".join(prompt for prompt in prompts if "<transcript>" in prompt)
        for i in range(720):
            self.assertIn(f"Unique point {i}.", mapped)
        self.assertGreater(sum("Condense these" in prompt for prompt in prompts), 1)

    @patch("services.pipeline.gemini_generate")
    def test_summary_retry_reuses_saved_sections_and_final_result(self, generate):
        segments = [Segment(i, i + 1, f"Evidence {i}. " + "text " * 100) for i in range(50)]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_dir = Path(directory)
            generate.side_effect = ["Saved section one", "Saved section two", ProcessingError("server down")]
            with self.assertRaisesRegex(ProcessingError, "server down"):
                summarize(segments, "model", "test-key", checkpoint_dir=checkpoint_dir)
            saved_prompts = [call.args[0] for call in generate.call_args_list[:2]]
            generate.reset_mock()
            generate.side_effect = None
            generate.return_value = "Complete evidence notes"
            result = summarize(segments, "model", "test-key", checkpoint_dir=checkpoint_dir)
            retried_prompts = [call.args[0] for call in generate.call_args_list]
            self.assertTrue(all(prompt not in retried_prompts for prompt in saved_prompts))
            generate.reset_mock()
            self.assertEqual(summarize(segments, "model", "test-key", checkpoint_dir=checkpoint_dir), result)
            generate.assert_not_called()
            files = "".join(p.read_text() for p in checkpoint_dir.glob("*.json"))
            self.assertNotIn("test-key", files)


if __name__ == "__main__":
    unittest.main()

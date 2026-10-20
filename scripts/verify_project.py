"""Real video verification. --live also tests the configured Gemini account."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
import imageio_ffmpeg
from services.pipeline import (ProcessingError, extract_audio, summarize,
                               transcribe_recording, transcript_text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Use the configured Gemini key (API quota applies)")
    parser.add_argument("--long", action="store_true", help="Verify an 11-minute speech video near the 200 MB upload limit")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    folder = ROOT / "data" / ("verification-long" if args.long else "verification")
    folder.mkdir(parents=True, exist_ok=True)
    audio_source = ROOT / "data" / "samples" / "jfk.flac"
    audio_source.parent.mkdir(parents=True, exist_ok=True)
    if not audio_source.exists():
        urlretrieve("https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/tests/data/jfk.flac", audio_source)
    video = folder / "sample-test.mp4"
    if not video.exists():
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x152536:s=640x360:r=10"]
        if args.long:
            command += ["-stream_loop", "-1"]
        command += ["-i", str(audio_source), "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac"]
        if args.long:
            command += ["-t", "660", "-b:v", "2200k", "-minrate", "2200k", "-maxrate", "2200k",
                        "-bufsize", "4400k", "-x264-params", "nal-hrd=cbr"]
        subprocess.run(command + [str(video)], check=True)
    if video.stat().st_size > 200 * 1024 * 1024:
        raise RuntimeError("Generated test video exceeds the upload limit")
    started = time.monotonic()
    audio = folder / "audio.wav"
    extract_audio(video, audio)
    segments, language = transcribe_recording(audio, "base", language="en",
        checkpoint=folder / "transcript.json", progress=lambda done, total, message: None)
    text = transcript_text(segments)
    if "country" not in text.lower() or "ask" not in text.lower():
        raise RuntimeError("The speech sample transcript did not contain the expected source evidence.")
    (folder / "transcript.txt").write_text(text, encoding="utf-8")
    report = {"real_video": True, "source": "SYSTRAN/faster-whisper tests/data/jfk.flac",
              "repeated_speech_test": args.long,
              "video_bytes": video.stat().st_size, "duration_seconds": round(segments[-1].end, 2),
              "transcription": "passed", "language": language, "summary": "not requested"}
    if args.live:
        key = os.getenv("GEMINI_API_KEY", "")
        if not key:
            raise ProcessingError("GEMINI_API_KEY is missing; enter it in .env to run live verification.")
        summary = summarize(segments, os.getenv("GEMINI_MODEL", "gemini-4-hydrogen"), key,
            "Balanced", progress=print, checkpoint_dir=folder / "summaries")
        if not all(heading.lower() in summary.lower() for heading in ("overview", "key takeaways", "timestamped")):
            raise RuntimeError("The live summary did not include the requested sections.")
        (folder / "summary.md").write_text(summary, encoding="utf-8")
        report["summary"] = "passed"
    report["elapsed_seconds"] = round(time.monotonic() - started, 1)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Test video:", video)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ProcessingError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)

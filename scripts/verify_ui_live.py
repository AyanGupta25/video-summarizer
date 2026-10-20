"""Run the real app flow with test videos and a simulated file-upload selection."""
import io
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest


class Upload(io.BytesIO):
    def __init__(self, path):
        super().__init__(path.read_bytes())
        self.name = path.name
        self.size = path.stat().st_size


def main():
    reports = []
    for folder_name in ("verification", "verification-long"):
        folder = ROOT / "data" / folder_name
        video = folder / "sample-test.mp4"
        if not video.exists():
            raise RuntimeError("Run verify_project.py --live and --live --long first")
        started = time.monotonic()
        with patch("streamlit.file_uploader", return_value=Upload(video)):
            app = AppTest.from_file(str(ROOT / "app" / "main.py")).run(timeout=30)
            if app.exception:
                raise RuntimeError("App failed at startup")
            app.selectbox[1].set_value("English").run(timeout=30)
            app.button(key="run_summary").click().run(timeout=600)
            if app.exception or app.error:
                raise RuntimeError("App processing failed: " + "; ".join(item.value for item in app.error))
            summary = app.session_state["summary"]
            segments = app.session_state["segments"]
            if not summary.strip() or not segments:
                raise RuntimeError("App completed without summary or transcript")
            reports.append({"video_bytes": video.stat().st_size, "ui_flow": "passed",
                "transcript_segments": len(segments), "summary_characters": len(summary),
                "elapsed_seconds": round(time.monotonic() - started, 1)})
            print(json.dumps(reports[-1]), flush=True)
    (ROOT / "data" / "verification" / "ui-report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

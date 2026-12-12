"""Run from the project root: python -m streamlit run app/main.py."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
import secrets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
from dotenv import load_dotenv
from services.pipeline import (ProcessingError, extract_audio, summarize, transcribe_recording,
                               transcript_text, load_recording_checkpoint, check_gemini_connection)
from services.public_runtime import PublicLimitError, processing_slot, public_mode
from services.video_links import normalize_youtube_url, summarize_youtube

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def setting(name, default=""):
    if name in os.environ:
        return os.environ[name]
    try:
        return str(st.secrets.get(name, default))
    except FileNotFoundError:
        return default


for setting_name in ("APP_PUBLIC", "MAX_DAILY_GEMINI_CALLS"):
    value = setting(setting_name)
    if value:
        os.environ[setting_name] = value

st.set_page_config(page_title="Video Notes | Video Summarizer", page_icon="▶", layout="wide")
st.caption("VIDEO NOTES · VIDEO SUMMARY WORKSPACE")
st.title("Turn a video into clear notes.")
st.write("Upload a recording or paste a public YouTube link to capture the key ideas and moments that matter.")
sample_video = Path(__file__).resolve().parents[1] / "data" / "verification" / "sample-test.mp4"
if sample_video.exists():
    with st.expander("Try the verified sample video"):
        st.write("Download this short speech video, then select it below to test the complete workflow.")
        st.download_button("Download test video", sample_video.read_bytes(),
                           "sample-test.mp4", "video/mp4", key="sample_download")

with st.sidebar:
    st.header("Processing settings")
    model = st.text_input("Gemini model", setting("GEMINI_MODEL", "gemini-4-hydrogen"), disabled=public_mode())
    server_key = setting("GEMINI_API_KEY")
    visitor_key = st.text_input("Gemini API key", type="password", value="",
        help="Optional when the server connection is configured. Your key is used only for this session.")
    api_key = visitor_key.strip() or server_key
    if server_key:
        st.caption("Server Gemini connection is configured. No key entry is needed.")
    st.link_button("Get a Gemini API key", "https://aistudio.google.com/apikey")
    choices = ["tiny", "base"] if public_mode() else ["tiny", "base", "small", "medium"]
    default = setting("WHISPER_MODEL", "base")
    whisper = st.selectbox("Speech model", choices, index=choices.index(default) if default in choices else 1)
    fast = st.toggle("Faster transcription", value=True,
                     help="Uses a single decoding path and fewer retries. May reduce recognition accuracy.")
    speech_language = st.selectbox("Spoken language", ["Auto-detect", "English", "Hindi"])
    language_code = {"Auto-detect": None, "English": "en", "Hindi": "hi"}[speech_language]
    st.caption("For faster runs, keep Faster transcription on. Tiny is the quickest speech model but may be less accurate and needs a separate first download.")
    length = st.select_slider("Summary length", ["Brief", "Balanced", "Detailed"], value="Balanced")
    st.caption("CPU transcription · first use downloads the speech model. Larger speech models need more memory and time.")
    st.caption("Audio is transcribed on the app server. Transcript text is sent to Google Gemini for summarization. API usage is subject to the configured project's quota and billing settings.")
    connection_id = hashlib.sha256((model.strip() + "\n" + api_key.strip()).encode()).hexdigest()
    if st.button("Check Gemini connection", key="check_gemini", disabled=not model.strip() or not api_key.strip()):
        try:
            with st.spinner("Checking Gemini key and model access..."):
                check_gemini_connection(model.strip(), api_key.strip())
            st.session_state.connection_id = connection_id
            st.success("Gemini connection verified.")
        except (ProcessingError, PublicLimitError) as exc:
            st.error(str(exc))

source_mode = st.radio("Video source", ["Upload a video", "YouTube link"], horizontal=True, key="video_source")
if st.session_state.get("active_input_mode") != source_mode:
    for state_key in ("source_id", "segments", "summary", "language", "summary_settings",
                      "speech_settings", "summary_options", "active_job", "youtube_summary", "youtube_request"):
        st.session_state.pop(state_key, None)
    st.session_state.active_input_mode = source_mode

if source_mode == "YouTube link":
    raw_url = st.text_input("YouTube video link", placeholder="https://www.youtube.com/watch?v=...", key="youtube_url", max_chars=2048)
    canonical_url = None
    if raw_url.strip():
        try:
            canonical_url = normalize_youtube_url(raw_url)
        except ProcessingError as exc:
            st.error(str(exc))
    st.caption("Supports public YouTube videos and Shorts. Private, unlisted, restricted, deleted, and playlist-only links may not work. Video length and API quota limits are set by Gemini.")
    st.caption("Gemini reads the linked video directly. Link mode provides summary downloads; upload a video if you also need a downloadable transcript. Speech-model settings apply to uploads.")
    request_id = (canonical_url, model.strip(), length)
    if st.session_state.get("youtube_request") != request_id:
        st.session_state.pop("youtube_summary", None)
        st.session_state.youtube_request = request_id
    if canonical_url:
        st.video(canonical_url)
    if st.button("Summarize link", type="primary", key="summarize_link",
                 disabled=not canonical_url or not api_key.strip() or not model.strip()):
        try:
            with st.status("Reading your YouTube video...", expanded=True) as link_status, processing_slot():
                answer = summarize_youtube(canonical_url, model.strip(), api_key.strip(), length,
                    progress=lambda message: link_status.update(label=message))
                st.session_state.youtube_summary = answer
                link_status.update(label="Your video notes are ready", state="complete", expanded=False)
        except (ProcessingError, PublicLimitError) as exc:
            link_status.update(label="Link processing stopped", state="error", expanded=False)
            st.error(str(exc))
        except Exception as exc:
            link_status.update(label="Link processing stopped", state="error", expanded=False)
            st.error(f"Could not process the link ({type(exc).__name__}).")
            st.code(str(exc).replace(api_key.strip(), "[REDACTED]")[:1000])
    if st.session_state.get("youtube_summary"):
        st.markdown(st.session_state.youtube_summary)
        st.download_button("Download summary", st.session_state.youtube_summary,
                           "youtube-summary.md", "text/markdown", key="youtube_summary_download")
        st.caption("Check important claims and timestamps against the source video.")
    st.stop()

uploaded = st.file_uploader("Choose a video", type=["mp4", "mov", "mkv", "webm", "avi", "m4v"],
                            help="Maximum 200 MB. Spoken content only; slides and visual-only content are not analyzed.")
identity = None
if uploaded:
    identity = hashlib.sha256(uploaded.getbuffer()).hexdigest()
if st.session_state.get("source_id") != identity:
    for key in ("segments", "summary", "language", "summary_settings"):
        st.session_state.pop(key, None)
    st.session_state.source_id = identity

if uploaded:
    speech_settings = (whisper, fast, language_code)
    job_key = hashlib.sha256(("job-v1" + identity + repr(speech_settings)).encode()).hexdigest()
    if public_mode():
        if "visitor_scope" not in st.session_state:
            st.session_state.visitor_scope = secrets.token_hex(16)
        job_key = st.session_state.visitor_scope + "-" + job_key
    if st.session_state.get("active_job") != job_key:
        for key in ("segments", "summary", "language", "summary_settings"):
            st.session_state.pop(key, None)
        st.session_state.active_job = job_key
    if st.session_state.get("summary_options") != (model.strip(), length):
        st.session_state.pop("summary", None)
        st.session_state.summary_options = (model.strip(), length)
    job_dir = Path(__file__).resolve().parents[1] / "data" / "jobs" / job_key
    checkpoint_file = job_dir / "transcript.json"
    if not st.session_state.get("segments") or st.session_state.get("speech_settings") != speech_settings:
        saved = load_recording_checkpoint(checkpoint_file)
        if saved and saved[3] and saved[0]:
            st.session_state.segments = saved[0]
            st.session_state.language = saved[1]
            st.session_state.speech_settings = speech_settings
            st.success("Restored this video's saved transcript. No transcription is needed.")
        elif saved:
            st.info("Saved transcription progress found. Processing will resume from the last completed five-minute block.")
    if not api_key.strip():
        st.info("Add your Gemini API key in the sidebar to generate a summary.")
    st.video(uploaded)
    st.caption(f"{uploaded.name} · {uploaded.size / 1024 / 1024:.1f} MB")
    st.caption("200 MB is the file size limit. Long recordings take longer on CPU. Progress and completed notes are saved locally for retry or resume with the same video and speech settings.")
    button_label = "Retry summary" if st.session_state.get("segments") and not st.session_state.get("summary") else "Generate summary"
    if st.button(button_label, key="run_summary", type="primary", disabled=not model.strip() or not api_key.strip()):
        st.session_state.pop("summary", None)
        stage = "Preparing upload"
        try:
            with st.status("Preparing your video…", expanded=True) as status, processing_slot():
                if uploaded.size > 200 * 1024 * 1024:
                    raise ProcessingError("This video exceeds the 200 MB upload limit.")
                if st.session_state.get("connection_id") != connection_id:
                    stage = "Checking Gemini access"
                    status.update(label="Checking Gemini key and model before processing...")
                    check_gemini_connection(model.strip(), api_key.strip(),
                                            progress=lambda label: status.update(label=label))
                    st.session_state.connection_id = connection_id
                if not st.session_state.get("segments") or st.session_state.get("speech_settings") != speech_settings:
                    with tempfile.TemporaryDirectory(prefix="video-notes-") as directory:
                        source = Path(directory) / ("upload" + Path(uploaded.name).suffix.lower())
                        source.write_bytes(uploaded.getbuffer())
                        audio = Path(directory) / "audio.wav"
                        status.update(label="Extracting audio…")
                        stage = "Extracting audio"
                        extract_audio(source, audio)
                        started = time.monotonic()
                        stage = "Transcribing speech"
                        bar = st.progress(0, text="Preparing speech recognition...")

                        def report_speech(done, total, message):
                            elapsed = int(time.monotonic() - started)
                            if total > 0:
                                fraction = max(0.0, min(done / total, 1.0))
                                label = f"{message} {done / 60:.1f} / {total / 60:.1f} min of audio · {elapsed}s elapsed"
                                bar.progress(fraction, text=label)
                            else:
                                label = message
                                bar.progress(0, text=label)
                            status.update(label=label)

                        segments, language = transcribe_recording(audio, whisper, fast=fast,
                            language=language_code, progress=report_speech, checkpoint=checkpoint_file)
                        bar.empty()
                    st.session_state.segments = segments
                    st.session_state.language = language
                    st.session_state.speech_model = whisper
                    st.session_state.speech_settings = speech_settings
                stage = "Generating Gemini summary"
                summary = summarize(st.session_state.segments, model.strip(), api_key.strip(), length,
                                    progress=lambda label: status.update(label=label),
                                    checkpoint_dir=job_dir / "summaries")
                st.session_state.summary = summary
                st.session_state.summary_settings = f"{model.strip()} · {length}"
                status.update(label="Your notes are ready", state="complete", expanded=False)
        except (ProcessingError, PublicLimitError) as exc:
            status.update(label="Processing stopped", state="error", expanded=False)
            st.error(str(exc))
        except Exception as exc:
            status.update(label="Processing stopped", state="error", expanded=False)
            details = traceback.format_exc()
            if api_key.strip():
                details = details.replace(api_key.strip(), "[REDACTED]")
            diagnostic = Path(__file__).resolve().parents[1] / "data" / "last-error.log"
            try:
                diagnostic.parent.mkdir(parents=True, exist_ok=True)
                diagnostic.write_text(f"Stage: {stage}\n{details}", encoding="utf-8")
            except OSError:
                pass
            print(details, file=sys.stderr)
            st.error(f"{stage} failed ({type(exc).__name__}). See the error details below.")
            with st.expander("Error details", expanded=True):
                message = str(exc)
                if api_key.strip():
                    message = message.replace(api_key.strip(), "[REDACTED]")
                st.code(message[:1000])

if st.session_state.get("segments"):
    summary_tab, transcript_tab = st.tabs(["Summary", "Transcript"])
    with summary_tab:
        if st.session_state.get("summary"):
            st.caption(st.session_state.summary_settings)
            st.markdown(st.session_state.summary)
            st.download_button("Download summary", st.session_state.summary, "video-summary.md", "text/markdown")
            st.caption("AI notes can contain mistakes. Check important claims and timestamps against the recording.")
        else:
            st.info("Your transcript is ready. You can download it below or retry summary generation.")
    with transcript_tab:
        text = transcript_text(st.session_state.segments)
        st.caption(f"Detected language: {st.session_state.language}")
        st.text_area("Timestamped transcript", text, height=380)
        st.download_button("Download transcript", text, "transcript.txt", "text/plain")
elif not uploaded:
    st.info("Start with a lecture, meeting, interview, or tutorial. Your notes will appear here.")

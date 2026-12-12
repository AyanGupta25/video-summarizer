# Video Notes — Video Summarizer

A Streamlit app that summarizes uploaded videos and public YouTube links. Uploaded videos use local Whisper speech transcription and Gemini summaries, with a downloadable transcript. YouTube links are processed directly by Gemini's video-understanding API and provide downloadable summaries with timestamped notes.

## Run on Windows

Requires Python 3.11+ and a Gemini API key. From this folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\run.ps1
```

Open the local address printed by Streamlit. Enter your [Gemini API key](https://aistudio.google.com/apikey) in the password field in the sidebar. The default model is `gemini-4-hydrogen`; you can change it to another model available to your project.

`requirements-lock.txt` records the dependency versions verified on this Windows/Python 3.13 machine. `requirements.txt` is the compatible dependency range for other Python environments. If PowerShell blocks `run.ps1`, use `.\.venv\Scripts\python.exe -m streamlit run app/main.py --server.address 127.0.0.1 --server.port 8503` from this folder.

Optional: copy `.env.example` to `.env`, set `GEMINI_API_KEY`, and adjust `GEMINI_MODEL` or `WHISPER_MODEL`. Do not commit `.env`. The app does not write sidebar keys to disk. API calls use your project's quota and billing settings. Long recordings generate multiple requests.

The default Whisper speech model is `base`; first transcription downloads its weights, and later runs use the local cache. FFmpeg is bundled through `imageio-ffmpeg`.

## Use

1. Upload an MP4, MOV, MKV, WebM, AVI, or M4V video up to 200 MB.
2. Choose a speech model and summary length, then select **Generate summary**.
3. Read or download the summary and timestamped transcript.

Alternatively, select **YouTube link**, paste a public video's URL, choose a summary length, and click **Summarize link**. Standard watch links, `youtu.be` share links, Shorts, embed links, and individual live-video URLs are accepted and normalized to one video. No video is downloaded by the app server, and no extra downloader dependency is required. The YouTube summary uses actual video input, rather than asking the model to guess from a URL string. The existing API retry logic and public request limits also apply to link mode. Link summaries stay in the current browser session and can be downloaded as Markdown. A separate transcript is available only in upload mode.

YouTube support depends on Google's video-input API, model availability, and quota/length limits. Only public videos are supported; private/unlisted videos, unavailable or restricted content, playlist-only links, and other websites may fail. Use upload mode for video files you have permission to process. Switching sources clears the previous source's displayed results. [Gemini video input documentation](https://ai.google.dev/gemini-api/docs/video-understanding#youtube)

For one clean first test, expand **Try the verified sample video**, download `sample-test.mp4`, and upload that file. Select **base**, **English**, keep **Faster transcription** on, and choose **Balanced**. You can use **Check Gemini connection** before uploading; the app also checks generation access automatically before expensive processing. A successful run shows both Summary and Transcript tabs with download buttons.

Faster transcription is enabled by default, using one decoding path and no temperature retries. Turn it off to favor recognition accuracy. Select the spoken language to skip automatic language detection. The progress bar shows processed audio duration and elapsed time as transcript segments become available. Progress can pause while the next segment is decoded. The `tiny` speech model is quicker than `base` but less accurate and needs its own first download. Runtime depends on recording duration and CPU speed, not only file size.

Audio extraction and transcription run locally on the CPU. Transcript text is sent to Google Gemini over HTTPS for summarization. Temporary video/audio files are removed after transcription or an error. Transcripts and completed summaries are saved under `data/jobs/` on this computer. These contain recording content; delete that folder when you no longer need the saved jobs. API keys and original videos are not saved there. Model weights remain in their respective caches.

The 200 MB limit is an upload limit, not a maximum duration or a runtime guarantee. Transcription runs in five-minute audio blocks, saves each completed block, and restores absolute video timestamps. Re-upload the same video with the same speech settings after a restart to resume. An interrupted block is repeated; completed blocks are reused. Audio extraction must run again if transcription was incomplete. Transcription accuracy can decrease around block boundaries.

Long transcripts are split into sections of at most 6,000 characters. Each section is summarized, then groups of notes are repeatedly condensed before the final summary. Completed section, reduction, and final summaries are saved atomically. A Gemini error or token-limit retry does not discard earlier completed requests. Short transcripts require one model request. The app uses low thinking where supported, an increased output budget with one further expansion, and bounded retries for temporary server failures. It cannot prevent Google outages or quota limits; saved work allows later retries.

Errors explain unreadable videos, missing audio, silent recordings, unavailable models, invalid API keys, and quota limits. If summarization fails after transcription, the transcript remains downloadable and reusable on retry. Long recordings still require enough temporary disk space for mono 16 kHz audio and CPU time. Highly compressed videos can be very long even below 200 MB.

AI notes and speech recognition can make mistakes. Verify important claims against the recording. Poor audio and overlapping speakers reduce accuracy. Long uploaded videos and large speech models need substantial CPU time and memory. Summaries are in English. Upload mode summarizes spoken content and does not interpret visual-only slides; YouTube mode uses Gemini's video input. General website downloading and background job queues are outside this version.

## Deploy on free Streamlit Community Cloud

At [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and allow Streamlit access to this private repository. Choose **Create app**, then use repository `AyanGupta25/video-summarizer`, branch `main`, and entrypoint `app/main.py`. In **Advanced settings**, choose Python 3.13 and paste the settings from `.streamlit/secrets.toml.example`, replacing the API key placeholder. Then select **Deploy**. Dependencies are installed from `requirements.txt`; `packages.txt` provides the Linux OpenMP runtime used by Whisper.

If you are setting up deployment on the development computer, `data/deployment-secrets.toml` contains the prepared settings and real key. This file is Git-ignored and must only be pasted into Streamlit's private Secrets field. Never paste it into chat or commit it.

After launch, open **Settings > Sharing** and select **This app is public and searchable**. The GitHub repository can remain private. The Streamlit-provided URL is the public website address. [Deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Sharing instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)

Keep `APP_PUBLIC = "true"` for public hosting. Server credentials are never prefilled into browser inputs. Public mode limits processing to one video at a time, offers only the tiny/base speech models, separates saved jobs by visitor session, and applies `MAX_DAILY_GEMINI_CALLS` (default 50, UTC day) across visitors. Retries and connection checks count toward the allowance. This is a single-instance demo guard, not durable billing enforcement; configure your Google project's billing/quota limits too. Host storage resets can reset the counter.

Free Community Cloud has shared CPU/memory limits. First use may download Whisper weights, and 200 MB videos can exceed available resources or run more slowly than on your computer. This deployment is a public demo, not a guarantee of processing every 200 MB file under load. Saved files on the host are not durable; public resume works within the current visitor session. Download results you want to keep. No live URL exists until Streamlit completes the first deployment.

## Verify locally

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

Real pipeline verification (requires internet and uses your configured Gemini quota):

```powershell
.\.venv\Scripts\python.exe scripts/verify_project.py --live
.\.venv\Scripts\python.exe scripts/verify_project.py --live --long
.\.venv\Scripts\python.exe scripts/verify_ui_live.py
```

The scripts create a short speech video and an 11-minute video near the upload limit, using the public JFK speech fixture from [faster-whisper's test data](https://github.com/SYSTRAN/faster-whisper/tree/master/tests/data). The longer video repeats the speech over generated visuals, which tests duration, media size, chunking, and retry behavior rather than diverse lecture content. Live output reports, transcripts, and summaries are under `data/verification/` and `data/verification-long/`. The UI verifier simulates the file-upload selection while running the real application, speech model, and Gemini calls. It does not simulate browser drag-and-drop behavior.

Verification completed on December 11, 2026: 27 automated tests passed, `pip check` found no broken requirements, and both live video-to-summary flows passed using the configured Gemini account. The long sample was 192,312,563 bytes and approximately 11 minutes; the real UI processing flow completed in 43.3 seconds on this machine. These timings are test results, not guarantees for other recordings or hardware.

Tests cover chunk boundaries, transcript preservation, timestamps, invalid media, empty input, summary composition, and connection failures. A real speech-to-summary run also requires downloaded Whisper weights and a valid Gemini API key with model access.

## Structure

```text
app/main.py             Streamlit interface and temporary-file lifecycle
services/pipeline.py    FFmpeg, Whisper, chunking, and Gemini integration
services/storage.py     Atomic checkpoint storage
services/video_links.py YouTube URL validation and native Gemini video summaries
tests/test_pipeline.py  Processing checks
tests/test_app.py       UI flow and early connection-error checks
tests/test_long_recordings.py  Long input, checkpoint, and recovery checks
scripts/                Real speech/video and live UI verification
run.ps1                 Start the local app on port 8503
.streamlit/config.toml  Theme and upload limit
.env.example            Optional local configuration
```

Implementation references: [Streamlit uploads](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader), [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [Gemini API](https://ai.google.dev/api/generate-content), [Gemini models](https://aistudio.google.com/docs/models).

"""Streamlit user interface.  Run with:  streamlit run app.py"""
from __future__ import annotations

import logging

import streamlit as st

from proofreel.config import LENGTH_PRESETS, PROJECT_ROOT, get_settings, setup_logging
from proofreel.exporters import FORMATS, export, file_stem
from proofreel.pipeline import summarise_upload, summarise_youtube
from proofreel.summarisation import Summary, SummariserError
from proofreel.transcript import SUPPORTED_EXTENSIONS, TranscriptError
from proofreel.youtube import YouTubeError, fetch_metadata, format_time, parse_video_id

SAMPLE_FILE = PROJECT_ROOT / "samples" / "sample_transcript.srt"
SAMPLE_URL = "https://www.youtube.com/watch?v=aBcDeFgHiJk"
METHOD_LABELS = {"hierarchical": "Hierarchical (best for long videos)", "single_pass": "Single pass (whole transcript at once)"}
SUPPORT_BADGES = {"strong": ":green-badge[:material/check_circle: Strong support]", "partial": ":orange-badge[:material/error: Partial support]"}

settings = get_settings()
setup_logging(settings.log_level)
st.set_page_config(page_title="Video Summariser", page_icon=":material/movie:", layout="centered")

# Styling on top of the theme in .streamlit/config.toml. Keyed containers get a "st-key-<key>" class.
st.html("""<style>
h1 { letter-spacing: -0.02em; }
/* Selected tab: bold text + accent underline, so it never relies on colour alone. */
[data-baseweb="tab"][aria-selected="true"] p { color: inherit; font-weight: 650; }
.vs-lede { font-size: 1.08rem; opacity: .82; max-width: 60ch; margin: -.4rem 0 1.2rem; }
.vs-steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .75rem; margin: .5rem 0 1rem; }
.vs-step { border: 1px solid var(--st-border-color, rgba(128,128,128,.3)); border-radius: .6rem; padding: .8rem .9rem; }
.vs-step b { display: block; margin-bottom: .2rem; }
.vs-step span { font-size: .95rem; opacity: .85; }
[class*="st-key-kp_"] { border-left: 3px solid var(--st-primary-color, #2F5BEA); padding: .1rem 0 .3rem .9rem; margin-left: .2rem; }
[class*="st-key-kp_"] p { line-height: 1.6; }
[data-testid="stCaptionContainer"], [data-testid="stMetricLabel"], [data-testid="stSliderThumbValue"] { color: inherit !important; opacity: .82; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>""")


def run(task, *args, **kwargs) -> None:
    """Run a summarisation call with a progress panel and friendly errors."""
    with st.status("Summarising…", expanded=True) as status:
        try:
            summary = task(*args, progress=status.write, **kwargs)
        except (ValueError, TranscriptError, YouTubeError, SummariserError) as exc:
            status.update(label="Could not summarise", state="error")
            st.session_state.pop("summary", None)
            st.error(str(exc))
            return
        except Exception:
            logging.getLogger(__name__).exception("Unexpected failure in UI")
            status.update(label="Unexpected error", state="error")
            st.error("Something unexpected went wrong. Details are in the terminal log.")
            return
        status.update(label="Done", state="complete", expanded=False)
    st.session_state["summary"] = summary
    st.session_state["seek"] = 0


# ---------------------------------------------------------------- sidebar options
with st.sidebar:
    st.header("Options")
    method = st.radio("Summarisation method", list(METHOD_LABELS), format_func=METHOD_LABELS.get)
    length = st.select_slider("Summary length", options=list(LENGTH_PRESETS), value="medium")
    backend_choices = ["extractive", "ai"] if settings.ai_enabled else ["extractive"]
    backend = st.radio("Engine", backend_choices,
                       format_func={"extractive": "Offline (extractive, no API key)",
                                    "ai": f"AI ({settings.ai_provider}: {settings.ai_model})"}.get)
    if not settings.ai_enabled:
        st.caption("AI summaries are off. Add AI_PROVIDER, AI_API_KEY and AI_MODEL to a .env file to enable them.")
    languages = st.text_input("Caption languages", value="en",
                              help="Preferred caption language codes, in order, separated by commas (e.g. en,en-GB,de).")
    remove_fillers = st.checkbox("Remove filler sounds (um, uh)", value=True)

options = dict(method=method, length=length, backend=backend, remove_fillers=remove_fillers, settings=settings)

# ---------------------------------------------------------------- input
st.title("Video Summariser")
st.html('<p class="vs-lede">Turn a YouTube video or a transcript into a timestamped summary. '
        'Every key point jumps to the moment it comes from and shows the transcript line behind it.</p>')

tab_url, tab_file = st.tabs(["YouTube URL", "Upload transcript"])
with tab_url:
    with st.form("url_form"):
        url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=…")
        submitted_url = st.form_submit_button("Summarise video", type="primary")
    if submitted_url:
        if not url.strip():
            st.warning("Please paste a YouTube link first.")
        else:
            try:
                parse_video_id(url)
            except ValueError as exc:
                st.error(str(exc))
            else:
                run(summarise_youtube, url, languages=[c for c in languages.split(",") if c.strip()], **options)

with tab_file:
    with st.form("file_form"):
        upload = st.file_uploader("Transcript file", type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
                                  help=f"SRT, VTT, TXT or JSON, up to {settings.max_upload_bytes // (1024 * 1024)} MB.")
        video_url = st.text_input("Video URL (optional)", placeholder="Adds clickable timestamp links")
        submitted_file = st.form_submit_button("Summarise transcript", type="primary")
    if submitted_file:
        if upload is None:
            st.warning("Please choose a transcript file first.")
        elif upload.size > settings.max_upload_bytes:
            st.error(f"That file is {upload.size / 1e6:.1f} MB; the limit is {settings.max_upload_bytes / 1e6:.0f} MB.")
        else:
            run(summarise_upload, upload.name, upload.getvalue(), url=video_url or None,
                metadata_fn=fetch_metadata, **options)

st.caption("No video to hand? Run the bundled lecture sample to see what a summary looks like.")
if st.button("Try the sample transcript", icon=":material/play_circle:"):
    run(summarise_upload, SAMPLE_FILE.name, SAMPLE_FILE.read_bytes(), url=SAMPLE_URL, **options)

# ---------------------------------------------------------------- output
summary: Summary | None = st.session_state.get("summary")
if summary is None:
    st.info("No summary yet. Paste a YouTube link or upload a transcript, then press Summarise.")
    st.html("""<div class="vs-steps">
      <div class="vs-step"><b>1. Add a video</b><span>Paste a YouTube link, or upload an SRT, VTT, TXT or JSON transcript.</span></div>
      <div class="vs-step"><b>2. Pick a length</b><span>Short, medium or long, offline by default. No API key needed.</span></div>
      <div class="vs-step"><b>3. Check the evidence</b><span>Each point shows its timestamp and the transcript line that supports it.</span></div>
    </div>""")
    st.stop()

st.divider()
st.header(summary.title or (f"Video {summary.video_id}" if summary.video_id else "Transcript summary"))
st.caption(", ".join(x for x in [summary.author, summary.source, f"{summary.method}, {summary.backend}, {summary.length}"] if x))
m1, m2, m3 = st.columns(3)
m1.metric("Key points", len(summary.key_points))
m2.metric("Sections", len(summary.sections))
m3.metric("Terms", len(summary.terminology))
for warning in summary.warnings:
    st.warning(warning)

if summary.video_id:
    st.video(f"https://www.youtube.com/watch?v={summary.video_id}", start_time=int(st.session_state.get("seek", 0)))
    if f"v={summary.video_id}" in SAMPLE_URL:
        st.caption("The sample transcript uses a placeholder video ID, so the player shows 'unavailable'.")

st.subheader("Executive summary")
st.write(summary.executive_summary or "_No summary produced._")

st.subheader("Key points")
for i, kp in enumerate(summary.key_points):
    cols = st.container(key=f"kp_{i}").columns([1, 5], vertical_alignment="top")
    with cols[0]:
        if summary.video_id and kp.timestamp is not None:
            if st.button(kp.time_label, key=f"seek_{i}", help="Play the video from here"):
                st.session_state["seek"] = kp.timestamp
                st.rerun()
        else:
            st.write(kp.time_label)
    with cols[1]:
        st.markdown(kp.text)
        with st.expander(f"Evidence: {SUPPORT_BADGES.get(kp.support_label, kp.support_label)} ({kp.support_score:.2f})"):
            st.write(kp.evidence)
            if kp.link:
                st.markdown(f"[Open on YouTube at {kp.time_label}]({kp.link})")
if not summary.key_points:
    st.write("No key points could be supported by the transcript.")

tab_detail, tab_sections, tab_terms, tab_stats = st.tabs(["Detailed summary", "Sections", "Topics & terms", "Statistics"])
with tab_detail:
    for line in summary.detailed_summary:
        st.markdown(f"- {line}")
    if summary.conclusions:
        st.markdown("**Conclusions**")
        for line in summary.conclusions:
            st.markdown(f"- {line}")
with tab_sections:
    for sec in summary.sections:
        time = f"[{sec.time_label}]({sec.link})" if sec.link else sec.time_label
        st.markdown(f"**{time} · {sec.title}**  \n{sec.summary}")
with tab_terms:
    st.markdown("**Main topics:** " + (", ".join(summary.main_topics) or "none found"))
    for term in summary.terminology:
        when = f"[{format_time(term.first_timestamp)}]({term.link})" if term.link else format_time(term.first_timestamp)
        st.markdown(f"- **{term.term}** — {term.count}×, first at {when}")
with tab_stats:
    st.table({k.replace("_", " "): [str(v)] for k, v in summary.statistics.items()})
    st.caption(summary.evidence.get("disclaimer", ""))
    rejected = summary.evidence.get("rejected_statements", [])
    if rejected:
        st.markdown(f"**{len(rejected)} statement(s) rejected as unsupported:**")
        for item in rejected:
            st.markdown(f"- {item['statement']} (score {item['score']})")

st.subheader("Export")
cols = st.columns(len(FORMATS))
for col, (fmt, (ext, mime)) in zip(cols, FORMATS.items()):
    col.download_button(f"Download {fmt.upper() if fmt != 'markdown' else 'Markdown'}", export(summary, fmt),
                        file_name=f"{file_stem(summary)}.{ext}", mime=mime, width="stretch")

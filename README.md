# Proofreel: a YouTube video summariser that shows its proof

Summarises a video and shows its proof. Give it a YouTube link or a transcript, and every key point comes with the moment it was said and the words that support it.

![A summary where each key point has a timestamp and an evidence label](docs/screenshot.png)

## Why it's different

Most summarisers ask you to trust them. Proofreel checks each statement against the transcript and labels it **strong**, **partial** or **unsupported**. Unsupported statements are rejected and listed, not hidden. A changed number or a missing "not" lowers the score.

It runs offline with no API key. You can switch on an AI model for more natural wording, and its statements go through the same check.

## Run it

You need Python 3.10 or later. On Windows, double-click `run.bat`. On a Mac, double-click `run.command`. Or use a terminal:

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

Press **Try the sample transcript** to see a summary without a video.

To use an AI model, copy `.env.example` to `.env` and add your own key. Anthropic, OpenAI-compatible services and local Ollama models work.

## How it works

1. **Read:** fetch captions, or parse an SRT, VTT, TXT or JSON file.
2. **Clean:** remove filler sounds, repeated captions and impossible timestamps.
3. **Pick:** choose central sentences that don't repeat each other, from every part of the video.
4. **Prove:** find the best matching passage for each statement and score the overlap.

| Path | Contents |
|---|---|
| `app.py`, `main.py` | Web app and command line |
| `proofreel/` | Transcript, summary, evidence and export code |
| `tests/` | 143 tests that need no network |

```bash
pytest
```

## Limits

The score measures shared wording, not truth: a false claim in the video still gets strong support. YouTube sometimes blocks caption requests, and uploading a transcript works around that.

Built with AI assistance.

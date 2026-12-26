"""Export a :class:`Summary` as JSON, Markdown or plain text."""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

from .summarisation import Summary
from .youtube import format_time

FORMATS = {"json": ("json", "application/json"),
           "markdown": ("md", "text/markdown"),
           "txt": ("txt", "text/plain")}
ALIASES = {"md": "markdown", "text": "txt"}


def to_dict(summary: Summary) -> dict:
    return asdict(summary)


def to_json(summary: Summary) -> str:
    return json.dumps(to_dict(summary), indent=2, ensure_ascii=False, allow_nan=False)


def _md(text: str) -> str:
    """Escape characters that would turn transcript text into Markdown formatting."""
    return re.sub(r"([\\`*_\[\]<>#|])", r"\\\1", text)


def _heading(summary: Summary) -> str:
    return summary.title or (f"Video {summary.video_id}" if summary.video_id else "Transcript summary")


def _time(label: str, link: str) -> str:
    return f"[{label}]({link})" if link else label


def to_markdown(summary: Summary) -> str:
    s = summary
    out = [f"# {_md(_heading(s))}", ""]
    meta = []
    if s.video_id:
        meta.append(f"**Video ID:** {s.video_id}  ")
    if s.author:
        meta.append(f"**Channel:** {_md(s.author)}  ")
    meta.append(f"**Method:** {s.method} · **Backend:** {s.backend} · **Length:** {s.length}  ")
    meta.append(f"**Generated:** {s.generated_at}")
    out += meta + [""]
    if s.warnings:
        out += ["> **Warnings**"] + [f"> - {_md(w)}" for w in s.warnings] + [""]
    out += ["## Executive summary", "", _md(s.executive_summary) or "_No summary produced._", ""]
    out += ["## Detailed summary", ""] + [f"- {_md(t)}" for t in s.detailed_summary] + [""]
    out += ["## Main topics", ""] + [f"- {_md(t)}" for t in s.main_topics] + [""]
    out += ["## Key points", ""]
    for kp in s.key_points:
        out.append(f"- **{_time(kp.time_label, kp.link)}** {_md(kp.text)}  ")
        out.append(f"  _Support: {kp.support_label} ({kp.support_score:.2f}) · chunk {kp.chunk_index}_  ")
        if kp.evidence and kp.evidence != kp.text:
            out.append(f"  > Evidence: {_md(kp.evidence)}")
    out += ["", "## Timestamped sections", ""]
    for sec in s.sections:
        out.append(f"### {_time(sec.time_label, sec.link)} {_md(sec.title)}")
        out += ["", _md(sec.summary), ""]
    out += ["## Important terminology", ""]
    out += [f"- **{_md(t.term)}** ({t.count}×, first at {_time(format_time(t.first_timestamp), t.link)})"
            for t in s.terminology] + [""]
    out += ["## Conclusions", ""] + [f"- {_md(c)}" for c in s.conclusions] + [""]
    out += ["## Transcript statistics", "", "| Measure | Value |", "|---|---|"]
    out += [f"| {k.replace('_', ' ')} | {_md(str(v))} |" for k, v in s.statistics.items()] + [""]
    ev = s.evidence
    out += ["## Evidence support", "", _md(ev.get("method", "")), "", f"_{_md(ev.get('disclaimer', ''))}_", ""]
    kp_counts = ev.get("key_points", {})
    out.append(f"Key points: {kp_counts.get('strong', 0)} strongly supported, {kp_counts.get('partial', 0)} "
               f"partially supported, {kp_counts.get('rejected_unsupported', 0)} unsupported statements rejected.")
    return "\n".join(out).rstrip() + "\n"


def to_text(summary: Summary) -> str:
    s = summary
    rule = "=" * 70
    out = [_heading(s), rule]
    if s.video_id:
        out.append(f"Video ID: {s.video_id}")
    if s.author:
        out.append(f"Channel:  {s.author}")
    out += [f"Method:   {s.method} ({s.backend}, {s.length})", f"Generated: {s.generated_at}", ""]
    if s.warnings:
        out += ["WARNINGS"] + [f"  ! {w}" for w in s.warnings] + [""]
    out += ["EXECUTIVE SUMMARY", s.executive_summary, ""]
    out += ["DETAILED SUMMARY"] + [f"  - {t}" for t in s.detailed_summary] + [""]
    out += ["MAIN TOPICS"] + [f"  - {t}" for t in s.main_topics] + [""]
    out.append("KEY POINTS")
    for kp in s.key_points:
        out.append(f"  [{kp.time_label:>7}] {kp.text}")
        out.append(f"            support: {kp.support_label} ({kp.support_score:.2f})" + (f"  {kp.link}" if kp.link else ""))
    out += ["", "SECTIONS"]
    for sec in s.sections:
        out.append(f"  [{sec.time_label:>7}] {sec.title}")
        out.append(f"            {sec.summary}")
    out += ["", "TERMINOLOGY"] + [f"  - {t.term} ({t.count}x, first at {format_time(t.first_timestamp)})" for t in s.terminology]
    out += ["", "CONCLUSIONS"] + [f"  - {c}" for c in s.conclusions]
    out += ["", "TRANSCRIPT STATISTICS"] + [f"  {k.replace('_', ' ')}: {v}" for k, v in s.statistics.items()]
    out += ["", "EVIDENCE", f"  {s.evidence.get('disclaimer', '')}"]
    return "\n".join(out).rstrip() + "\n"


def export(summary: Summary, fmt: str) -> str:
    fmt = ALIASES.get(fmt.lower(), fmt.lower())
    if fmt == "json":
        return to_json(summary)
    if fmt == "markdown":
        return to_markdown(summary)
    if fmt == "txt":
        return to_text(summary)
    raise ValueError(f"Unknown export format '{fmt}'. Choose json, markdown or txt.")


def file_stem(summary: Summary) -> str:
    base = summary.title or summary.video_id or "summary"
    return (re.sub(r"[^\w-]+", "_", base).strip("_")[:60] or "summary") + "_summary"


def save(summary: Summary, fmt: str, out_dir: str | Path) -> Path:
    fmt = ALIASES.get(fmt.lower(), fmt.lower())
    if fmt not in FORMATS:
        raise ValueError(f"Unknown export format '{fmt}'. Choose json, markdown or txt.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{file_stem(summary)}.{FORMATS[fmt][0]}"
    path.write_text(export(summary, fmt), encoding="utf-8")
    return path

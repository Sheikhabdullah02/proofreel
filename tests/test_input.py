import io
import json
import urllib.error

import pytest

from proofreel.youtube import fetch_metadata, format_time, parse_video_id, timestamp_link

ID = "aBcDeFgHiJk"


@pytest.mark.parametrize("url", [
    f"https://www.youtube.com/watch?v={ID}",
    f"https://www.youtube.com/watch?v={ID}&t=30s",
    f"https://www.youtube.com/watch?feature=share&v={ID}",
    f"http://youtube.com/watch?v={ID}",
    f"youtube.com/watch?v={ID}",
    f"https://m.youtube.com/watch?v={ID}",
    f"https://music.youtube.com/watch?v={ID}",
    f"https://youtu.be/{ID}",
    f"https://youtu.be/{ID}?si=abc123",
    f"https://www.youtube.com/shorts/{ID}",
    f"https://m.youtube.com/shorts/{ID}",
    f"https://www.youtube.com/embed/{ID}?start=10",
    f"https://www.youtube-nocookie.com/embed/{ID}",
    f"https://www.youtube.com/live/{ID}",
    f"https://www.youtube.com/v/{ID}",
    f"  https://youtu.be/{ID}  ",
    ID,
])
def test_valid_urls(url):
    assert parse_video_id(url) == ID


@pytest.mark.parametrize("url", [
    "", "   ", "not a url", f"https://example.com/watch?v={ID}", "https://youtu.be/short",
    "https://www.youtube.com/watch?v=", "https://www.youtube.com/channel/UC1234567890",
    "https://www.youtube.com/playlist?list=PL123", f"ftp://youtube.com/watch?v={ID}",
    f"https://youtube.com.evil.com/watch?v={ID}", "https://www.youtube.com/watch?v=abc!@#defgh",
])
def test_invalid_urls(url):
    with pytest.raises(ValueError):
        parse_video_id(url)


def test_non_string_rejected():
    with pytest.raises(ValueError):
        parse_video_id(None)  # type: ignore[arg-type]


def test_time_format_and_links():
    assert format_time(125) == "2:05"
    assert format_time(3725) == "1:02:05"
    assert format_time(0) == "0:00"
    assert format_time(None) == "--:--"
    assert format_time(-5) == "0:00"
    assert timestamp_link(ID, 125.9) == f"https://www.youtube.com/watch?v={ID}&t=125s"
    assert timestamp_link(ID, None) == ""
    assert timestamp_link(None, 10) == ""
    assert timestamp_link(ID, 36000) .endswith("&t=36000s")  # long videos


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_metadata_success():
    body = json.dumps({"title": "Photosynthesis", "author_name": "Bio Channel"}).encode()
    meta = fetch_metadata(ID, opener=lambda req, timeout: _Response(body))
    assert (meta.title, meta.author, meta.note) == ("Photosynthesis", "Bio Channel", "")


@pytest.mark.parametrize("code,fragment", [(401, "private"), (403, "private"), (404, "deleted"), (500, "HTTP 500")])
def test_metadata_http_errors_are_reported_not_raised(code, fragment):
    def opener(req, timeout):
        raise urllib.error.HTTPError(req.full_url, code, "err", {}, None)
    meta = fetch_metadata(ID, opener=opener)
    assert meta.title is None and fragment in meta.note


def test_metadata_network_failure():
    def opener(req, timeout):
        raise urllib.error.URLError("offline")
    assert "unavailable" in fetch_metadata(ID, opener=opener).note

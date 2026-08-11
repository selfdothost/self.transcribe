"""
self.transcribe#3: tests for `response_format` on POST /v1/audio/transcriptions
(api/main.py).

Conventions follow tests/test_api_auth.py: a plain TestClient(app) that is NOT
entered as a context manager, so FastAPI's lifespan never runs and the real
Whisper model is never pulled from HF. Unlike the auth tests, these need the
handler to reach its response branch, so they set `app.state.model` to a fake
directly -- the auth tests deliberately leave it unset and assert the 500 that
follows.

WHY THE ASSERTIONS LOOK PARANOID: the bug being pinned here was invisible to
every obvious test. `JSONResponse(content=full_text, media_type="text/plain")`
returns 200, sets content-type to text/plain, and `resp.json()` returns the
transcript perfectly. Only the RAW BODY is wrong -- JSON-quoted and
backslash-escaped. So these tests assert on `resp.text` and `resp.content`,
never on `resp.json()`, for the text branch. A test that checked `resp.json()`
would have passed against the broken code.
"""

import time

import jwt
import pytest
from fastapi.testclient import TestClient

TEST_SERVICE_AUTH_SECRET = "pytest-only-service-auth-secret"
TEST_SERVICE_AUTH_AUDIENCE = "self.transcribe"


class FakeSegment:
    """Mirrors the attributes api/main.py reads off a faster-whisper segment."""

    def __init__(self, id, start, end, text):
        self.id = id
        self.start = start
        self.end = end
        self.text = text


class FakeInfo:
    language = "en"
    duration = 11.0


class FakeModel:
    """Stands in for app.state.model. Returns text chosen to expose encoding
    damage: a double quote and a newline both get mangled by JSON encoding, so
    a body that survives them intact proves nothing re-encoded it."""

    def __init__(self, segments):
        self._segments = segments

    def transcribe(self, path, **kwargs):
        return iter(self._segments), FakeInfo()


# A quote and a newline are the point -- JSON encoding turns them into \" and
# \n, which is exactly the corruption this issue is about.
TRICKY_TEXT = 'he said "hello",\nthen left'


def mint_test_ticket(scope="audio:transcribe", ttl_seconds=120):
    now = int(time.time())
    return jwt.encode(
        {
            "iss": "self.ai",
            "aud": TEST_SERVICE_AUTH_AUDIENCE,
            "scope": scope,
            "iat": now,
            "exp": now + ttl_seconds,
        },
        TEST_SERVICE_AUTH_SECRET,
        algorithm="HS256",
    )


@pytest.fixture
def client():
    """Authenticated TestClient with a fake model attached, so requests reach
    the response_format branches instead of stopping at auth or at the missing
    app.state.model."""
    import api.auth as auth_module

    original_secret = auth_module.SERVICE_AUTH_SECRET
    auth_module.SERVICE_AUTH_SECRET = TEST_SERVICE_AUTH_SECRET

    from api.main import app

    had_model = hasattr(app.state, "model")
    original_model = getattr(app.state, "model", None)
    app.state.model = FakeModel([FakeSegment(0, 0.0, 2.5, TRICKY_TEXT)])

    c = TestClient(app)
    c.headers.update({"X-Selfai-Ticket": mint_test_ticket()})

    yield c

    auth_module.SERVICE_AUTH_SECRET = original_secret
    if had_model:
        app.state.model = original_model
    else:
        del app.state.model


def _post(client, response_format=None):
    data = {} if response_format is None else {"response_format": response_format}
    return client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", b"fake-wav-bytes", "audio/wav")},
        data=data,
    )


class TestTextResponseFormat:
    """response_format=text must return the transcript as a bare body."""

    def test_body_is_not_json_encoded(self, client):
        """The regression itself. Against the old JSONResponse this body was
        '"he said \\"hello\\",\\nthen left"'."""
        resp = _post(client, "text")

        assert resp.status_code == 200
        assert resp.text == TRICKY_TEXT

    def test_body_does_not_start_with_a_quote(self, client):
        """Stated separately because it is the symptom a caller actually hits:
        a transcript that silently arrives wrapped in double quotes."""
        resp = _post(client, "text")

        assert not resp.text.startswith('"')
        assert not resp.text.endswith('"')

    def test_body_is_not_parseable_as_json(self, client):
        """The strongest available statement that nothing re-encoded it. The
        broken version round-tripped through json.loads perfectly."""
        import json

        resp = _post(client, "text")

        with pytest.raises(json.JSONDecodeError):
            json.loads(resp.text)

    def test_content_type_is_text_plain(self, client):
        """The old code got this header right while the body was wrong, which
        is what made the bug silent. Keep asserting it so a fix that returns a
        bare body under the wrong label is not mistaken for correct."""
        resp = _post(client, "text")

        assert resp.headers["content-type"].startswith("text/plain")

    def test_no_escaping_of_quotes_or_newlines(self, client):
        """JSON encoding is visible as backslashes; a clean body has none."""
        resp = _post(client, "text")

        assert "\\" not in resp.text
        assert '"hello"' in resp.text
        assert "\n" in resp.text


class TestOtherResponseFormatsUnchanged:
    """The fix touches one branch; these pin the other two so it stays that
    way."""

    def test_default_is_json_object_with_text_key(self, client):
        resp = _post(client)

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/json")
        assert resp.json() == {"text": TRICKY_TEXT}

    def test_verbose_json_still_carries_segments(self, client):
        resp = _post(client, "verbose_json")

        assert resp.status_code == 200
        body = resp.json()
        assert body["text"] == TRICKY_TEXT
        assert body["language"] == "en"
        assert body["duration"] == 11.0
        assert body["segments"] == [
            {"id": 0, "start": 0.0, "end": 2.5, "text": TRICKY_TEXT}
        ]

    def test_unknown_format_falls_back_to_json(self, client):
        """Documents CURRENT behaviour, not desired behaviour: `srt` and `vtt`
        are in the OpenAI contract and are NOT implemented here, so they land
        in the json fallback with a 200. Noted as adjacent-not-fixed in #3."""
        resp = _post(client, "srt")

        assert resp.status_code == 200
        assert resp.json() == {"text": TRICKY_TEXT}

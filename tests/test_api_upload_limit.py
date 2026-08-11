"""Upload-size limit reaches the client as a 413 (self.transcribe#4).

The handler guards upload size with `raise HTTPException(status_code=413, ...)`,
but that raise sits inside a `try` whose handler was a bare
`except Exception as e: raise HTTPException(500, str(e))`. HTTPException IS an
Exception, so the 413 was caught and re-raised as a 500 with the real status
flattened into the detail string ("413: file exceeds ... byte limit").

Why it matters beyond tidiness: 413 is retriable after shrinking the file, while
500 reads as "server's fault, try again later". Anything branching on status --
including self.ai's audio router -- took the wrong path.

Conventions follow tests/test_api_response_format.py and test_api_auth.py: a
plain TestClient(app) never entered as a context manager, so the lifespan never
pulls the real Whisper model. The size guard runs BEFORE any model call, so
these tests need no fake model -- unlike the response_format tests, which do.
"""

import time

import jwt
import pytest
from fastapi.testclient import TestClient

TEST_SERVICE_AUTH_SECRET = "pytest-only-service-auth-secret"
TEST_SERVICE_AUTH_AUDIENCE = "self.transcribe"

# Small enough that the "too large" body below stays cheap to build.
TEST_MAX_UPLOAD_BYTES = 1024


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
def client(monkeypatch):
    """Authenticated client with a deliberately tiny upload cap.

    MAX_UPLOAD_BYTES is read into a module global at import time, so it is
    patched on the module rather than via the environment.
    """
    import api.auth as auth_module
    import api.main as main_module

    original_secret = auth_module.SERVICE_AUTH_SECRET
    auth_module.SERVICE_AUTH_SECRET = TEST_SERVICE_AUTH_SECRET
    monkeypatch.setattr(main_module, "MAX_UPLOAD_BYTES", TEST_MAX_UPLOAD_BYTES)

    c = TestClient(main_module.app)
    c.headers.update({"X-Selfai-Ticket": mint_test_ticket()})

    yield c

    auth_module.SERVICE_AUTH_SECRET = original_secret


def _post(client, payload):
    return client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", payload, "audio/wav")},
    )


class TestOversizeUpload:
    def test_returns_413_not_500(self, client):
        """THE REGRESSION. Pre-fix this was a 500."""
        resp = _post(client, b"x" * (TEST_MAX_UPLOAD_BYTES + 1))

        assert resp.status_code == 413

    def test_detail_is_the_limit_message_not_a_flattened_status(self, client):
        """Pre-fix the detail read '413: file exceeds ... byte limit' -- the real
        status stringified into the message of a 500. The status belongs in the
        status code, not smuggled into prose."""
        resp = _post(client, b"x" * (TEST_MAX_UPLOAD_BYTES + 1))
        detail = resp.json()["detail"]

        assert "byte limit" in detail
        assert not detail.startswith("413:")

    def test_a_file_at_the_limit_is_not_rejected(self, client):
        """Boundary: the guard is `size > MAX`, so exactly MAX must pass it.

        It then fails at 500 because app.state.model is unset (the lifespan
        never ran) -- which is the POINT: it proves the request got PAST the
        size guard rather than being rejected by it. Same reasoning as
        test_api_auth.py, where passing auth is proven by the downstream 500."""
        resp = _post(client, b"x" * TEST_MAX_UPLOAD_BYTES)

        assert resp.status_code != 413

    def test_a_small_file_is_not_rejected_by_the_guard(self, client):
        resp = _post(client, b"x" * 10)

        assert resp.status_code != 413


class TestGenericErrorsStillBecome500:
    def test_non_http_exception_is_still_wrapped(self, client):
        """The fix must not turn the generic handler into a pass-through: a real
        unexpected failure should still surface as a 500 rather than escaping as
        an unhandled exception. Provoked by the unset app.state.model, which
        raises AttributeError inside the try."""
        resp = _post(client, b"x" * 10)

        assert resp.status_code == 500

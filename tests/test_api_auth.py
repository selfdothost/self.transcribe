"""
self.ai#25: tests for the service-ticket auth layer on
POST /v1/audio/transcriptions (api/auth.py), ported from self.llamolotl's
api/tests/test_auth.py (self.llamolotl#12) per
context/kits/cavekit-service-mesh-ticket-auth.md (self.ai repo).

Uses a plain TestClient(app) (not entered as a `with` context manager), so
FastAPI's lifespan (which loads the real Whisper model via ctranslate2) is
never triggered -- consistent with self.llamolotl's own test convention and
necessary here since these are auth-only unit tests, not inference tests
(those live in tests/test_transcribe.py and pull real models from HF).
Because the lifespan never runs, `app.state.model` is unset; tests that pass
the auth layer successfully therefore expect a 500 from the downstream
`app.state.model.transcribe(...)` call, not a 200 -- proof auth let the
request through, not proof transcription itself works.
"""

import time

import jwt
import pytest
from fastapi.testclient import TestClient

TEST_SERVICE_AUTH_SECRET = "pytest-only-service-auth-secret"
TEST_SERVICE_AUTH_AUDIENCE = "self.transcribe"


def mint_test_ticket(
    scope="audio:transcribe",
    audience=TEST_SERVICE_AUTH_AUDIENCE,
    secret=TEST_SERVICE_AUTH_SECRET,
    ttl_seconds=120,
    **extra_claims,
):
    """Mint a service ticket signed with the pytest test secret. Mirrors
    self.ai's minting side (routers/audio.py's mint_service_ticket calls)
    closely enough to exercise the same validation path as production."""
    now = int(time.time())
    payload = {
        "iss": "self.ai",
        "aud": audience,
        "scope": scope,
        "iat": now,
        "exp": now + ttl_seconds,
    }
    payload.update(extra_claims)
    return jwt.encode(payload, secret, algorithm="HS256")


@pytest.fixture
def auth_client():
    """TestClient with SERVICE_AUTH_SECRET configured but NO default ticket
    attached -- each test attaches whatever ticket it wants to exercise."""
    import api.auth as auth_module

    original_secret = auth_module.SERVICE_AUTH_SECRET
    auth_module.SERVICE_AUTH_SECRET = TEST_SERVICE_AUTH_SECRET

    from api.main import app

    c = TestClient(app)

    yield c

    auth_module.SERVICE_AUTH_SECRET = original_secret


def _post_transcriptions(client, headers=None):
    return client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", b"fake-wav-bytes", "audio/wav")},
        headers=headers or {},
    )


class TestMissingOrMalformedTicket:
    def test_no_ticket_header_is_rejected(self, auth_client):
        resp = _post_transcriptions(auth_client)
        assert resp.status_code == 401
        assert "X-Selfai-Ticket" in resp.json()["detail"]

    def test_malformed_ticket_is_rejected(self, auth_client):
        resp = _post_transcriptions(auth_client, {"X-Selfai-Ticket": "not-a-jwt"})
        assert resp.status_code == 401
        assert "Invalid service ticket" in resp.json()["detail"]

    def test_empty_ticket_header_is_rejected(self, auth_client):
        resp = _post_transcriptions(auth_client, {"X-Selfai-Ticket": ""})
        assert resp.status_code == 401


class TestExpiryAndAudience:
    def test_expired_ticket_is_rejected(self, auth_client):
        now = int(time.time())
        expired = jwt.encode(
            {
                "iss": "self.ai",
                "aud": TEST_SERVICE_AUTH_AUDIENCE,
                "scope": "audio:transcribe",
                "iat": now - 600,
                "exp": now - 60,
            },
            TEST_SERVICE_AUTH_SECRET,
            algorithm="HS256",
        )
        resp = _post_transcriptions(auth_client, {"X-Selfai-Ticket": expired})
        assert resp.status_code == 401
        assert "expired" in resp.json()["detail"].lower()

    def test_wrong_audience_is_rejected(self, auth_client):
        ticket = mint_test_ticket(audience="self.speak")
        resp = _post_transcriptions(auth_client, {"X-Selfai-Ticket": ticket})
        assert resp.status_code == 401
        assert "audience" in resp.json()["detail"].lower()

    def test_wrong_signing_secret_is_rejected(self, auth_client):
        ticket = mint_test_ticket(secret="not-the-real-secret")
        resp = _post_transcriptions(auth_client, {"X-Selfai-Ticket": ticket})
        assert resp.status_code == 401
        assert "invalid" in resp.json()["detail"].lower()


class TestScopeEnforcement:
    def test_correct_scope_passes_auth_layer(self, auth_client):
        """Auth passes; the 500 comes from app.state.model being unset in
        this lightweight test harness (lifespan never ran), proving the
        request cleared the ticket check rather than being rejected by it."""
        ticket = mint_test_ticket(scope="audio:transcribe")
        resp = _post_transcriptions(auth_client, {"X-Selfai-Ticket": ticket})
        assert resp.status_code not in (401, 403)

    def test_missing_scope_is_rejected_with_403(self, auth_client):
        ticket = mint_test_ticket(scope="some:other:scope")
        resp = _post_transcriptions(auth_client, {"X-Selfai-Ticket": ticket})
        assert resp.status_code == 403
        assert "audio:transcribe" in resp.json()["detail"]


class TestNoSecretConfigured:
    def test_missing_server_secret_fails_closed_with_503(self):
        """If SERVICE_AUTH_SECRET isn't set on this node at all, every
        ticket check must fail closed (503), never silently accept."""
        import api.auth as auth_module

        original_secret = auth_module.SERVICE_AUTH_SECRET
        auth_module.SERVICE_AUTH_SECRET = ""
        try:
            from api.main import app

            c = TestClient(app)
            ticket = mint_test_ticket()
            resp = _post_transcriptions(c, {"X-Selfai-Ticket": ticket})
            assert resp.status_code == 503
        finally:
            auth_module.SERVICE_AUTH_SECRET = original_secret


class TestHealthEndpointStaysOpen:
    def test_health_requires_no_ticket(self, auth_client):
        resp = auth_client.get("/health")
        assert resp.status_code == 200

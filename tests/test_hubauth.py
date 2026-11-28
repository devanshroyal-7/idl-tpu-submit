"""Token -> user resolution: JupyterHub tokens and Google OIDC identity tokens."""

from __future__ import annotations

import pytest

from tpu_submit.config import Settings
from tpu_submit.hubauth import DualAuth, GoogleOIDCAuth, HubAuth, looks_like_jwt


class Resp:
    def __init__(self, status, body=None):
        self.status_code = status
        self._body = body or {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


@pytest.fixture
def hub(monkeypatch):
    replies = {}
    calls = []
    auth = HubAuth("http://hub:8081/hub/api", "tpu-submit")

    def get(url, headers, timeout):
        token = headers["Authorization"].split()[1]
        calls.append(token)
        return replies.get(token, Resp(403))

    monkeypatch.setattr(auth._session, "get", get)
    return auth, replies, calls


def test_server_token_with_service_scope(hub):
    auth, replies, _ = hub
    replies["t"] = Resp(200, {"kind": "user", "name": "alice", "scopes": [
        "users:activity!user=alice", "access:services!service=tpu-submit"]})
    assert auth.user_for_token("t") == {"name": "alice", "admin": False}


def test_token_without_service_scope_is_refused(hub):
    auth, replies, _ = hub
    replies["t"] = Resp(200, {"kind": "user", "name": "alice", "scopes": ["read:users:name!user=alice"]})
    assert auth.user_for_token("t") is None


def test_service_tokens_and_bad_tokens_are_refused(hub):
    auth, replies, _ = hub
    replies["svc"] = Resp(200, {"kind": "service", "name": "cull", "scopes": ["access:services"]})
    assert auth.user_for_token("svc") is None
    assert auth.user_for_token("nope") is None
    assert auth.user_for_token("") is None


def test_admin_from_scope(hub):
    auth, replies, _ = hub
    replies["t"] = Resp(200, {"kind": "user", "name": "prof", "scopes": ["admin:users", "access:services"]})
    assert auth.user_for_token("t") == {"name": "prof", "admin": True}


def test_results_are_cached(hub):
    auth, replies, calls = hub
    replies["t"] = Resp(200, {"kind": "user", "name": "alice", "scopes": ["access:services"]})
    for _ in range(3):
        auth.user_for_token("t")
    assert calls == ["t"]


JWT = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJhbGljZSJ9.c2ln"


def _claims(email="alice@andrew.cmu.edu", verified=True):
    return {"email": email, "email_verified": verified}


def _oidc(verifier, domains=("andrew.cmu.edu",), allowed=(), admin=(), audiences=("tpu-submit",)):
    return GoogleOIDCAuth(audiences, domains, allowed, admin, verifier=verifier)


def test_oidc_andrew_email_becomes_local_part():
    seen = []

    def verify(token, audience):
        seen.append((token, audience))
        return _claims("Alice@andrew.cmu.edu")

    auth = _oidc(verify)
    assert auth.user_for_token(JWT) == {"name": "alice", "admin": False}
    assert seen == [(JWT, "tpu-submit")]


def test_oidc_wrong_domain_is_refused():
    auth = _oidc(lambda token, audience: _claims("alice@gmail.com"))
    assert auth.user_for_token(JWT) is None


def test_oidc_allowlisted_email_outside_domain():
    auth = _oidc(lambda token, audience: _claims("Ta@gmail.com"), allowed=("ta@gmail.com",))
    assert auth.user_for_token(JWT) == {"name": "ta@gmail.com", "admin": False}


def test_oidc_admin_email():
    auth = _oidc(
        lambda token, audience: _claims("Prof@andrew.cmu.edu"),
        admin=("prof@andrew.cmu.edu",),
    )
    assert auth.user_for_token(JWT) == {"name": "prof", "admin": True}


def test_oidc_admin_email_outside_domain_is_allowed():
    auth = _oidc(
        lambda token, audience: _claims("Ayush@gmail.com"),
        admin=("ayush@gmail.com",),
    )
    assert auth.user_for_token(JWT) == {"name": "ayush@gmail.com", "admin": True}


def test_oidc_unverified_email_is_refused():
    auth = _oidc(lambda token, audience: _claims(verified=False))
    assert auth.user_for_token(JWT) is None


def test_oidc_bad_signature_is_refused():
    def verify(token, audience):
        raise ValueError("bad signature")

    auth = _oidc(verify)
    assert auth.user_for_token(JWT) is None
    assert auth.user_for_token("not-a-jwt") is None
    assert auth.user_for_token("") is None


def test_oidc_tries_each_audience_via_google_verifier(monkeypatch):
    import sys
    import types

    calls = []

    def verify_oauth2_token(token, request, audience):
        calls.append(audience)
        if audience != "iap-client":
            raise ValueError("wrong audience")
        return _claims("bob@andrew.cmu.edu")

    try:
        import google.oauth2.id_token as id_token
        monkeypatch.setattr(id_token, "verify_oauth2_token", verify_oauth2_token)
    except ModuleNotFoundError:
        google_pkg = sys.modules.get("google") or types.ModuleType("google")
        auth_pkg = types.ModuleType("google.auth")
        transport_pkg = types.ModuleType("google.auth.transport")
        requests_mod = types.ModuleType("google.auth.transport.requests")
        requests_mod.Request = lambda: object()
        oauth2_pkg = types.ModuleType("google.oauth2")
        id_token_mod = types.ModuleType("google.oauth2.id_token")
        id_token_mod.verify_oauth2_token = verify_oauth2_token
        monkeypatch.setattr(google_pkg, "auth", auth_pkg, raising=False)
        monkeypatch.setattr(google_pkg, "oauth2", oauth2_pkg, raising=False)
        monkeypatch.setattr(auth_pkg, "transport", transport_pkg, raising=False)
        monkeypatch.setattr(transport_pkg, "requests", requests_mod, raising=False)
        monkeypatch.setattr(oauth2_pkg, "id_token", id_token_mod, raising=False)
        for name, mod in (
            ("google", google_pkg),
            ("google.auth", auth_pkg),
            ("google.auth.transport", transport_pkg),
            ("google.auth.transport.requests", requests_mod),
            ("google.oauth2", oauth2_pkg),
            ("google.oauth2.id_token", id_token_mod),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

    auth = GoogleOIDCAuth(("tpu-submit", "iap-client"), ("andrew.cmu.edu",))
    assert auth.user_for_token(JWT) == {"name": "bob", "admin": False}
    assert calls == ["tpu-submit", "iap-client"]
    # Cached: a second lookup does not call Google again.
    assert auth.user_for_token(JWT)["name"] == "bob"
    assert calls == ["tpu-submit", "iap-client"]


def test_dual_auth_routes_by_scheme():
    hub_calls = []
    oidc_calls = []

    class Hub:
        def user_for_token(self, token):
            hub_calls.append(token)
            return {"name": "from-hub", "admin": False}

    class Oidc:
        def user_for_token(self, token):
            oidc_calls.append(token)
            return {"name": "from-oidc", "admin": False}

    dual = DualAuth(Hub(), Oidc())
    assert dual.user_for_token(JWT, "token") == {"name": "from-hub", "admin": False}
    assert dual.user_for_token("opaque-hub-token", "bearer") == {"name": "from-hub", "admin": False}
    assert dual.user_for_token(JWT, "bearer") == {"name": "from-oidc", "admin": False}
    assert hub_calls == [JWT, "opaque-hub-token"]
    assert oidc_calls == [JWT]
    assert looks_like_jwt(JWT)
    assert not looks_like_jwt("opaque-hub-token")


def test_dual_auth_does_not_send_jwt_bearer_to_the_hub():
    class Hub:
        def user_for_token(self, token):
            raise AssertionError("hub must not see a Google JWT")

    dual = DualAuth(Hub(), None)
    assert dual.user_for_token(JWT, "bearer") is None


def test_settings_oidc_defaults_and_overrides():
    base = {"NAMESPACE": "cmu-idl", "TPU_JOB_IMAGE": "img", "STUDENT_BUCKET": "bucket"}
    defaults = Settings.from_env(base)
    assert defaults.oidc_audiences == ("tpu-submit",)
    assert defaults.allowed_email_domains == ("andrew.cmu.edu",)
    assert defaults.allowed_emails == ()
    assert defaults.admin_emails == ()

    custom = Settings.from_env({
        **base,
        "OIDC_AUDIENCES": "tpu-submit, 123.apps.googleusercontent.com",
        "ALLOWED_EMAIL_DOMAINS": "@andrew.cmu.edu, CMU.edu",
        "ALLOWED_EMAILS": "Ta@Gmail.com",
        "ADMIN_EMAILS": "Prof@andrew.cmu.edu",
    })
    assert custom.oidc_audiences == ("tpu-submit", "123.apps.googleusercontent.com")
    assert custom.allowed_email_domains == ("andrew.cmu.edu", "cmu.edu")
    assert custom.allowed_emails == ("ta@gmail.com",)
    assert custom.admin_emails == ("prof@andrew.cmu.edu",)

    disabled = Settings.from_env({**base, "OIDC_AUDIENCES": ""})
    assert disabled.oidc_audiences == ()


def test_other_domain_cannot_alias_a_student():
    student = _oidc(lambda token, audience: _claims("alice@andrew.cmu.edu"))
    outsider = _oidc(lambda token, audience: _claims("alice@gmail.com"), allowed=("alice@gmail.com",))
    assert student.user_for_token(JWT)["name"] == "alice"
    assert outsider.user_for_token(JWT)["name"] == "alice@gmail.com"


def test_hub_is_optional():
    dual = DualAuth(None, None)
    assert dual.user_for_token("opaque-hub-token", "token") is None


def test_gcloud_audience_only_when_allowed():
    base = {"NAMESPACE": "cmu-idl", "TPU_JOB_IMAGE": "img", "STUDENT_BUCKET": "bucket",
            "OIDC_AUDIENCES": "course.apps.googleusercontent.com"}
    off = Settings.from_env(base)
    assert off.accepted_audiences == ("course.apps.googleusercontent.com",)
    assert off.hub_api_url == ""
    on = Settings.from_env({**base, "ALLOW_GCLOUD_TOKENS": "true"})
    assert on.accepted_audiences == ("course.apps.googleusercontent.com", "32555940559.apps.googleusercontent.com")

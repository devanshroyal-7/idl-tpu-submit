"""Resolve a caller to a course user.

Mode A, JupyterHub: GET /hub/api/user with the caller's token returns the token owner
and the token's scopes. Any token may identify itself there. Access is then limited to
tokens holding access:services (or access:services!service=<name>), which the hub
config grants to every user's server token.

Mode B, Google OIDC: the laptop CLI signs in with the course OAuth client and sends
`Authorization: Bearer <jwt>` (TAs may use a gcloud token when ALLOW_GCLOUD_TOKENS is on). The signature is checked with
google.oauth2.id_token.verify_oauth2_token. The email must be verified and belong to
an allowed domain or allowlist. The username is the local part for the primary (first)
domain, the same string JupyterHub stored, and the full email for anyone else, so
alice@gmail.com can never share alice@andrew.cmu.edu's jobs or files.

Mode A is optional: without HUB_API_URL only Mode B is accepted.

Job pods do not use either mode. They send a per-job bearer token to /internal/*.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time

import requests

log = logging.getLogger("tpu_submit.auth")


class HubAuth:
    def __init__(self, api_url: str, service_name: str, require_access_scope: bool = True,
                 cache_seconds: int = 60):
        self.api_url = api_url.rstrip("/")
        self.access_scopes = {"access:services", f"access:services!service={service_name}"}
        self.require_access_scope = require_access_scope
        self.cache_seconds = cache_seconds
        self._cache: dict[str, tuple[float, dict | None]] = {}
        self._lock = threading.Lock()
        self._session = requests.Session()

    def user_for_token(self, token: str) -> dict | None:
        """Return {"name", "admin"} for a valid token with access, else None."""
        if not token:
            return None
        key = hashlib.sha256(token.encode()).hexdigest()
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(key)
            if hit and hit[0] > now:
                return hit[1]
        model = self._fetch(token)
        with self._lock:
            if len(self._cache) > 10000:
                self._cache.clear()
            self._cache[key] = (now + self.cache_seconds, model)
        return model

    def _fetch(self, token: str) -> dict | None:
        resp = self._session.get(
            f"{self.api_url}/user",
            headers={"Authorization": f"token {token}"},
            timeout=10,
        )
        if resp.status_code in (401, 403, 404):
            return None
        resp.raise_for_status()
        model = resp.json()
        if model.get("kind", "user") != "user" or not model.get("name"):
            return None
        scopes = model.get("scopes")
        if self.require_access_scope and scopes is not None:
            if not self.access_scopes.intersection(scopes):
                return None
        admin = bool(model.get("admin")) or "admin:users" in (scopes or ())
        return {"name": model["name"], "admin": admin}


def looks_like_jwt(token: str) -> bool:
    """True for a compact JWS (three non-empty segments). Hub tokens are opaque."""
    parts = token.split(".")
    return len(parts) == 3 and all(parts)


def _csv_lower(values) -> frozenset[str]:
    return frozenset(str(v).strip().lower() for v in values if str(v).strip())


class GoogleOIDCAuth:
    """Google ID tokens: the course sign-in client, or gcloud for TAs if enabled."""

    def __init__(self, audiences, domains, allowed_emails=(), admin_emails=(),
                 cache_seconds: int = 60, verifier=None):
        self.audiences = tuple(a.strip() for a in audiences if str(a).strip())
        self.domains = tuple(str(d).strip().lower().lstrip("@") for d in domains if str(d).strip())
        self.allowed_emails = _csv_lower(allowed_emails)
        self.admin_emails = _csv_lower(admin_emails)
        self.cache_seconds = cache_seconds
        # verifier(token, audience) -> claims, or raises. Tests inject this.
        # Production uses google.oauth2.id_token.verify_oauth2_token.
        self._verifier = verifier
        self._request = None
        self._cache: dict[str, tuple[float, dict | None]] = {}
        self._lock = threading.Lock()

    def user_for_token(self, token: str) -> dict | None:
        """Return {"name", "admin"} for an allowed Google account, else None."""
        if not token or not looks_like_jwt(token):
            return None
        if not self.audiences:
            log.warning("OIDC rejected token: no OIDC audiences configured")
            return None
        key = hashlib.sha256(token.encode()).hexdigest()
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(key)
            if hit and hit[0] > now:
                return hit[1]
        model = self._verify(token)
        with self._lock:
            if len(self._cache) > 10000:
                self._cache.clear()
            self._cache[key] = (now + self.cache_seconds, model)
        return model

    def _verify(self, token: str) -> dict | None:
        claims = None
        last_err: Exception | None = None
        for audience in self.audiences:
            try:
                claims = self._verify_one(token, audience)
            except Exception as exc:
                last_err = exc
                claims = None
                continue
            if claims:
                break
        if not claims:
            log.warning(
                "OIDC token verification failed for audiences %s: %s",
                self.audiences,
                last_err or "empty claims",
            )
            return None
        return self._user_from_claims(claims)

    def _verify_one(self, token: str, audience: str) -> dict:
        if self._verifier is not None:
            return self._verifier(token, audience)
        from google.auth.transport import requests as google_requests
        from google.oauth2 import id_token

        if self._request is None:
            self._request = google_requests.Request()
        return id_token.verify_oauth2_token(token, self._request, audience)

    def _user_from_claims(self, claims: dict) -> dict | None:
        if not isinstance(claims, dict) or claims.get("email_verified") is not True:
            log.warning(
                "OIDC rejected token: email_verified is not true (email=%r)",
                claims.get("email") if isinstance(claims, dict) else None,
            )
            return None
        email = str(claims.get("email") or "").strip().lower()
        if email.count("@") != 1:
            log.warning("OIDC rejected token: invalid email claim %r", email)
            return None
        local, domain = email.split("@", 1)
        if not local or not domain or any(c in local for c in " /\\\x00"):
            log.warning("OIDC rejected token: malformed email claim %r", email)
            return None
        if (
            email not in self.allowed_emails
            and email not in self.admin_emails
            and domain not in self.domains
        ):
            log.warning(
                "OIDC rejected email %s (allowed domains=%s, allowlist size=%d, admin size=%d)",
                email,
                self.domains,
                len(self.allowed_emails),
                len(self.admin_emails),
            )
            return None
        # Primary domain: the local part, as JupyterHub stored it. Everyone else: the
        # whole email, so a short name on another domain cannot alias a student.
        primary = self.domains[0] if self.domains else ""
        name = local if domain == primary else email
        return {"name": name, "admin": email in self.admin_emails}


class DualAuth:
    """Hub tokens stay on Mode A. Bearer JWTs stay on Mode B and never hit the hub."""

    def __init__(self, hub: HubAuth | None, oidc: GoogleOIDCAuth | None):
        self.hub = hub
        self.oidc = oidc

    def user_for_token(self, token: str, scheme: str = "token") -> dict | None:
        if not token:
            return None
        scheme = (scheme or "token").lower()
        if scheme == "bearer" and looks_like_jwt(token):
            if self.oidc is None:
                return None
            return self.oidc.user_for_token(token)
        if self.hub is None:
            return None
        return self.hub.user_for_token(token)

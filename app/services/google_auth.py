"""Google OAuth 2.0 and Google Identity Services (ID token) verification helpers."""
from __future__ import annotations

import logging
import re
import secrets
from typing import Any

import httpx
import jwt
from jwt.exceptions import PyJWKClientError, PyJWTError
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.security import hash_password
from app.db.models import User

logger = logging.getLogger(__name__)

GOOGLE_CERTS_URL = "https://www.googleapis.com/oauth2/v3/certs"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
VALID_GOOGLE_ISSUERS = {"https://accounts.google.com", "accounts.google.com"}

_jwk_client: jwt.PyJWKClient | None = None


class GoogleAuthError(Exception):
    """Domain error raised during Google token verification or code exchange."""

    def __init__(self, message: str, status_code: int = 401) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _get_jwk_client() -> jwt.PyJWKClient:
    global _jwk_client
    if _jwk_client is None:
        _jwk_client = jwt.PyJWKClient(GOOGLE_CERTS_URL, cache_keys=True, timeout=10)
    return _jwk_client


def verify_google_id_token(id_token: str, client_id: str) -> dict[str, Any]:
    """Cryptographically verify a Google ID token against Google's public JWKS."""
    token_str = (id_token or "").strip()
    audience = (client_id or "").strip()
    if not token_str or not audience:
        raise GoogleAuthError("Missing Google credential or client configuration.", status_code=400)

    try:
        signing_key = _get_jwk_client().get_signing_key_from_jwt(token_str)
        payload = jwt.decode(
            token_str,
            signing_key.key,
            algorithms=["RS256"],
            audience=audience,
            options={"require": ["exp", "sub", "iss"]},
        )
    except PyJWKClientError as exc:
        logger.warning("Failed to fetch/match Google signing keys: %s", exc)
        raise GoogleAuthError(
            "Unable to verify Google token signature with Google JWKS right now.",
            status_code=503,
        ) from exc
    except PyJWTError as exc:
        raise GoogleAuthError(f"Invalid or expired Google credential: {exc}", status_code=401) from exc

    issuer = (payload.get("iss") or "").strip()
    if issuer not in VALID_GOOGLE_ISSUERS:
        raise GoogleAuthError("Google token issuer mismatch.", status_code=401)

    if payload.get("email_verified") is not True:
        raise GoogleAuthError("Google account email must be verified.", status_code=401)

    sub = (payload.get("sub") or "").strip()
    email = (payload.get("email") or "").strip().lower()
    if not sub or not email:
        raise GoogleAuthError("Google token missing required user identity claims.", status_code=401)

    picture = (payload.get("picture") or "").strip() or None
    if picture and not (picture.startswith("https://") or picture.startswith("http://")):
        picture = None

    name = (payload.get("name") or "").strip()[:160] or None
    return {
        "sub": sub,
        "email": email,
        "name": name,
        "picture": picture[:500] if picture else None,
    }


async def exchange_google_auth_code(
    code: str,
    redirect_uri: str,
    client_id: str,
    client_secret: str,
) -> str:
    """Exchange a Google OAuth authorization code for a Google ID token."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "code": code,
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "redirect_uri": redirect_uri,
                    "grant_type": "authorization_code",
                },
            )
    except Exception as exc:
        raise GoogleAuthError(
            f"Could not reach Google OAuth token endpoint: {exc}", status_code=503
        ) from exc

    if resp.status_code >= 400:
        detail = ""
        try:
            err_json = resp.json()
            detail = err_json.get("error_description") or err_json.get("error") or ""
        except Exception:
            detail = resp.text[:200]
        raise GoogleAuthError(
            f"Google OAuth code exchange failed: {detail or resp.status_code}",
            status_code=401,
        )

    data = resp.json()
    id_token = (data.get("id_token") or "").strip()
    if not id_token:
        raise GoogleAuthError("Google OAuth response did not include an id_token.", status_code=401)
    return id_token


def _unique_username_from_email(db: Session, email: str) -> str:
    local = email.split("@", 1)[0]
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", local).strip("._-")
    if len(cleaned) < 3:
        cleaned = f"user_{cleaned}" if cleaned else "google_user"
    base = cleaned[:48]
    candidate = base
    suffix = 2
    while db.query(User.id).filter(User.username == candidate).first() is not None:
        candidate = f"{base[:44]}_{suffix}"
        suffix += 1
    return candidate


def resolve_or_create_google_user(db: Session, profile: dict[str, Any]) -> User:
    """Find an existing account by Google sub or verified email, or create a new user."""
    sub = profile["sub"]
    email = profile["email"]
    name = profile.get("name")
    picture = profile.get("picture")

    user = db.query(User).filter(User.google_sub == sub).first()
    if user is None:
        user = db.query(User).filter(func.lower(User.email) == email).first()

    if user is not None:
        if not user.is_active:
            raise GoogleAuthError("User account is inactive.", status_code=403)
        changed = False
        if not user.google_sub:
            user.google_sub = sub
            changed = True
        if not user.email:
            user.email = email
            changed = True
        if name and user.full_name != name:
            user.full_name = name
            changed = True
        if picture and user.avatar_url != picture:
            user.avatar_url = picture
            changed = True
        if changed:
            db.commit()
            db.refresh(user)
        return user

    username = _unique_username_from_email(db, email)
    user = User(
        username=username,
        email=email,
        full_name=name,
        avatar_url=picture,
        auth_provider="google",
        google_sub=sub,
        hashed_password=hash_password(secrets.token_urlsafe(32)),
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user

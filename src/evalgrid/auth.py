"""JWT authentication, bcrypt password hashing, and RBAC dependency guards."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from evalgrid.config import Settings, get_settings

_BEARER = HTTPBearer(auto_error=False)


def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except Exception:
        return False


def create_access_token(
    subject: str,
    email: str,
    role: str,
    full_name: str,
    settings: Settings | None = None,
) -> str:
    cfg = settings or get_settings()
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "email": email,
        "role": role,
        "name": full_name,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=cfg.jwt_expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, cfg.jwt_secret_key, algorithm=cfg.jwt_algorithm)


def decode_access_token(token: str, settings: Settings | None = None) -> dict[str, Any]:
    cfg = settings or get_settings()
    try:
        return dict(jwt.decode(token, cfg.jwt_secret_key, algorithms=[cfg.jwt_algorithm]))
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
        ) from exc


def get_current_user(
    request: Request,
    creds: HTTPAuthorizationCredentials | None = Depends(_BEARER),
) -> dict[str, Any]:
    if creds is None or not creds.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Sign in at POST /auth/login.",
        )
    settings: Settings = request.app.state.rt.settings
    return decode_access_token(creds.credentials, settings=settings)


def get_optional_user(
    request: Request,
    creds: HTTPAuthorizationCredentials | None = Depends(_BEARER),
) -> dict[str, Any] | None:
    if creds is None or not creds.credentials:
        return None
    try:
        settings: Settings = request.app.state.rt.settings
        return decode_access_token(creds.credentials, settings=settings)
    except HTTPException:
        return None


def require_admin(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    if user.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role required for this action.",
        )
    return user

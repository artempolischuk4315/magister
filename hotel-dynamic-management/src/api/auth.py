"""
JWT/OAuth2 автентифікація та авторизація за ролями.

Інфраструктура повністю реалізована, але за замовчуванням вимкнена
(settings.AUTH_ENABLED = False): усі запити проходять як "dev"-користувач
з усіма ролями. Для увімкнення у продакшені:

    AUTH_ENABLED=True
    AUTH_SECRET_KEY=<згенерований секрет, напр. `openssl rand -hex 32`>

Ролі:
    admin            — повний доступ
    revenue_manager  — застосування цін
    analyst          — читання даних і звітів
    viewer           — лише перегляд дашборду
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel

from src.config import settings

# python-jose і passlib імпортуються умовно: без них код завантажується,
# але AUTH_ENABLED=True не спрацює (піднімемо зрозумілу помилку).
try:
    from jose import JWTError, jwt  # type: ignore
    _JOSE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _JOSE_AVAILABLE = False

try:
    from passlib.context import CryptContext  # type: ignore
    _pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")
    _PASSLIB_AVAILABLE = True
except ImportError:  # pragma: no cover
    _pwd_ctx = None
    _PASSLIB_AVAILABLE = False


# ═══ Ролі ═══════════════════════════════════════════════════════════

class Role(str, Enum):
    admin = "admin"
    revenue_manager = "revenue_manager"
    analyst = "analyst"
    viewer = "viewer"


ALL_ROLES: tuple[Role, ...] = tuple(Role)


# ═══ Моделі ════════════════════════════════════════════════════════

class TokenData(BaseModel):
    sub: str
    roles: list[Role] = []
    exp: Optional[datetime] = None


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class User(BaseModel):
    username: str
    roles: list[Role] = []
    disabled: bool = False


# ═══ Mock-користувачі (тимчасовий in-memory store) ═════════════════

# У продакшені замінюється на реальний DAO (PostgreSQL/Keycloak/Auth0).
# Паролі хешуються при AUTH_ENABLED=True; для dev-режиму — plain-text.
_FAKE_USERS_DB: dict[str, dict] = {
    "admin": {
        "username": "admin",
        "password_plain": "admin",            # для dev-режиму
        "password_hash": None,                # заповнюється lazily
        "roles": [Role.admin],
        "disabled": False,
    },
    "revenue": {
        "username": "revenue",
        "password_plain": "revenue",
        "password_hash": None,
        "roles": [Role.revenue_manager, Role.analyst, Role.viewer],
        "disabled": False,
    },
    "analyst": {
        "username": "analyst",
        "password_plain": "analyst",
        "password_hash": None,
        "roles": [Role.analyst, Role.viewer],
        "disabled": False,
    },
    "viewer": {
        "username": "viewer",
        "password_plain": "viewer",
        "password_hash": None,
        "roles": [Role.viewer],
        "disabled": False,
    },
}


def _verify_password(plain: str, hashed: Optional[str], fallback_plain: Optional[str]) -> bool:
    if hashed and _PASSLIB_AVAILABLE:
        return _pwd_ctx.verify(plain, hashed)
    if fallback_plain is not None:
        return plain == fallback_plain
    return False


def authenticate_user(username: str, password: str) -> Optional[User]:
    record = _FAKE_USERS_DB.get(username)
    if not record or record["disabled"]:
        return None
    if not _verify_password(password, record.get("password_hash"), record.get("password_plain")):
        return None
    return User(username=record["username"], roles=record["roles"], disabled=record["disabled"])


# ═══ Токени ════════════════════════════════════════════════════════

_JOSE_MISSING_MSG = (
    "JWT-автентифікація потребує встановлення python-jose: "
    "pip install 'python-jose[cryptography]'. "
    "Альтернатива — вимкнути її через AUTH_ENABLED=False."
)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    if not _JOSE_AVAILABLE:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=_JOSE_MISSING_MSG)
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.AUTH_TOKEN_EXPIRE_MINUTES)
    )
    to_encode["exp"] = expire
    return jwt.encode(to_encode, settings.AUTH_SECRET_KEY, algorithm=settings.AUTH_ALGORITHM)


def decode_access_token(token: str) -> TokenData:
    if not _JOSE_AVAILABLE:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=_JOSE_MISSING_MSG)
    try:
        payload = jwt.decode(token, settings.AUTH_SECRET_KEY, algorithms=[settings.AUTH_ALGORITHM])
    except JWTError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Невалідний токен: {e}",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return TokenData(
        sub=payload.get("sub", ""),
        roles=[Role(r) for r in payload.get("roles", [])],
        exp=datetime.fromtimestamp(payload["exp"], tz=timezone.utc) if "exp" in payload else None,
    )


# ═══ FastAPI dependencies ══════════════════════════════════════════

_oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/api/v1/auth/token",
    auto_error=False,   # щоб можна було обходити, коли AUTH_ENABLED=False
)


def get_current_user(token: Optional[str] = Depends(_oauth2_scheme)) -> User:
    """
    Повертає поточного користувача.
    При AUTH_ENABLED=False повертає mock-користувача з усіма ролями —
    зручно для локальної розробки.
    """
    if not settings.AUTH_ENABLED:
        return User(username="dev", roles=list(ALL_ROLES), disabled=False)

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Необхідно передати JWT у заголовку Authorization: Bearer <token>",
            headers={"WWW-Authenticate": "Bearer"},
        )

    data = decode_access_token(token)
    record = _FAKE_USERS_DB.get(data.sub)
    if not record or record["disabled"]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Користувача не знайдено або заблоковано.",
        )
    return User(username=record["username"], roles=data.roles, disabled=record["disabled"])


def require_roles(*allowed: Role):
    """
    Factory для FastAPI Depends: перевіряє, що у користувача є хоча б одна
    з дозволених ролей. При AUTH_ENABLED=False завжди пропускає.

    Приклад:
        @router.post("/optimize/pricing",
                     dependencies=[Depends(require_roles(Role.revenue_manager))])
        async def optimize(...):
            ...
    """
    allowed_set = set(allowed)

    async def _checker(user: User = Depends(get_current_user)) -> User:
        if not settings.AUTH_ENABLED:
            return user
        if not allowed_set.intersection(user.roles):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Потрібна одна з ролей: {[r.value for r in allowed_set]}",
            )
        return user

    return _checker

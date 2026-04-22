"""Маршрут видачі JWT-токенів."""
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from src.api.auth import (
    Token,
    User,
    authenticate_user,
    create_access_token,
    get_current_user,
)
from src.config import settings

router = APIRouter(prefix="/auth", tags=["Auth"])


class LoginRequest(BaseModel):
    username: str
    password: str


@router.post("/token", response_model=Token)
async def login_for_access_token(form: LoginRequest):
    """
    Видає JWT access-токен за парою username/password.

    У dev-режимі (AUTH_ENABLED=False) токен видається, але більшість маршрутів
    не перевіряють його; у продакшені (AUTH_ENABLED=True) токен обов'язковий
    для захищених ендпоінтів.
    """
    user = authenticate_user(form.username, form.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Невірні облікові дані",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(
        data={"sub": user.username, "roles": [r.value for r in user.roles]},
        expires_delta=timedelta(minutes=settings.AUTH_TOKEN_EXPIRE_MINUTES),
    )
    return Token(access_token=token)


@router.get("/me", response_model=User)
async def read_current_user(current: User = Depends(get_current_user)):
    """Повертає поточного користувача за токеном (або dev-mock)."""
    return current

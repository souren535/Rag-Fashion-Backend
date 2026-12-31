from datetime import date, datetime, timedelta, timezone
from typing import Literal

import jwt
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pwdlib import PasswordHash
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import Connection, text
from sqlalchemy.exc import IntegrityError

from app.core.config import settings
from app.core.database import get_db

router = APIRouter(prefix="/auth", tags=["auth"])
hasher = PasswordHash.recommended()
oauth2 = OAuth2PasswordBearer(tokenUrl="auth/login")


class Register(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class Profile(BaseModel):
    dob: date | None = None
    gender: Literal["Men", "Women"] | None = None


@router.post("/register", status_code=201)
def register(body: Register, db: Connection = Depends(get_db)):
    try:
        db.execute(
            text("INSERT INTO users (email, password_hash) VALUES (:e, :p)"),
            {"e": body.email.lower(), "p": hasher.hash(body.password)},
        )
        db.commit()
    except IntegrityError:
        raise HTTPException(409, "Email already registered")
    return {"message": "Account created"}


@router.post("/login")
def login(form: OAuth2PasswordRequestForm = Depends(), db: Connection = Depends(get_db)):
    user = db.execute(
        text("SELECT id, password_hash FROM users WHERE email = :e"),
        {"e": form.username.lower()},
    ).first()
    if not user or not hasher.verify(form.password, user.password_hash):
        raise HTTPException(401, "Wrong email or password")
    expires = datetime.now(timezone.utc) + timedelta(hours=24)
    token = jwt.encode({"sub": str(user.id), "exp": expires},
                       settings.jwt_secret, algorithm="HS256")
    return {"access_token": token, "token_type": "bearer"}


def current_user_id(token: str = Depends(oauth2)) -> int:
    try:
        data = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
        return int(data["sub"])
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Invalid or expired token",
                            headers={"WWW-Authenticate": "Bearer"})


@router.get("/me")
def me(user_id: int = Depends(current_user_id), db: Connection = Depends(get_db)):
    return db.execute(
        text("SELECT id, email, dob, gender FROM users WHERE id = :id"), {"id": user_id}
    ).mappings().first()


@router.put("/me")
def update_me(body: Profile, user_id: int = Depends(current_user_id),
              db: Connection = Depends(get_db)):
    db.execute(
        text("UPDATE users SET dob = :dob, gender = :gender WHERE id = :id"),
        {"dob": body.dob, "gender": body.gender, "id": user_id},
    )
    db.commit()
    return {"message": "Profile updated"}

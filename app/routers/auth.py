"""
auth.py
-------
Authentication endpoints:
  POST /api/auth/login       â get JWT token
  GET  /api/auth/me          â current user info
  GET  /api/auth/users       â list users (admin only)
  POST /api/auth/users       â create user (admin only)
  GET  /api/auth/audit       â audit log (admin only)
"""

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel
from typing import Optional

from app.auth.security import (
    verify_password, create_access_token,
    get_current_user, require_role, hash_password,
)
from app.db.database import (
    get_user, list_users, create_user, get_audit_log, log_action,
    deactivate_user, activate_user, change_password, get_stats,
)

router = APIRouter(tags=["Authentication"])
VALID_ROLES = {"admin", "doctor", "nurse", "staff"}


class Token(BaseModel):
    access_token: str
    token_type: str
    user: dict


class CreateUserRequest(BaseModel):
    username: str
    full_name: str
    password: str
    role: str = "staff"
    department: str = "general"


@router.post("/auth/login", response_model=Token)
async def login(form: OAuth2PasswordRequestForm = Depends()):
    user = get_user(form.username)
    if not user or not verify_password(form.password, user["hashed_pw"]):
        raise HTTPException(status_code=401, detail="Incorrect username or password")

    token = create_access_token({"sub": user["username"], "role": user["role"]})
    log_action(user["username"], "LOGIN")

    safe_user = {k: v for k, v in user.items() if k != "hashed_pw"}
    return Token(access_token=token, token_type="bearer", user=safe_user)


@router.get("/auth/me")
async def me(user: dict = Depends(get_current_user)):
    return {k: v for k, v in user.items() if k != "hashed_pw"}


@router.get("/auth/users")
async def get_users(user: dict = Depends(require_role("admin"))):
    return list_users()


@router.post("/auth/users")
async def add_user(
    req: CreateUserRequest,
    user: dict = Depends(require_role("admin")),
):
    if req.role not in VALID_ROLES:
        raise HTTPException(
            status_code=422,
            detail=f"Role must be one of: {', '.join(sorted(VALID_ROLES))}",
        )
    if len(req.password) < 6:
        raise HTTPException(status_code=422, detail="Password must be at least 6 characters.")
    ok = create_user(req.username, req.full_name, req.role,
                     req.department, hash_password(req.password))
    if not ok:
        raise HTTPException(status_code=409, detail="Username already exists")
    log_action(user["username"], "CREATE_USER", f"Created user: {req.username}")
    return {"message": f"User '{req.username}' created successfully"}


@router.get("/auth/audit")
async def audit(
    limit: int = 100,
    user: dict = Depends(require_role("admin")),
):
    return get_audit_log(limit)


@router.get("/auth/stats")
async def stats(user: dict = Depends(require_role("admin"))):
    return get_stats()


@router.put("/auth/users/{username}/deactivate")
async def deactivate(
    username: str,
    user: dict = Depends(require_role("admin")),
):
    if username == user["username"]:
        raise HTTPException(status_code=400, detail="You cannot deactivate your own account.")
    deactivate_user(username)
    log_action(user["username"], "DEACTIVATE_USER", username)
    return {"message": f"User '{username}' has been deactivated."}


@router.put("/auth/users/{username}/activate")
async def activate(
    username: str,
    user: dict = Depends(require_role("admin")),
):
    activate_user(username)
    log_action(user["username"], "ACTIVATE_USER", username)
    return {"message": f"User '{username}' has been activated."}


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


@router.put("/auth/change-password")
async def change_pw(
    req: ChangePasswordRequest,
    user: dict = Depends(get_current_user),
):
    if not verify_password(req.current_password, user["hashed_pw"]):
        raise HTTPException(status_code=400, detail="Current password is incorrect.")
    if len(req.new_password) < 6:
        raise HTTPException(status_code=400, detail="New password must be at least 6 characters.")
    change_password(user["username"], hash_password(req.new_password))
    log_action(user["username"], "CHANGE_PASSWORD")
    return {"message": "Password changed successfully."}

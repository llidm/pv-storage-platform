"""账号注册、登录与会话保持（密码哈希 + 签名 Cookie）。"""

import base64
import hashlib
import hmac
import os
import re
import secrets
import time
from datetime import datetime, timedelta

import streamlit as st
from sqlalchemy.exc import IntegrityError

from backend.db import User, get_session_factory, init_db

try:
    import extra_streamlit_components as stx
except Exception:  # 组件缺失时降级为仅当前会话登录
    stx = None

COOKIE_NAME = "pv_auth_token"
COOKIE_DAYS = 30
PBKDF2_ITERATIONS = 200_000
USERNAME_RE = re.compile(r"^[A-Za-z0-9_\u4e00-\u9fa5]{2,20}$")


def _secret_key():
    """签名密钥：优先 AUTH_SECRET，其次复用数据库连接串，保证重启后 Cookie 仍有效。"""
    raw = (
        os.getenv("AUTH_SECRET")
        or os.getenv("SUPABASE_DB_URL")
        or os.getenv("DATABASE_URL")
        or "pv-storage-local-dev"
    )
    return hashlib.sha256(("pv-storage-auth|" + raw).encode("utf-8")).digest()


def _hash_password(password):
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${digest.hex()}"


def _verify_password(password, stored):
    try:
        algorithm, iterations, salt, expected = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("utf-8"), int(iterations)
        )
        return hmac.compare_digest(digest.hex(), expected)
    except Exception:
        return False


def register_user(username, password):
    """注册账号，返回 (user_dict, error_message)。"""
    username = (username or "").strip()
    password = password or ""
    if not USERNAME_RE.match(username):
        return None, "用户名需为 2-20 位中文、字母、数字或下划线"
    if len(password) < 6:
        return None, "密码至少需要 6 位"
    if len(password) > 64:
        return None, "密码不能超过 64 位"

    init_db()
    db = get_session_factory()()
    try:
        if db.query(User).filter(User.username == username).first() is not None:
            return None, "该用户名已被注册"
        row = User(username=username, password_hash=_hash_password(password))
        db.add(row)
        db.commit()
        db.refresh(row)
        return {"id": int(row.id), "username": row.username}, None
    except IntegrityError:
        db.rollback()
        return None, "该用户名已被注册"
    finally:
        db.close()


def authenticate_user(username, password):
    """校验用户名和密码，成功返回用户信息，否则返回 None。"""
    username = (username or "").strip()
    if not username or not password:
        return None
    init_db()
    db = get_session_factory()()
    try:
        row = db.query(User).filter(User.username == username).first()
        if row is None or not _verify_password(password, row.password_hash):
            return None
        return {"id": int(row.id), "username": row.username}
    finally:
        db.close()


def _b64encode(raw):
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64decode(text):
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def make_token(user):
    expires = int(time.time()) + COOKIE_DAYS * 86400
    payload = f"{user['id']}|{user['username']}|{expires}"
    signature = hmac.new(_secret_key(), payload.encode("utf-8"), hashlib.sha256).hexdigest()[:40]
    return _b64encode(f"{payload}|{signature}".encode("utf-8"))


def parse_token(token):
    """校验 Cookie 中的签名与有效期，返回用户信息或 None。"""
    if not token:
        return None
    try:
        raw = _b64decode(token).decode("utf-8")
        payload, signature = raw.rsplit("|", 1)
        expected = hmac.new(_secret_key(), payload.encode("utf-8"), hashlib.sha256).hexdigest()[:40]
        if not hmac.compare_digest(signature, expected):
            return None
        user_id, username, expires = payload.split("|")
        if int(expires) < int(time.time()):
            return None
        return {"id": int(user_id), "username": username}
    except Exception:
        return None


def _cookie_manager():
    if stx is None:
        return None
    if "pv_cookie_manager" not in st.session_state:
        st.session_state["pv_cookie_manager"] = stx.CookieManager(key="pv_auth_cookies")
    return st.session_state["pv_cookie_manager"]


def current_user():
    """读取当前登录用户：优先会话状态，其次签名 Cookie。"""
    if st.session_state.get("auth_user"):
        return st.session_state["auth_user"]
    if st.session_state.pop("_auth_skip_cookie", False):
        return None
    manager = _cookie_manager()
    if manager is None:
        return None
    token = manager.get(COOKIE_NAME)
    user = parse_token(token)
    if user:
        st.session_state["auth_user"] = user
    return user


def login_session(user):
    """登录成功后写入会话并下发 Cookie。"""
    st.session_state["auth_user"] = user
    st.session_state.pop("_auth_skip_cookie", None)
    manager = _cookie_manager()
    if manager is not None:
        try:
            manager.set(
                COOKIE_NAME,
                make_token(user),
                expires_at=datetime.now() + timedelta(days=COOKIE_DAYS),
                secure=False,
                same_site="lax",
            )
        except Exception:
            pass


def logout_session():
    """退出登录并清除 Cookie。"""
    st.session_state["auth_user"] = None
    st.session_state["_auth_skip_cookie"] = True
    manager = _cookie_manager()
    if manager is not None:
        try:
            manager.delete(COOKIE_NAME)
        except Exception:
            pass

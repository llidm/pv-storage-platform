"""数据库连接与 ORM 模型：支持 Supabase PostgreSQL（云端）和 SQLite（本地）。"""

import os
from datetime import datetime
from pathlib import Path

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, inspect, text
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

Base = declarative_base()

_engine = None
_session_factory = None


def database_url():
    """优先使用 DATABASE_URL / SUPABASE_DB_URL，未配置时回退本地 SQLite。"""
    url = (os.getenv("DATABASE_URL") or os.getenv("SUPABASE_DB_URL") or "").strip()
    if url:
        if url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+psycopg2://", 1)
        elif url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
        return url
    db_path = os.getenv("PV_DB_PATH") or str(Path(__file__).resolve().parent / "pv_storage.db")
    return f"sqlite:///{db_path}"


def is_postgres():
    return database_url().startswith("postgresql")


def storage_label():
    return "Supabase PostgreSQL" if is_postgres() else "SQLite（本地）"


def get_engine():
    global _engine
    if _engine is None:
        url = database_url()
        kwargs = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        _engine = create_engine(url, **kwargs)
    return _engine


def get_session_factory():
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(bind=get_engine(), autoflush=False, autocommit=False)
    return _session_factory


def init_db():
    Base.metadata.create_all(bind=get_engine())
    _migrate_schema()


def _migrate_schema():
    """给旧表补充 user_id 字段，保证已有数据不需要重建。"""
    engine = get_engine()
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table in ("scenarios", "datasets"):
            if table not in tables:
                continue
            columns = {column["name"] for column in inspector.get_columns(table)}
            if "user_id" not in columns:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN user_id INTEGER"))
        if "scenarios" in tables:
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_scenarios_user_id ON scenarios (user_id)"
            ))


def get_session():
    db = get_session_factory()()
    try:
        yield db
    finally:
        db.close()


class User(Base):
    """平台账号：用户名唯一，密码只保存哈希。"""

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.now, nullable=False)

    scenarios = relationship("Scenario", back_populates="user")
    datasets = relationship("Dataset", back_populates="user")


class Dataset(Base):
    """上传或内置的时序数据集。"""

    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    name = Column(String(120), nullable=False)
    source = Column(String(20), default="upload")
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    points_json = Column(Text, nullable=False)
    pv_daily_kwh = Column(Float, default=0.0)
    load_daily_kwh = Column(Float, default=0.0)

    user = relationship("User", back_populates="datasets")
    scenarios = relationship("Scenario", back_populates="dataset")


class Scenario(Base):
    """一次优化计算的参数、指标与调度摘要。"""

    __tablename__ = "scenarios"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    name = Column(String(120), default="")
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    params_json = Column(Text, nullable=False)
    metrics_json = Column(Text, nullable=False)

    user = relationship("User", back_populates="scenarios")
    dataset = relationship("Dataset", back_populates="scenarios")

"""SQLite 数据库连接与 ORM 模型。"""

import os
from datetime import datetime
from pathlib import Path

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

# 默认放在 backend/pv_storage.db；云端可用 PV_DB_PATH 指向持久化磁盘
DB_PATH = Path(os.getenv("PV_DB_PATH", str(Path(__file__).resolve().parent / "pv_storage.db")))
engine = create_engine(
    f"sqlite:///{DB_PATH}",
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class Dataset(Base):
    """上传或内置的时序数据集。"""

    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), nullable=False)
    source = Column(String(20), default="upload")
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    points_json = Column(Text, nullable=False)
    pv_daily_kwh = Column(Float, default=0.0)
    load_daily_kwh = Column(Float, default=0.0)

    scenarios = relationship("Scenario", back_populates="dataset")


class Scenario(Base):
    """一次优化计算的参数、指标与调度摘要。"""

    __tablename__ = "scenarios"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), default="")
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    params_json = Column(Text, nullable=False)
    metrics_json = Column(Text, nullable=False)

    dataset = relationship("Dataset", back_populates="scenarios")


def init_db():
    Base.metadata.create_all(bind=engine)


def get_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

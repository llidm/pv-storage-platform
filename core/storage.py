"""方案持久化：Streamlit 直接读写数据库（Supabase PostgreSQL 或本地 SQLite）。"""

import json

import numpy as np

from backend.db import Scenario, get_session_factory, init_db, storage_label

_initialized = False


def _clean(value):
    """把 numpy 类型转为可 JSON 序列化的原生类型。"""
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(item) for item in value]
    if isinstance(value, np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _ensure_db():
    global _initialized
    if not _initialized:
        init_db()
        _initialized = True


def backend_label():
    return storage_label()


def save_scenario(name, params, metrics, dataset_id=None, user_id=None):
    """保存方案，返回 (id, 保存时间)。失败时抛出异常。"""
    _ensure_db()
    db = get_session_factory()()
    try:
        row = Scenario(
            name=name,
            user_id=user_id,
            dataset_id=dataset_id,
            params_json=json.dumps(_clean(params), ensure_ascii=False),
            metrics_json=json.dumps(_clean(metrics), ensure_ascii=False),
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return int(row.id), row.created_at.strftime("%Y-%m-%d %H:%M:%S")
    finally:
        db.close()


def list_scenarios(limit=10, user_id=None):
    """按时间倒序返回最近的方案列表。传入 user_id 时只返回该账号的数据。"""
    _ensure_db()
    db = get_session_factory()()
    try:
        query = db.query(Scenario)
        if user_id is not None:
            query = query.filter(Scenario.user_id == user_id)
        rows = query.order_by(Scenario.id.desc()).limit(limit).all()
        result = []
        for row in rows:
            params = json.loads(row.params_json)
            metrics = json.loads(row.metrics_json)
            result.append(
                {
                    "id": row.id,
                    "name": row.name,
                    "created_at": row.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                    "storage_kwh": params.get("storage_kwh"),
                    "carbon_weight": params.get("carbon_weight"),
                    "irr": metrics.get("irr"),
                    "annual_saving": metrics.get("annual_saving"),
                    "co2_reduction": metrics.get("co2_reduction"),
                    "payback": metrics.get("payback"),
                }
            )
        return result
    finally:
        db.close()

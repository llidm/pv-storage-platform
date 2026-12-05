"""光储荷协同优化平台后端服务（FastAPI + SQLite）。"""

from contextlib import asynccontextmanager
import json

import numpy as np
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.db import Dataset, Scenario, get_session, init_db
from core.metrics import compute_metrics
from core.optimizer import run_optimization


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="光储荷协同优化平台 API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class OptimizeParams(BaseModel):
    storage_kwh: float = Field(200, ge=0, le=2000)
    p_ch_max: float = Field(100, ge=0, le=500)
    p_dis_max: float = Field(100, ge=0, le=500)
    carbon_weight: float = Field(0, ge=0, le=1)


class OptimizeRequest(BaseModel):
    pv: list[float] = Field(..., min_length=24, max_length=24)
    load: list[float] = Field(..., min_length=24, max_length=24)
    price_buy: list[float] = Field(..., min_length=24, max_length=24)
    emission_factor_ts: list[float] = Field(..., min_length=24, max_length=24)
    params: OptimizeParams = OptimizeParams()


class DatasetCreate(BaseModel):
    name: str = "上传数据集"
    pv: list[float] = Field(..., min_length=1)
    load: list[float] = Field(..., min_length=1)
    emission_factor_ts: list[float] = Field(..., min_length=1)


class ScenarioCreate(BaseModel):
    name: str = ""
    dataset_id: int | None = None
    params: dict
    metrics: dict


class BaseOptimizeRequest(BaseModel):
    pv: list[float] = Field(..., min_length=24, max_length=24)
    load: list[float] = Field(..., min_length=24, max_length=24)
    price_buy: list[float] = Field(..., min_length=24, max_length=24)
    emission_factor_ts: list[float] = Field(..., min_length=24, max_length=24)
    params: OptimizeParams = OptimizeParams()


class CompareRequest(BaseOptimizeRequest):
    storage_caps: list[float] = Field(default=[100, 200, 300], min_length=1, max_length=10)


class SensitivityRequest(BaseOptimizeRequest):
    price_factors: list[float] = Field(default=[0.8, 0.9, 1.0, 1.1, 1.2], min_length=1, max_length=20)


class ParetoRequest(BaseOptimizeRequest):
    steps: int = Field(default=11, ge=3, le=41)


def _clean(value):
    """把 numpy 类型转为可 JSON 序列化的原生类型。"""
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(item) for item in value]
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "pv-storage-platform"}


@app.post("/api/optimize")
def optimize(req: OptimizeRequest):
    pv = np.asarray(req.pv, dtype=float)
    load = np.asarray(req.load, dtype=float)
    price = np.asarray(req.price_buy, dtype=float)
    emission = np.asarray(req.emission_factor_ts, dtype=float)

    params = req.params.model_dump()
    params["emission_factor_ts"] = emission
    baseline_grid_buy = np.maximum(0, load - pv)

    dispatch = run_optimization(pv, load, price, params)
    if dispatch is None:
        raise HTTPException(status_code=500, detail="优化求解失败，请检查输入参数")

    metrics = compute_metrics(dispatch, pv, price, params, baseline_grid_buy)
    return {
        "metrics": _clean(metrics),
        "dispatch": {
            "grid_buy": _clean(dispatch["grid_buy"]),
            "charge": _clean(dispatch["charge"]),
            "discharge": _clean(dispatch["discharge"]),
            "soc": _clean(dispatch["soc"]),
            "pv_self": _clean(dispatch["pv_self"]),
            "peak_demand": float(dispatch["peak_demand"]),
        },
    }


@app.post("/api/compare")
def compare_scenarios(req: CompareRequest):
    """多储能容量方案对比。"""
    pv = np.asarray(req.pv, dtype=float)
    load = np.asarray(req.load, dtype=float)
    price = np.asarray(req.price_buy, dtype=float)
    emission = np.asarray(req.emission_factor_ts, dtype=float)
    baseline_grid_buy = np.maximum(0, load - pv)

    results = []
    for cap in req.storage_caps:
        params = req.params.model_dump()
        params["storage_kwh"] = float(cap)
        params["emission_factor_ts"] = emission
        dispatch = run_optimization(pv, load, price, params)
        if dispatch is None:
            results.append({"storage_kwh": float(cap), "metrics": None})
            continue
        metrics = compute_metrics(dispatch, pv, price, params, baseline_grid_buy)
        results.append({"storage_kwh": float(cap), "metrics": _clean(metrics)})
    return {"results": results}


@app.post("/api/sensitivity")
def sensitivity_analysis(req: SensitivityRequest):
    """电价整体波动敏感性分析。"""
    pv = np.asarray(req.pv, dtype=float)
    load = np.asarray(req.load, dtype=float)
    price_base = np.asarray(req.price_buy, dtype=float)
    emission = np.asarray(req.emission_factor_ts, dtype=float)
    baseline_grid_buy = np.maximum(0, load - pv)

    results = []
    for factor in req.price_factors:
        price = price_base * float(factor)
        params = req.params.model_dump()
        params["emission_factor_ts"] = emission
        dispatch = run_optimization(pv, load, price, params)
        if dispatch is None:
            results.append({"factor": float(factor), "annual_saving": None, "payback": None})
            continue
        baseline_cost = (baseline_grid_buy * price).sum()
        daily_cost = (dispatch["grid_buy"] * price).sum()
        annual_saving = max(0.0, float(baseline_cost - daily_cost)) * 365
        capex = params["storage_kwh"] * 1000
        net_cashflow = annual_saving - capex * 0.02
        payback = capex / net_cashflow if net_cashflow > 0 else 999
        results.append(
            {
                "factor": float(factor),
                "annual_saving": annual_saving,
                "payback": float(payback),
            }
        )
    return {"results": results}


def _daily_cost_carbon(dispatch, price, emission):
    """把一次调度结果折算为日运行成本（购电+衰减+需量）与日碳排放。"""
    energy_cost = float((dispatch["grid_buy"] * price).sum())
    degradation = 0.05 * float((dispatch["charge"] + dispatch["discharge"]).sum())
    demand = 30.0 * float(dispatch["peak_demand"])
    cost = energy_cost + degradation + demand
    carbon = float((dispatch["grid_buy"] * emission).sum())
    return cost, carbon


def _weight_grid(steps):
    """在 0~1 间生成扫描权重；碳价等效区间内加密，避免经济—碳排权衡点被均匀步长跳过。"""
    if steps <= 2:
        return [0.0, 1.0][:steps]
    kappa = 0.1  # 与优化器中的碳排折算系数保持一致
    prices = np.logspace(-0.5, 2.0, steps - 2)  # 等效碳价 0.32~100 元/kg
    weights = [0.0] + [float(price / (price + kappa)) for price in prices] + [1.0]
    return sorted({round(weight, 6) for weight in weights})


def _pareto_front(points):
    """按成本升序筛选非支配解：成本与碳排同时最小。"""
    front = []
    best_carbon = float("inf")
    for point in sorted(points, key=lambda item: (item["cost"], item["carbon"])):
        if point["carbon"] < best_carbon - 1e-6:
            front.append(point)
            best_carbon = point["carbon"]
    return front


@app.post("/api/pareto")
def pareto_analysis(req: ParetoRequest):
    """降碳权重 0~1 扫描，输出经济—碳排权衡点与非支配前沿。"""
    pv = np.asarray(req.pv, dtype=float)
    load = np.asarray(req.load, dtype=float)
    price = np.asarray(req.price_buy, dtype=float)
    emission = np.asarray(req.emission_factor_ts, dtype=float)
    baseline_grid_buy = np.maximum(0, load - pv)

    points = []
    for weight in _weight_grid(req.steps):
        params = req.params.model_dump()
        params["emission_factor_ts"] = emission
        params["carbon_weight"] = float(weight)
        dispatch = run_optimization(pv, load, price, params)
        if dispatch is None:
            continue
        cost, carbon = _daily_cost_carbon(dispatch, price, emission)
        points.append(
            {
                "weight": round(float(weight), 4),
                "cost": cost,
                "carbon": carbon,
            }
        )

    if not points:
        raise HTTPException(status_code=500, detail="权重扫描求解失败，请检查输入参数")

    baseline_cost = float((baseline_grid_buy * price).sum()) + 30.0 * float(baseline_grid_buy.max())
    baseline_carbon = float((baseline_grid_buy * emission).sum())
    return {
        "points": _clean(points),
        "pareto": _clean(_pareto_front(points)),
        "baseline": {"cost": baseline_cost, "carbon": baseline_carbon},
        "steps": len(points),
    }


@app.post("/api/datasets", status_code=201)
def create_dataset(payload: DatasetCreate, db: Session = Depends(get_session)):
    if not (len(payload.pv) == len(payload.load) == len(payload.emission_factor_ts)):
        raise HTTPException(status_code=422, detail="pv / load / emission_factor_ts 长度必须一致")
    record = Dataset(
        name=payload.name,
        source="upload",
        points_json=json.dumps(
            {
                "pv": payload.pv,
                "load": payload.load,
                "emission_factor_ts": payload.emission_factor_ts,
            },
            ensure_ascii=False,
        ),
        pv_daily_kwh=f"{sum(payload.pv):.2f}",
        load_daily_kwh=f"{sum(payload.load):.2f}",
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return {"id": record.id, "created_at": record.created_at.isoformat()}


@app.get("/api/datasets")
def list_datasets(limit: int = 20, db: Session = Depends(get_session)):
    rows = db.query(Dataset).order_by(Dataset.id.desc()).limit(limit).all()
    return [
        {
            "id": row.id,
            "name": row.name,
            "source": row.source,
            "created_at": row.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            "pv_daily_kwh": row.pv_daily_kwh,
            "load_daily_kwh": row.load_daily_kwh,
        }
        for row in rows
    ]


@app.post("/api/scenarios", status_code=201)
def create_scenario(payload: ScenarioCreate, db: Session = Depends(get_session)):
    record = Scenario(
        name=payload.name,
        dataset_id=payload.dataset_id,
        params_json=json.dumps(_clean(payload.params), ensure_ascii=False),
        metrics_json=json.dumps(_clean(payload.metrics), ensure_ascii=False),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return {"id": record.id, "created_at": record.created_at.strftime("%Y-%m-%d %H:%M:%S")}


@app.get("/api/scenarios")
def list_scenarios(limit: int = 20, db: Session = Depends(get_session)):
    rows = db.query(Scenario).order_by(Scenario.id.desc()).limit(limit).all()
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


@app.get("/api/scenarios/{scenario_id}")
def get_scenario(scenario_id: int, db: Session = Depends(get_session)):
    row = db.get(Scenario, scenario_id)
    if row is None:
        raise HTTPException(status_code=404, detail="方案不存在")
    return {
        "id": row.id,
        "name": row.name,
        "dataset_id": row.dataset_id,
        "created_at": row.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        "params": json.loads(row.params_json),
        "metrics": json.loads(row.metrics_json),
    }


@app.delete("/api/scenarios/{scenario_id}")
def delete_scenario(scenario_id: int, db: Session = Depends(get_session)):
    row = db.get(Scenario, scenario_id)
    if row is None:
        raise HTTPException(status_code=404, detail="方案不存在")
    db.delete(row)
    db.commit()
    return {"deleted": scenario_id}

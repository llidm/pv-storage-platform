import numpy as np

def compute_metrics(params, opt_res):
    pv = params["pv"]
    load = params["load"]
    ef_ts = params["emission_factor_ts"]
    charge = opt_res["charge"]
    discharge = opt_res["discharge"]
    grid_buy = opt_res["grid_buy"]
    price_ts = params["price_ts"]

    # 逐时碳排放
    carbon_ts = grid_buy * ef_ts / 1000  # kW * tCO2/MWh → 除以1000转为吨

    # 自用光伏
    pv_self = np.minimum(pv, load + charge - discharge)
    self_use_rate = np.sum(pv_self) / np.sum(pv) * 100 if np.sum(pv) > 1e-6 else 100

    # 电费
    cost_base = np.sum(np.maximum(load - pv, 0) * price_ts)
    cost_opt = np.sum(grid_buy * price_ts)
    cost_save = (cost_base - cost_opt) * 365 / 10000

    # 减排
    carbon_base = np.sum(np.maximum(load - pv, 0) * ef_ts / 1000)
    carbon_opt = np.sum(carbon_ts)
    carbon_reduce = (carbon_base - carbon_opt) * 365
    if carbon_reduce < 1e-4:
        carbon_reduce = 0
    carbon_cost = cost_save * 10000 / carbon_reduce if carbon_reduce>1e-4 else 0

    # 简单静态回收期（示意）
    invest = params["ess_cap"] * 1200
    payback = invest / (cost_save*10000) if cost_save>1e-4 else 999

    metric_dict = {
        "self_use_rate": self_use_rate,
        "carbon_reduce": carbon_reduce,
        "cost_save": cost_save,
        "payback": payback,
        "carbon_cost": carbon_cost
    }
    # 返回指标字典 + 逐时碳排数组
    return metric_dict, carbon_ts

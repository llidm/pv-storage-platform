"""自然语言调参：把中文指令解析成参数更新（规则解析，离线可用）。"""

import re

# 参数元信息：名称 -> (中文标签, 最小值, 最大值, 单位, 小数位)
PARAM_META = {
    "storage_kwh": ("储能容量", 0, 2000, "kWh", 0),
    "p_ch_max": ("最大充电功率", 0, 500, "kW", 0),
    "p_dis_max": ("最大放电功率", 0, 500, "kW", 0),
    "pv_capacity": ("光伏装机容量", 10, 5000, "kW", 0),
    "pv_efficiency": ("系统转换效率", 0.6, 1.0, "", 2),
    "price_peak": ("峰段电价", 0.0, 5.0, "元/kWh", 2),
    "price_flat": ("平段电价", 0.0, 5.0, "元/kWh", 2),
    "price_valley": ("谷段电价", 0.0, 5.0, "元/kWh", 2),
    "carbon_weight": ("降碳权重", 0.0, 1.0, "", 2),
}

_VERB = (
    r"(?:提高到|提升到|增加到|调整到|降低到|下调到|上调到|减少到|降到|降至|调到|减到|"
    r"设为|改为|改成|调整为|提高|提升|增加|降低|减少|下调|上调|为|到)?"
)
_NUM = r"(\d+(?:\.\d+)?)"


def _match(pattern, text):
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        return None
    return float(m.group(1))


def _clamp(name, value):
    label, low, high, unit, digits = PARAM_META[name]
    value = min(max(float(value), low), high)
    if name == "carbon_weight":  # 滑块步长为 0.05
        value = round(value / 0.05) * 0.05
    return round(value, digits)


def parse_instruction(text, current=None):
    """解析指令，返回 (参数更新字典, 说明列表)。识别不到返回空字典。"""
    current = current or {}
    text = (text or "").strip()
    updates = {}
    if not text:
        return updates, []

    rules = [
        ("storage_kwh", rf"储能(?:系统)?(?:容量)?\s*{_VERB}\s*{_NUM}"),
        ("p_ch_max", rf"充电功率\s*{_VERB}\s*{_NUM}"),
        ("p_dis_max", rf"放电功率\s*{_VERB}\s*{_NUM}"),
        ("pv_capacity", rf"光伏装机(?:容量)?\s*{_VERB}\s*{_NUM}"),
        ("pv_capacity", rf"光伏\s*{_VERB}\s*{_NUM}\s*(?:kw|千瓦)"),
        ("price_peak", rf"峰(?:段)?电价\s*{_VERB}\s*{_NUM}"),
        ("price_flat", rf"平(?:段)?电价\s*{_VERB}\s*{_NUM}"),
        ("price_valley", rf"谷(?:段)?电价\s*{_VERB}\s*{_NUM}"),
        ("carbon_weight", rf"降碳权重\s*{_VERB}\s*{_NUM}"),
    ]
    for name, pattern in rules:
        if name in updates:
            continue
        value = _match(pattern, text)
        if value is not None:
            updates[name] = value

    # 转换效率单独处理，支持百分数
    eff = re.search(rf"(?:系统)?(?:转换)?效率\s*{_VERB}\s*{_NUM}\s*(%)?", text, re.IGNORECASE)
    if eff:
        value = float(eff.group(1))
        if eff.group(2) or value > 1:
            value /= 100
        updates["pv_efficiency"] = value

    # 峰谷价差拉大/缩小（未直接给出峰、谷电价时，按当前值调整）
    if "price_peak" not in updates and "price_valley" not in updates and ("价差" in text or "峰谷" in text):
        cur_peak = float(current.get("price_peak", 1.2))
        cur_valley = float(current.get("price_valley", 0.3))
        if any(word in text for word in ("拉大", "扩大", "增大", "加大")):
            updates["price_peak"] = cur_peak + 0.1
            updates["price_valley"] = max(0.05, cur_valley - 0.1)
        elif any(word in text for word in ("缩小", "减小", "收窄")):
            updates["price_peak"] = max(0.05, cur_peak - 0.1)
            updates["price_valley"] = cur_valley + 0.1

    # 相对调整降碳权重（未直接给出数值时）
    if "carbon_weight" not in updates:
        cur_weight = float(current.get("carbon_weight", 0.0))
        if any(word in text for word in ("更降碳", "偏重降碳", "侧重降碳")):
            updates["carbon_weight"] = cur_weight + 0.2
        elif any(word in text for word in ("更省钱", "侧重经济", "偏重经济")):
            updates["carbon_weight"] = cur_weight - 0.2

    if not updates:
        return {}, []

    notes = []
    for name, value in list(updates.items()):
        value = _clamp(name, value)
        updates[name] = value
        label, _, _, unit, digits = PARAM_META[name]
        old = current.get(name)
        if old is None:
            notes.append(f"{label}设为 {value:.{digits}f}{(' ' + unit) if unit else ''}")
        else:
            notes.append(
                f"{label}：{float(old):.{digits}f} → {value:.{digits}f}{(' ' + unit) if unit else ''}"
            )
    return updates, notes

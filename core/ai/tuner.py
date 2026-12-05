"""自然语言调参：优先由大模型解析，未配置或失败时回退到规则解析。"""

import json
import re

from .llm import chat_completion, is_configured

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
        if any(word in text for word in ("拉大", "扩大", "增大", "加大", "拉开")):
            updates["price_peak"] = cur_peak + 0.1
            updates["price_valley"] = max(0.05, cur_valley - 0.1)
        elif any(word in text for word in ("缩小", "减小", "收窄", "拉小", "压缩", "调小")):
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

    return _apply_and_notes(updates, current)


def _apply_and_notes(updates, current):
    """夹紧取值范围并生成中文变更说明。"""
    notes = []
    for name, value in list(updates.items()):
        value = _clamp(name, value)
        updates[name] = value
        label, _, _, unit, digits = PARAM_META[name]
        suffix = f" {unit}" if unit else ""
        old = current.get(name)
        if old is None:
            notes.append(f"{label}设为 {value:.{digits}f}{suffix}")
        else:
            notes.append(f"{label}：{float(old):.{digits}f} → {value:.{digits}f}{suffix}")
    return updates, notes


def param_catalog():
    """参数白名单描述，供提示词复用。"""
    lines = []
    for name, (label, low, high, unit, _) in PARAM_META.items():
        unit_text = f"，单位 {unit}" if unit else ""
        lines.append(f"- {name}（{label}）：{low}~{high}{unit_text}")
    return "\n".join(lines)


def normalize_updates(raw, current=None):
    """校验、夹紧并生成说明；未知参数、非数值和布尔值会被丢弃。"""
    updates = {}
    for name, value in (raw or {}).items():
        if name not in PARAM_META or isinstance(value, bool):
            continue
        try:
            updates[name] = float(value)
        except (TypeError, ValueError):
            continue
    if not updates:
        return {}, []
    return _apply_and_notes(updates, current or {})


def _extract_json(text):
    """从模型输出中提取 JSON 对象，兼容 Markdown 代码块和前后多余文字。"""
    text = (text or "").strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except (ValueError, TypeError):
            return None
    return None


def _llm_messages(text, current):
    """构造参数解析提示词：限定参数白名单、取值范围和输出格式。"""
    current_lines = [
        f"- {name}（{PARAM_META[name][0]}）：{current[name]}"
        for name in PARAM_META if name in current
    ]
    system = (
        "你是“光储荷协同调度系统”的参数解析器。把用户的中文指令解析成参数更新，"
        "只输出 JSON，不要输出解释、Markdown 代码块或多余文字。\n\n"
        "允许的参数（参数名（中文名）：取值范围）：\n"
        + param_catalog()
        + "\n\n输出格式：\n"
        '{"updates": {"参数名": 数值}, "notes": "一句话说明"}\n\n'
        "规则：\n"
        "1. 只允许使用上面的参数名，不得编造。\n"
        "2. 未提到任何可调参数时输出 {\"updates\": {}, \"notes\": \"未识别到参数\"}。\n"
        "3. 数值写纯数字，不带单位；百分数效率转为 0~1 的小数。\n"
        "4. 只修改用户明确提到的参数。\n"
        "5. 相对表述（如“更降碳”“峰谷价差拉大”“提高到”）结合当前参数换算成具体数值。\n"
    )
    user = "当前参数：\n" + ("\n".join(current_lines) or "（无）") + "\n\n用户指令：" + text
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_instruction_llm(text, current=None, config=None):
    """优先用大模型解析指令；未配置、调用失败或输出无效时返回 None，由调用方回退。"""
    text = (text or "").strip()
    if not text or not is_configured(config):
        return None

    current = current or {}
    try:
        raw = chat_completion(_llm_messages(text, current), config, temperature=0, timeout=30)
    except Exception:  # noqa: BLE001 - 任何失败都由调用方回退到规则解析
        return None

    data = _extract_json(raw)
    if not isinstance(data, dict) or not isinstance(data.get("updates"), dict):
        return None

    updates, notes = normalize_updates(data["updates"], current)
    return (updates, notes) if updates else None

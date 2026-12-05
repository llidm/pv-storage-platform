"""AI 方案解读、问答与诊断报告：优先调用大模型，未配置或调用失败时使用离线规则兜底。"""

import json
import re

from .llm import chat_completion, is_configured
from .rag import retrieve
from .tuner import normalize_updates, param_catalog

SYSTEM_PROMPT = (
    "你是“光储荷协同智能调度系统”的能源经济分析助手，服务对象是零基础的园区能源管理者。\n"
    "回答规则：\n"
    "1. 只依据提供的“当前系统数据”和“知识库参考片段”回答，所有数字必须来自当前系统数据，不得编造。\n"
    "2. 信息不足时明确说明无法确定，不要猜测。\n"
    "3. 用简体中文，先给结论再解释，控制在 300 字以内，必要时分点。\n"
    "4. 可以给出参数调整方向，但不要承诺具体收益。"
)


def _num(value, digits=1, unit="", na="—"):
    """把可能为 None / NaN 的数值格式化为字符串。"""
    if value is None:
        return na
    try:
        value = float(value)
    except (TypeError, ValueError):
        return na
    if value != value:  # NaN
        return na
    return f"{value:.{digits}f}{unit}"


def _fmt_irr(metrics):
    irr = (metrics or {}).get("irr")
    return "—" if irr is None else _num(irr * 100, 1, "%")


def build_series_text(context):
    """把 24 小时电价、购电、充放电与 SOC 时序整理成紧凑表格文本。"""
    hourly = (context or {}).get("hourly") or {}
    hours = hourly.get("hours") or []
    if not hours:
        return "（无逐时时序数据）"

    fields = [
        ("price", "电价", 3),
        ("pv", "光伏", 1),
        ("load", "负荷", 1),
        ("grid_buy", "购电", 1),
        ("charge", "充电", 1),
        ("discharge", "放电", 1),
        ("soc", "SOC", 1),
    ]
    available = [(key, label, digits) for key, label, digits in fields if hourly.get(key)]
    rows = ["小时," + ",".join(label for _, label, _ in available)]
    for idx, hour in enumerate(hours):
        values = [str(int(hour))]
        for key, _, digits in available:
            series = hourly.get(key) or []
            value = series[idx] if idx < len(series) else None
            values.append(f"{float(value):.{digits}f}" if value is not None else "—")
        rows.append(",".join(values))
    return "\n".join(rows)


def build_context_text(context):
    """把当前参数、指标、日汇总与逐时时序整理成可注入提示词的文本。"""
    ctx = context or {}
    m = ctx.get("metrics") or {}
    d = ctx.get("dispatch") or {}
    lines = [
        f"数据源：{ctx.get('data_source', '—')}",
        f"光伏装机：{ctx.get('pv_capacity_kw', '—')} kW；系统效率：{ctx.get('pv_efficiency', '—')}",
        f"储能容量：{ctx.get('storage_kwh', '—')} kWh；充电功率上限 {ctx.get('p_ch_max_kw', '—')} kW；"
        f"放电功率上限 {ctx.get('p_dis_max_kw', '—')} kW",
        f"电价：峰段 {ctx.get('price_peak', '—')} 元/kWh，平段 {ctx.get('price_flat', '—')}，"
        f"谷段 {ctx.get('price_valley', '—')}",
        f"降碳权重：{ctx.get('carbon_weight', '—')}",
        f"光伏日发电量：{_num(ctx.get('pv_daily_kwh'), 0, ' kWh')}；"
        f"日负荷电量：{_num(ctx.get('load_daily_kwh'), 0, ' kWh')}",
        f"日购电成本：{_num(ctx.get('daily_cost'), 0, ' 元')}；"
        f"无储能基线：{_num(ctx.get('baseline_daily_cost'), 0, ' 元')}；"
        f"日节省：{_num(ctx.get('daily_saving'), 0, ' 元')}",
        f"日碳排放：{_num(ctx.get('daily_carbon_kg'), 0, ' kg')}；"
        f"无储能基线：{_num(ctx.get('baseline_daily_carbon_kg'), 0, ' kg')}",
        f"光伏自用率：{_num((m.get('self_use_rate') or 0) * 100, 1, '%')}",
        f"年电费节省：{_num((m.get('annual_saving') or 0) / 10000, 2, ' 万元')}",
        f"年减少外购电量：{_num(m.get('annual_grid_reduction'), 0, ' kWh')}",
        f"年减碳量：{_num(m.get('co2_reduction'), 1, ' 吨')}",
        f"静态回收期：{_num(m.get('payback'), 1, ' 年')}",
        f"10 年 NPV：{_num((m.get('npv') or 0) / 10000, 2, ' 万元')}",
        f"IRR：{_fmt_irr(m)}",
        f"减排经济性：{_num(ctx.get('carbon_economy'), 0, ' 元/吨')}",
        f"最大需量：{_num(d.get('peak_demand_kw'), 1, ' kW')}",
        f"日充电量：{_num(d.get('daily_charge_kwh'), 1, ' kWh')}；"
        f"日放电量：{_num(d.get('daily_discharge_kwh'), 1, ' kWh')}",
        "",
        "逐时调度明细（电价 元/kWh，功率 kW，SOC kWh）：",
        build_series_text(ctx),
    ]
    return "\n".join(lines)


def extract_actions(report, current=None):
    """从报告末尾的 json 代码块中提取可执行参数建议，返回 (参数更新, 变更说明)。"""
    if not report:
        return {}, []
    blocks = re.findall(r"```(?:json)?\s*([\s\S]*?)```", report, re.IGNORECASE)
    actions = None
    for block in reversed(blocks):
        try:
            data = json.loads(block)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("actions"), list):
            actions = data["actions"]
            break
    if not actions:
        return {}, []

    raw = {}
    for item in actions:
        if isinstance(item, dict) and isinstance(item.get("param"), str):
            raw[item["param"]] = item.get("value")
    return normalize_updates(raw, current or {})


def _offline_answer(question, context, knowledge, reason="当前未配置 API Key"):
    """离线知识库回答；reason 用于说明为什么没有走大模型。"""
    ctx = context or {}
    m = ctx.get("metrics") or {}
    lines = [f"（{reason}，以下为离线知识库回答）", ""]

    if knowledge:
        for item in knowledge:
            lines.append(f"**{item['title']}**：{item['content']}")
            lines.append("")
    else:
        lines.append("知识库中没有直接匹配的内容，可以换个问法，或配置 API Key 后获得完整分析。")
        lines.append("")

    lines.extend([
        "**当前关键数据**",
        f"- IRR：{_fmt_irr(m)}；静态回收期：{_num(m.get('payback'), 1, ' 年')}",
        f"- 年电费节省：{_num((m.get('annual_saving') or 0) / 10000, 2, ' 万元')}；"
        f"年减碳量：{_num(m.get('co2_reduction'), 1, ' 吨')}",
        f"- 减排经济性：{_num(ctx.get('carbon_economy'), 0, ' 元/吨')}",
        "",
        "> 在左侧「AI 助手设置」填入 API Key（或改用本地 Ollama）后，可获得结合当前参数与知识库的完整对话回答。"
        if reason.startswith("当前未配置")
        else "> 请检查 API Key、Base URL、模型名称和网络后重试。",
    ])
    return "\n".join(lines)


def answer_question(question, context, history=None, config=None):
    """回答用户问题。优先大模型，失败时自动降级为离线回答。"""
    knowledge = retrieve(question, top_k=3)
    context_text = build_context_text(context)

    if not is_configured(config):
        return _offline_answer(question, context, knowledge)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": "当前系统数据：\n" + context_text},
    ]
    if knowledge:
        kb_text = "\n".join(f"[{item['title']}] {item['content']}" for item in knowledge)
        messages.append({"role": "system", "content": "知识库参考片段：\n" + kb_text})

    for msg in (history or [])[-6:]:
        if msg.get("role") in ("user", "assistant") and msg.get("content"):
            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": question})

    try:
        return chat_completion(messages, config)
    except Exception as exc:  # noqa: BLE001 - 任何失败都降级，保证页面可用
        return _offline_answer(question, context, knowledge, reason=f"大模型调用失败：{exc}")


def _fmt_hour_ranges(hours):
    """把小时列表压缩成 0:00-6:00 这样的区间文本。"""
    hours = sorted(int(hour) for hour in hours)
    if not hours:
        return "无"
    groups = []
    start = prev = hours[0]
    for hour in hours[1:]:
        if hour == prev + 1:
            prev = hour
            continue
        groups.append((start, prev))
        start = prev = hour
    groups.append((start, prev))
    return "、".join(f"{a}:00" if a == b else f"{a}:00-{b}:00" for a, b in groups)


def _offline_explain(context):
    """未配置大模型时，用规则从时序中提炼调度逻辑。"""
    ctx = context or {}
    hourly = ctx.get("hourly") or {}
    hours = hourly.get("hours") or list(range(24))
    charge = hourly.get("charge") or []
    discharge = hourly.get("discharge") or []
    charge_hours = [hours[i] for i, value in enumerate(charge) if i < len(hours) and (value or 0) > 1e-6]
    discharge_hours = [hours[i] for i, value in enumerate(discharge) if i < len(hours) and (value or 0) > 1e-6]

    daily_cost = ctx.get("daily_cost")
    baseline_cost = ctx.get("baseline_daily_cost")
    daily_carbon = ctx.get("daily_carbon_kg")
    baseline_carbon = ctx.get("baseline_daily_carbon_kg")
    carbon_delta = None
    if daily_carbon is not None and baseline_carbon is not None:
        carbon_delta = float(baseline_carbon) - float(daily_carbon)

    weight = ctx.get("carbon_weight")
    lines = [
        "（未配置大模型，以下为离线规则解读）",
        "",
        "**调度逻辑**",
        f"储能在 {_fmt_hour_ranges(charge_hours)} 充电，在 {_fmt_hour_ranges(discharge_hours)} 放电。"
        "整体思路是在谷段或低价时段购电存入电池，在峰段高价时段放出，替代高价购电。",
        "",
        "**经济与碳排**",
        f"日购电成本 {_num(daily_cost, 0, ' 元')}，无储能基线为 {_num(baseline_cost, 0, ' 元')}，"
        f"日节省 {_num(ctx.get('daily_saving'), 0, ' 元')}；日碳排放 {_num(daily_carbon, 0, ' kg')}，"
        f"较基线减少 {_num(carbon_delta, 0, ' kg')}。",
        "",
        "**优化建议**",
    ]
    tips = []
    if weight is not None and float(weight) == 0:
        tips.append("当前降碳权重为 0，方案以经济性优先；若更看重降碳，可在左侧把降碳权重调到 0.2~0.5 后重新优化。")
    elif weight is not None and float(weight) >= 0.6:
        tips.append("当前降碳权重较高，减碳效果更明显但经济性可能让位；若更看重收益，可适当下调权重。")
    tips.append("可尝试小幅调整储能容量与充放电功率，对比日成本与日碳排变化后再确定最终配置。")
    lines.extend(f"{i}. {tip}" for i, tip in enumerate(tips, 1))
    lines.extend([
        "",
        "> AI 不会自动修改参数；点击下方“应用并重算”后才会生效。",
        "",
        "```json",
        json.dumps({"actions": _offline_actions(ctx)}, ensure_ascii=False),
        "```",
    ])
    return "\n".join(lines)


def explain_schedule(context, config=None):
    """用自然语言解读当前调度方案；只做解读，不修改任何参数。"""
    if not is_configured(config):
        return _offline_explain(context)

    messages = [
        {
            "role": "system",
            "content": (
                "你是光储荷协同调度系统的方案解读助手，读者是零基础的园区业主。\n"
                "请只依据“当前系统数据”解读这份 24 小时调度方案：\n"
                "1. 说明储能在哪些谷段/低价时段充电、在哪些峰段/高价时段放电，以及这样安排的原因；\n"
                "2. 给出日购电成本、日碳排放，以及相对无储能基线的变化，可补充年化指标；\n"
                "3. 给出 1~2 条优化方向（如储能容量、峰谷价差、降碳权重），只做建议，不承诺收益；\n"
                "4. 所有数字必须来自给定数据，不得编造，数据缺失写“—”；\n"
                "5. 用简体中文，按“**调度逻辑** / **经济与碳排** / **优化建议**”三段输出，正文 300~500 字；\n"
                "6. 正文最后追加一个 json 代码块作为可执行建议，格式为：\n"
                '{"actions": [{"param": "参数名", "value": 数值, "reason": "一句话理由"}]}\n'
                "7. param 只能从下面的参数白名单中选择，value 必须在范围内；给出 1~3 条；"
                "没有合适建议时输出 {\"actions\": []}；JSON 代码块不计入正文字数。参数白名单：\n"
                + param_catalog()
            ),
        },
        {"role": "user", "content": "当前系统数据：\n" + build_context_text(context)},
    ]

    try:
        return chat_completion(messages, config, temperature=0.3)
    except Exception as exc:  # noqa: BLE001 - 失败时降级，保证页面可用
        return _offline_explain(context) + f"\n\n> 大模型调用失败：{exc}；已切换为离线解读。"


def _suggestions(context):
    """离线模式下基于指标给出 3 条可操作建议。"""
    ctx = context or {}
    m = ctx.get("metrics") or {}
    irr = m.get("irr")
    spread = float(ctx.get("price_peak", 0)) - float(ctx.get("price_valley", 0))
    self_use = m.get("self_use_rate") or 0
    weight = ctx.get("carbon_weight") or 0

    tips = []
    if irr is None:
        tips.append("当前无法计算 IRR，请先确认储能容量大于 0，且项目有正的年度净收益。")
    elif irr < 0.08:
        tips.append("IRR 偏低：可尝试调小储能容量以降低初始投入，或选择峰谷价差更大的电价场景。")
    elif irr > 0.2:
        tips.append("IRR 表现较好：可保持当前配置，同时关注电池衰减与运维成本变化。")
    else:
        tips.append("IRR 处于中等水平：可小幅调整储能容量与充放电功率，寻找更优组合。")

    if spread < 0.6:
        tips.append("峰谷价差较小，套利空间有限；如可执行分时电价，优先拉大峰段与谷段价差。")
    if self_use < 0.7:
        tips.append("光伏自用率不高：可适当增加储能容量，或调整策略让余电优先本地消纳。")
    if weight == 0:
        tips.append("降碳权重为 0：可尝试调到 0.2~0.5，观察减碳量与成本的变化。")
    if len(tips) < 3:
        tips.append("检查充放电功率上限是否足够；功率过小会限制峰谷套利能力。")
    return tips[:3]


def _offline_actions(context):
    """离线模式下按指标给出可一键应用的保守建议。"""
    ctx = context or {}
    m = ctx.get("metrics") or {}
    irr = m.get("irr")
    storage = float(ctx.get("storage_kwh") or 0)
    weight = float(ctx.get("carbon_weight") or 0)

    actions = []
    if irr is not None and irr < 0.08 and storage > 0:
        actions.append({
            "param": "storage_kwh",
            "value": max(10.0, round(storage * 0.75 / 10) * 10),
            "reason": "IRR 偏低，降低储能容量可减少初始投入",
        })
    if weight == 0:
        actions.append({
            "param": "carbon_weight",
            "value": 0.3,
            "reason": "当前仅追求经济性，可提高降碳权重观察减碳效果",
        })
    return actions[:2]


def _offline_report(context):
    ctx = context or {}
    m = ctx.get("metrics") or {}
    d = ctx.get("dispatch") or {}
    irr_txt = _fmt_irr(m)
    tips = _suggestions(ctx)

    findings = []
    if (m.get("self_use_rate") or 0) >= 0.8:
        findings.append("光伏自用率较高，说明发电大部分被本地消纳。")
    else:
        findings.append("光伏自用率偏低，中午富余电量仍有利用空间。")
    if (m.get("co2_reduction") or 0) > 0:
        findings.append(f"按分时碳因子核算，每年约减少 {_num(m.get('co2_reduction'), 1)} 吨碳排放。")
    if (m.get("payback") or 999) <= 6:
        findings.append("静态回收期较短，投资回收压力不大。")
    else:
        findings.append("静态回收期偏长，需关注电价政策与储能成本变化。")

    lines = [
        "## 光储荷协同优化 · AI 诊断报告",
        "",
        "> 当前未配置大模型，以下为基于系统指标的离线规则诊断；配置 API 后可生成更完整的 AI 报告。",
        "",
        "**一、方案概况**",
        f"- 数据源：{ctx.get('data_source', '—')}",
        f"- 储能：{ctx.get('storage_kwh', '—')} kWh，充放电功率上限 "
        f"{ctx.get('p_ch_max_kw', '—')} kW / {ctx.get('p_dis_max_kw', '—')} kW",
        f"- 电价：峰 {ctx.get('price_peak', '—')} 元/kWh，平 {ctx.get('price_flat', '—')}，"
        f"谷 {ctx.get('price_valley', '—')}",
        f"- 降碳权重：{ctx.get('carbon_weight', '—')}",
        "",
        "**二、核心指标解读**",
        f"- **日购电成本**：{_num(ctx.get('daily_cost'), 0, ' 元')}，"
        f"无储能基线 {_num(ctx.get('baseline_daily_cost'), 0, ' 元')}，"
        f"日节省 {_num(ctx.get('daily_saving'), 0, ' 元')}。",
        f"- **日碳排放**：{_num(ctx.get('daily_carbon_kg'), 0, ' kg')}，"
        f"无储能基线 {_num(ctx.get('baseline_daily_carbon_kg'), 0, ' kg')}。",
        f"- **IRR（内部收益率）**：{irr_txt}，衡量项目自身盈利能力。",
        f"- **静态回收期**：{_num(m.get('payback'), 1, ' 年')}；"
        f"**10 年 NPV**：{_num((m.get('npv') or 0) / 10000, 2, ' 万元')}。",
        f"- **年电费节省**：{_num((m.get('annual_saving') or 0) / 10000, 2, ' 万元')}；"
        f"**年减碳量**：{_num(m.get('co2_reduction'), 1, ' 吨')}。",
        f"- **减排经济性**：{_num(ctx.get('carbon_economy'), 0, ' 元/吨')}；"
        f"**光伏自用率**：{_num((m.get('self_use_rate') or 0) * 100, 1, '%')}。",
        "",
        "**三、主要发现**",
    ]
    lines.extend(f"- {item}" for item in findings)
    lines.extend(["", "**四、优化建议**"])
    lines.extend(f"{i}. {tip}" for i, tip in enumerate(tips, 1))
    lines.extend([
        "",
        "**五、风险提示**",
        "- 结果基于当前 24 小时数据与固定投资假设（1000 元/kWh、寿命 10 年、年运维 2%、折现率 6%），"
        "实际项目需结合真实造价、电价政策与设备衰减复核。",
        f"- 当前最大需量为 {_num(d.get('peak_demand_kw'), 1, ' kW')}，"
        "需量电费与变压器容量约束可能进一步影响实际收益。",
        "",
        "**六、可执行建议**",
    ])
    actions = _offline_actions(ctx)
    if actions:
        lines.extend([
            "```json",
            json.dumps({"actions": actions}, ensure_ascii=False),
            "```",
        ])
    else:
        lines.append("当前指标未触发预设调参规则，可手动调整参数观察效果。")
    return "\n".join(lines)


def generate_report(context, config=None):
    """生成 Markdown 诊断报告；优先大模型，失败时使用离线规则报告。"""
    if not is_configured(config):
        return _offline_report(context)

    context_text = build_context_text(context)
    messages = [
        {
            "role": "system",
            "content": (
                "你是光储荷协同调度系统的能源经济分析师。请基于“当前系统数据”生成一份 Markdown 诊断报告，"
                "读者是零基础的园区能源管理者。要求：\n"
                "1. 只使用给出的数据，不得编造数字，缺失数据用“—”表示。\n"
                "2. 结构固定为：## 一、方案概况；## 二、核心指标解读；## 三、主要发现；"
                "## 四、优化建议；## 五、风险提示；## 六、可执行建议。\n"
                "3. 核心指标解读需包含日购电成本、日碳排放、IRR、回收期与年化指标；"
                "如引用了逐时数据，说明充电、放电和 SOC 的关键时段。\n"
                "4. 优化建议给出 3 条具体、可操作的参数调整方向（储能容量、电价、光伏、降碳权重等），"
                "说明预期影响但不承诺收益。\n"
                "5. 正文 400~600 字，简体中文，表达清晰。\n"
                "6. “## 六、可执行建议”下只输出一个 json 代码块，不要写其他文字，格式为：\n"
                '{"actions": [{"param": "参数名", "value": 数值, "reason": "一句话理由"}]}\n'
                "7. param 只能从下面的参数白名单中选择，value 必须在范围内；给出 1~3 条；"
                "没有合适建议时输出 {\"actions\": []}。参数白名单：\n"
                + param_catalog()
            ),
        },
        {"role": "user", "content": "当前系统数据：\n" + context_text},
    ]

    try:
        return chat_completion(messages, config, temperature=0.4)
    except Exception as exc:  # noqa: BLE001
        return _offline_report(context) + f"\n\n> 大模型调用失败：{exc}；以上为离线规则报告。"

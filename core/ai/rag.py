"""极简本地知识库：不依赖向量库，用中文字符二元组 + 关键词做轻量检索。"""

import re

KNOWLEDGE_BASE = [
    {
        "title": "内部收益率 IRR",
        "content": (
            "IRR 是让项目 10 年净现金流的净现值等于 0 的折现率，可理解为这笔投资的年化回报率。"
            "初始投入按储能容量 × 1000 元/kWh 计，每年净收益 = 年电费节省 - 投资 × 2%。"
            "IRR 越高越好；储能容量为 0 或没有净收益时无法计算，页面显示“—”。"
        ),
        "keywords": ["IRR", "内部收益率", "回报率", "无法计算"],
    },
    {
        "title": "影响 IRR 的参数",
        "content": (
            "IRR 主要受初始投入和每年净收益影响。储能容量增大时投入线性增加，但电费节省增长有限，"
            "IRR 往往下降；峰谷电价差越大、光伏余电越多、充放电功率越充足，年节省越高，IRR 越高。"
        ),
        "keywords": ["IRR", "储能容量", "峰谷价差", "光伏", "充放电功率"],
    },
    {
        "title": "减排经济性",
        "content": (
            "减排经济性 = 年电费节省 ÷ 年减碳量，单位元/吨，表示每减少 1 吨二氧化碳能顺便省下多少电费。"
            "数值越高说明降碳与省钱越同向；它不是碳价或碳交易收入。年减碳量为 0 时按 0 处理。"
        ),
        "keywords": ["减排经济性", "元/吨", "减碳"],
    },
    {
        "title": "年减碳量",
        "content": (
            "年减碳量 =（基线购电碳排 - 优化后购电碳排）× 365 ÷ 1000，单位为吨。"
            "基线指不配置储能时的购电量；分时碳因子越高（如傍晚），在该时段少购电的减碳效果越明显。"
        ),
        "keywords": ["减碳量", "碳排放", "碳因子"],
    },
    {
        "title": "光伏自用率",
        "content": (
            "光伏自用率 = 光伏被本地负荷直接消纳的电量 ÷ 光伏总发电量。"
            "储能可把中午富余的光伏存起来供晚高峰使用，从而提高自用率。自用率低说明余电外送或浪费较多。"
        ),
        "keywords": ["光伏自用率", "消纳", "余电"],
    },
    {
        "title": "静态回收期与 NPV",
        "content": (
            "静态回收期 = 储能投资 ÷（年电费节省 - 年运维费），不考虑资金时间价值，越短越好。"
            "NPV 按 6% 折现率计算 10 年现金流，大于 0 说明项目在该资金成本下可行。"
        ),
        "keywords": ["回收期", "NPV", "净现值", "折现"],
    },
    {
        "title": "储能与 SOC",
        "content": (
            "储能按容量 kWh 配置，充放电功率上限 kW 限制每小时吞吐。模型假设充放电效率 95%，"
            "SOC 允许区间为容量的 10%~90%，初始与结束 SOC 均为 20%，保证每天循环平衡。"
        ),
        "keywords": ["储能", "SOC", "效率", "充放电"],
    },
    {
        "title": "峰谷套利原理",
        "content": (
            "峰段电价高、谷段电价低时，储能在谷段或低价时段充电，在峰段放电，赚取价差。"
            "峰谷价差越大、峰段负荷越集中，套利空间越大。"
        ),
        "keywords": ["峰谷", "套利", "电价", "充电", "放电"],
    },
    {
        "title": "需量控制",
        "content": (
            "模型记录全天最大购电功率作为需量，并按 30 元/kW 计入目标函数，用于削峰、降低需量电费。"
            "“需量控制与削峰填谷”图展示优化前后负荷曲线与最大需量控制线。"
        ),
        "keywords": ["需量", "削峰", "最大需量"],
    },
    {
        "title": "降碳权重",
        "content": (
            "降碳权重取 0~1：0 表示只追求经济成本最低，1 表示只追求碳排放最低。"
            "权重提高会改变调度策略，可能多花钱换减碳，因此 IRR 与减排经济性会随之变化。"
        ),
        "keywords": ["降碳权重", "目标权重", "优化"],
    },
    {
        "title": "CSV 数据上传",
        "content": (
            "侧边栏可上传 24 行 CSV，必须包含 hour、pv、load、emission_factor_ts 四列，且不能为负数。"
            "未上传或校验失败时使用内置样例数据；上传后光伏装机与效率输入被禁用，数据直接来自文件。"
        ),
        "keywords": ["CSV", "上传", "样例数据", "数据"],
    },
    {
        "title": "投资与财务假设",
        "content": (
            "当前固定假设：储能投资 1000 元/kWh，年运维费为投资额的 2%，项目寿命 10 年，NPV 折现率 6%。"
            "这些值不随界面参数变化，如需调整需修改 core/metrics.py。"
        ),
        "keywords": ["投资", "运维", "寿命", "假设"],
    },
]


def _tokens(text):
    """中文取二元组 + 英文数字串，作为轻量检索特征。"""
    text = (text or "").lower()
    tokens = set(re.findall(r"[a-z0-9]+", text))
    chinese = re.findall(r"[\u4e00-\u9fff]", text)
    for i in range(len(chinese) - 1):
        tokens.add(chinese[i] + chinese[i + 1])
    return tokens


def retrieve(query, top_k=3):
    """按关键词命中数 + 中文二元组重合度返回最相关的知识片段。"""
    q = _tokens(query)
    if not q:
        return []

    scored = []
    for item in KNOWLEDGE_BASE:
        text = item["title"] + " " + item["content"] + " " + " ".join(item["keywords"])
        score = len(q & _tokens(text))
        score += sum(3 for kw in item["keywords"] if kw.lower() in query.lower())
        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_k]]

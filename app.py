import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import pandas as pd
import numpy_financial as npf
from core.optimizer import run_optimization
from core.metrics import compute_metrics
from core.ai.assistant import answer_question, explain_schedule, extract_actions, generate_report
from core.ai.llm import chat_completion, is_configured
from core.ai.tuner import PARAM_META, parse_instruction, parse_instruction_llm
from core.storage import backend_label, list_scenarios, save_scenario
from core.auth import (
    authenticate_user,
    current_user as get_current_user,
    login_session,
    logout_session,
    register_user,
)
from io import BytesIO
import os
import requests

# 后端服务地址：优先级 Streamlit Secrets > 环境变量 > 本地默认
API_BASE = os.getenv("PV_API_URL", "http://127.0.0.1:8000").rstrip("/")
try:
    _secrets = st.secrets
    API_BASE = str(_secrets.get("PV_API_URL", API_BASE)).rstrip("/")
    # 把 Secrets 中的配置同步到环境变量，供大模型与数据库模块读取
    for _secret_key in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL",
                        "DATABASE_URL", "SUPABASE_DB_URL", "PV_DB_PATH"):
        if _secret_key in _secrets:
            os.environ[_secret_key] = str(_secrets[_secret_key])
except Exception:
    pass

# 报告建议：业务参数 -> 侧边栏控件 key
PARAM_KEY_MAP = {
    "storage_kwh": "cfg_storage_kwh",
    "p_ch_max": "cfg_p_ch_max",
    "p_dis_max": "cfg_p_dis_max",
    "pv_capacity": "cfg_pv_capacity",
    "pv_efficiency": "cfg_pv_efficiency",
    "price_peak": "cfg_price_peak",
    "price_flat": "cfg_price_flat",
    "price_valley": "cfg_price_valley",
    "carbon_weight": "cfg_carbon_weight",
}


def pareto_weight_grid(steps=11):
    """与后端一致的权重扫描网格：高降碳权重区间加密，避免权衡点被均匀步长跳过。"""
    if steps <= 2:
        return [0.0, 1.0][:steps]
    kappa = 0.1
    prices = np.logspace(-0.5, 2.0, steps - 2)
    weights = [0.0] + [float(price / (price + kappa)) for price in prices] + [1.0]
    return sorted({round(weight, 6) for weight in weights})


def _action_rows(base, updates):
    """把参数更新整理成“参数/当前值/建议值/单位”表格。"""
    rows = []
    for name, value in (updates or {}).items():
        label, _, _, unit, digits = PARAM_META[name]
        old = (base or {}).get(name)
        rows.append({
            "参数": label,
            "当前值": "—" if old is None else f"{float(old):.{digits}f}",
            "建议值": f"{value:.{digits}f}",
            "单位": unit or "—",
        })
    return rows


# ============ 内置样例数据（未上传CSV时的默认数据源） ============
SAMPLE_DF = pd.DataFrame({
    "hour": list(range(24)),
    "pv": [0, 0, 0, 0, 0, 0, 10, 40, 120, 260, 420, 380, 320, 240, 140, 60, 20, 0, 0, 0, 0, 0, 0, 0],
    "load": [200, 195, 190, 192, 198, 205, 220, 245, 270, 300, 340, 360, 350, 330, 310, 290, 270, 250, 240, 230,
             220, 215, 210, 205],
    "emission_factor_ts": [0.52, 0.53, 0.54, 0.53, 0.52, 0.55, 0.62, 0.72, 0.78, 0.82, 0.80, 0.76,
                           0.74, 0.75, 0.77, 0.81, 0.84, 0.86, 0.83, 0.78, 0.70, 0.61, 0.54, 0.52]
})
# 样例光伏出力对应的参考装机容量与效率（用于随侧边栏参数等比缩放）
SAMPLE_PV_REF_CAPACITY = 500
SAMPLE_PV_REF_EFFICIENCY = 0.85

st.set_page_config(
    page_title="光储荷协同优化决策平台",
    layout="wide",
    page_icon="🌿",
    initial_sidebar_state="locked",  # 锁定侧边栏，隐藏折叠按钮
    menu_items=None
)

st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stToolbar"] {display: none !important;}
    header[data-testid="stHeader"] {
        background-color: transparent !important;
        height: 3rem !important;
    }
    .main-title {
        text-align: center;
        background: linear-gradient(90deg, #1b5e20, #4caf50, #2e7d32);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 900;
        font-size: 2.8rem;
        margin-bottom: 5px;
        letter-spacing: 1px;
    }
    .sub-title {
        text-align: center;
        color: #558b2f;
        font-size: 1.05rem;
        margin-bottom: 30px;
        font-weight: 500;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff !important;
        padding: 18px !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 15px rgba(46, 125, 50, 0.08) !important;
        border-top: 4px solid #4caf50 !important;
        transition: all 0.3s ease !important;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(46, 125, 50, 0.2) !important;
    }
    div[data-testid="stMetric"] label {
        color: #555555 !important;
        font-size: clamp(0.78rem, 0.9vw, 0.95rem) !important;
        font-weight: bold !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #2e7d32 !important;
        font-weight: 900 !important;
        font-size: clamp(1.35rem, 1.6vw, 2rem) !important;
    }
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e0e0e0;
        box-shadow: 2px 0 10px rgba(0,0,0,0.02);
    }
    .stDownloadButton button {
        background: linear-gradient(135deg, #43a047, #2e7d32) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: bold !important;
        font-size: 1.05rem !important;
        padding: 12px 24px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 10px rgba(46, 125, 50, 0.3) !important;
    }
    .stDownloadButton button:hover {
        transform: scale(1.02);
        box-shadow: 0 6px 15px rgba(46, 125, 50, 0.5) !important;
    }
    /* 隐藏单选框圆点 */
    [data-testid="stRadio"] label > div:first-child,
    [data-testid="stRadioGroup"] [data-testid="stRadioOption"] > div > div:first-child {
        display: none !important;
    }
    /* 让导航容器占满内容区宽度，实现整体居中 */
    [data-testid="stElementContainer"]:has([data-testid="stRadio"]) {
        width: 100% !important;
        display: flex !important;
        justify-content: center !important;
    }
    [data-testid="stRadio"] {
        display: flex !important;
        justify-content: center !important;
        width: 100% !important;
        margin-top: 24px !important;
    }
    [data-testid="stRadioGroup"],
    div[role="radiogroup"] {
        display: flex !important;
        justify-content: center !important;
        align-items: stretch !important;
        flex-wrap: nowrap !important;
        gap: 12px !important;
        border-bottom: none !important;
        padding: 8px 0 24px 0 !important;
        width: 100% !important;
    }
    /* 五个页签按内容宽度排成一行并整体居中 */
    [data-testid="stRadioGroup"] > div {
        flex: 0 0 auto !important;
        min-width: 0 !important;
        display: flex !important;
    }
    [data-testid="stRadioGroup"] [data-testid="stRadioOption"],
    div[role="radiogroup"] > label {
        font-size: clamp(0.85rem, 1.15vw, 1.45rem) !important;
        font-weight: 900 !important;
        color: #2e7d32 !important;
        cursor: pointer;
        margin: 0 !important;
        padding: 12px 14px !important;
        background: linear-gradient(135deg, #f1f8e9, #e8f5e9) !important;
        border: 2px solid #c8e6c9 !important;
        border-radius: 16px !important;
        box-shadow: 0 4px 14px rgba(46, 125, 50, 0.10) !important;
        transition: all 0.25s ease !important;
        flex: 0 0 auto !important;
        justify-content: center !important;
        text-align: center !important;
        white-space: nowrap !important;
    }
    /* 确保卡片内文字同步缩放且不换行 */
    [data-testid="stRadioOption"] p,
    [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] {
        font-size: clamp(0.85rem, 1.15vw, 1.45rem) !important;
        font-weight: 900 !important;
        line-height: 1.2 !important;
        margin: 0 !important;
        text-align: center !important;
        white-space: nowrap !important;
    }
    @media (max-width: 1150px) {
        [data-testid="stRadioGroup"] {
            flex-wrap: wrap !important;
        }
        [data-testid="stRadioGroup"] > div {
            flex: 0 0 auto !important;
        }
    }
    [data-testid="stRadioOption"]:hover,
    div[role="radiogroup"] > label:hover {
        color: #1b5e20 !important;
        border-color: #66bb6a !important;
        transform: translateY(-4px);
        box-shadow: 0 8px 22px rgba(46, 125, 50, 0.22) !important;
    }
    [data-testid="stRadioOption"][data-selected="true"],
    [data-testid="stRadioOption"]:has(input:checked),
    div[role="radiogroup"] > label[data-checked="true"],
    div[role="radiogroup"] > label:has(input:checked) {
        color: #ffffff !important;
        background: linear-gradient(135deg, #43a047, #2e7d32) !important;
        border-color: #1b5e20 !important;
        box-shadow: 0 8px 24px rgba(46, 125, 50, 0.35) !important;
    }
    [data-testid="stRadioOption"][data-selected="true"] p,
    [data-testid="stRadioOption"]:has(input:checked) p,
    div[role="radiogroup"] > label[data-checked="true"] p,
    div[role="radiogroup"] > label:has(input:checked) p {
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🌿 光储荷协同智能调度系统</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Photovoltaic-Storage-Load Synergistic Optimization Platform</div>',
            unsafe_allow_html=True)

# ============ 侧边栏参数默认值（仅首次初始化，之后可由用户手动调整或应用报告建议） ============
_PARAM_DEFAULTS = {
    "cfg_pv_capacity": 500,
    "cfg_pv_efficiency": 0.85,
    "cfg_storage_kwh": 200,
    "cfg_p_ch_max": 100,
    "cfg_p_dis_max": 100,
    "cfg_price_peak": 1.2,
    "cfg_price_flat": 0.7,
    "cfg_price_valley": 0.3,
    "cfg_carbon_weight": 0.0,
}
for _key, _value in _PARAM_DEFAULTS.items():
    st.session_state.setdefault(_key, _value)

# ============ 应用报告建议：写入待更新参数（必须在侧边栏控件创建之前执行） ============
if st.session_state.get("pending_param_update"):
    for _key, _value in st.session_state["pending_param_update"].items():
        st.session_state[_key] = _value
    st.session_state["pending_param_update"] = {}

with st.sidebar:
    st.markdown("**👤 账号**")
    user = get_current_user()
    if user:
        st.caption(f"已登录：{user['username']}")
        if st.button("🚪 退出登录", key="auth_logout", use_container_width=True):
            logout_session()
            st.rerun()
    else:
        st.caption("未登录：可匿名试用；登录后可保存并查看个人历史")
        if st.button("🔐 登录 / 注册", key="auth_open", use_container_width=True):
            st.session_state["auth_panel"] = not st.session_state.get("auth_panel", False)
            st.rerun()
        if st.session_state.get("auth_panel"):
            login_tab, register_tab = st.tabs(["登录", "注册"])
            with login_tab:
                with st.form("auth_login_form"):
                    login_name = st.text_input("用户名", key="auth_login_name")
                    login_password = st.text_input("密码", type="password", key="auth_login_password")
                    login_submit = st.form_submit_button("登录", use_container_width=True)
                if login_submit:
                    account = authenticate_user(login_name, login_password)
                    if account:
                        login_session(account)
                        st.session_state["auth_panel"] = False
                        st.rerun()
                    else:
                        st.error("用户名或密码错误")
            with register_tab:
                with st.form("auth_register_form"):
                    reg_name = st.text_input("用户名", key="auth_reg_name",
                                             help="2-20 位中文、字母、数字或下划线")
                    reg_password = st.text_input("密码", type="password", key="auth_reg_password",
                                                 help="至少 6 位")
                    reg_confirm = st.text_input("确认密码", type="password", key="auth_reg_confirm")
                    reg_submit = st.form_submit_button("注册并登录", use_container_width=True)
                if reg_submit:
                    if reg_password != reg_confirm:
                        st.error("两次输入的密码不一致")
                    else:
                        account, error = register_user(reg_name, reg_password)
                        if account:
                            login_session(account)
                            st.session_state["auth_panel"] = False
                            st.rerun()
                        else:
                            st.error(error)
    st.markdown("---")
    st.markdown("**🛠 参数配置中心**")
    st.markdown("---")
    st.markdown("**📂 时序数据上传（CSV）**")
    st.caption("格式：hour, pv, load, emission_factor_ts，共24行；不上传则默认使用内置样例数据")
    buf = BytesIO()
    SAMPLE_DF.to_csv(buf, index=False, encoding="utf-8-sig")
    buf.seek(0)
    st.download_button(
        label="📥 下载CSV模板",
        data=buf,
        file_name="光储荷时序模板_分时碳因子.csv",
        mime="text/csv"
    )
    uploaded_file = st.file_uploader("上传光伏负荷时序表", type="csv")
    use_real_data = False
    pv_forecast = None
    load_forecast = None
    emission_factor_ts = None
    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
            need_cols = {"hour", "pv", "load", "emission_factor_ts"}
            if not need_cols.issubset(df_upload.columns):
                st.error("❌ CSV缺少必要列！必须包含 hour、pv、load、emission_factor_ts")
            elif len(df_upload) != 24:
                st.error("❌ 数据行数不对，必须是24个时刻（0~23点）")
            else:
                df_upload = df_upload.sort_values("hour").reset_index(drop=True)
                pv_forecast = df_upload["pv"].values.astype(float)
                load_forecast = df_upload["load"].values.astype(float)
                emission_factor_ts = df_upload["emission_factor_ts"].values.astype(float)
                if np.any(pv_forecast < 0) or np.any(load_forecast < 0) or np.any(emission_factor_ts < 0):
                    st.error("❌ pv、load、emission_factor_ts不能为负数！")
                else:
                    st.success("✅ 数据读取成功！使用上传真实时序数据（含分时碳因子）")
                    use_real_data = True
        except Exception as e:
            st.error(f"文件读取失败：{str(e)}")

    st.markdown("**🔆 光伏发电**")
    pv_capacity = st.number_input("光伏装机容量 (kW)", min_value=10, max_value=5000, step=10,
                                  disabled=use_real_data, key="cfg_pv_capacity")
    pv_efficiency = st.slider("系统转换效率", 0.6, 1.0, step=0.01, disabled=use_real_data,
                              key="cfg_pv_efficiency")

    st.markdown("**🔋 储能配置**")
    storage_kwh = st.number_input("储能系统容量 (kWh)", min_value=0, max_value=2000, step=10,
                                  key="cfg_storage_kwh")
    p_ch_max = st.number_input("最大充电功率 (kW)", min_value=0, max_value=500, step=10,
                               key="cfg_p_ch_max")
    p_dis_max = st.number_input("最大放电功率 (kW)", min_value=0, max_value=500, step=10,
                                key="cfg_p_dis_max")

    with st.expander("⚙️ 外部环境与电价", expanded=False):
        price_peak = st.number_input("峰段电价 (元/kWh)", step=0.05, key="cfg_price_peak")
        price_flat = st.number_input("平段电价 (元/kWh)", step=0.05, key="cfg_price_flat")
        price_valley = st.number_input("谷段电价 (元/kWh)", step=0.05, key="cfg_price_valley")
        # 未上传CSV时，提供一套默认的内置分时碳强度
        st.caption("👉 未上传CSV时默认使用内置样例分时碳因子；上传CSV时使用文件内emission_factor_ts")

    st.markdown("---")
    st.markdown("**🎯 优化目标权重**")
    carbon_weight = st.slider("降碳权重 (0=纯经济, 1=纯降碳)", 0.0, 1.0, step=0.05,
                              key="cfg_carbon_weight")

    st.markdown("---")
    st.markdown("**🤖 AI 助手设置（OpenAI 兼容）**")
    st.session_state.setdefault("ai_api_key", "")
    st.session_state.setdefault("ai_base_url", "https://api.deepseek.com/v1")
    st.session_state.setdefault("ai_model", "deepseek-chat")
    st.text_input("API Key", type="password", key="ai_api_key", placeholder="sk-...（本地 Ollama 可留空）")
    with st.expander("高级设置", expanded=False):
        st.text_input("API Base URL", key="ai_base_url")
        st.text_input("模型名称", key="ai_model")
    st.caption("支持 DeepSeek、豆包、通义千问等 OpenAI 兼容接口；本地 Ollama 示例："
               "Base URL 填 http://localhost:11434/v1，模型填 qwen2.5，Key 留空。"
               "Key 仅保存在当前会话内存，也可设置环境变量 DEEPSEEK_API_KEY。")

T = 24
hours = np.arange(T)
# 未上传真实数据时，默认使用内置样例数据（光伏出力随装机容量/效率等比缩放）
if not use_real_data:
    pv_forecast = SAMPLE_DF["pv"].values.astype(float) \
                  * (pv_capacity / SAMPLE_PV_REF_CAPACITY) \
                  * (pv_efficiency / SAMPLE_PV_REF_EFFICIENCY)
    load_forecast = SAMPLE_DF["load"].values.astype(float)
    emission_factor_ts = SAMPLE_DF["emission_factor_ts"].values.astype(float)

price_buy = np.ones(T) * price_flat
price_buy[0:7] = price_valley  # 0~6 深夜谷段
price_buy[11:14] = price_flat  # 中午光伏大发，平段
price_buy[17:22] = price_peak  # 17~21 晚高峰，电价最贵，储能放电

# ✅ params 现在传入时序碳数组 emission_factor_ts，不再传固定 emission_factor
params = {
    "storage_kwh": storage_kwh,
    "p_ch_max": p_ch_max,
    "p_dis_max": p_dis_max,
    "carbon_weight": carbon_weight,
    "emission_factor_ts": emission_factor_ts
}

baseline_grid_buy = np.maximum(0, load_forecast - pv_forecast)

# ============ 优先调用 FastAPI 后端计算；后端不可用时回退本地计算 ============
api_used = False
api_error = ""
try:
    api_resp = requests.post(
        f"{API_BASE}/api/optimize",
        json={
            "pv": pv_forecast.tolist(),
            "load": load_forecast.tolist(),
            "price_buy": price_buy.tolist(),
            "emission_factor_ts": emission_factor_ts.tolist(),
            "params": {
                "storage_kwh": float(storage_kwh),
                "p_ch_max": float(p_ch_max),
                "p_dis_max": float(p_dis_max),
                "carbon_weight": float(carbon_weight),
            },
        },
        timeout=60,
    )
    api_resp.raise_for_status()
    payload = api_resp.json()
    flow = payload["dispatch"]
    res = {
        "grid_buy": np.asarray(flow["grid_buy"], dtype=float),
        "charge": np.asarray(flow["charge"], dtype=float),
        "discharge": np.asarray(flow["discharge"], dtype=float),
        "soc": np.asarray(flow["soc"], dtype=float),
        "pv_self": np.asarray(flow["pv_self"], dtype=float),
        "peak_demand": float(flow["peak_demand"]),
    }
    metrics = payload["metrics"]
    api_used = True
except Exception as exc:
    api_error = str(exc)[:120]
    res = run_optimization(pv_forecast, load_forecast, price_buy, params)
    metrics = compute_metrics(res, pv_forecast, price_buy, params, baseline_grid_buy)
irr_text = f"{metrics['irr'] * 100:.1f}%" if metrics.get('irr') is not None else "—"

# ============ AI 助手上下文（供问答与诊断报告使用） ============
ai_config = {
    "api_key": st.session_state.get("ai_api_key", ""),
    "base_url": st.session_state.get("ai_base_url", "https://api.deepseek.com/v1"),
    "model": st.session_state.get("ai_model", "deepseek-chat"),
}
ai_ready = is_configured(ai_config)
carbon_economy = metrics["annual_saving"] / metrics["co2_reduction"] if metrics["co2_reduction"] > 0 else 0
daily_cost = float((res["grid_buy"] * price_buy).sum())
baseline_daily_cost = float((baseline_grid_buy * price_buy).sum())
daily_carbon_kg = float((res["grid_buy"] * emission_factor_ts).sum())
baseline_daily_carbon_kg = float((baseline_grid_buy * emission_factor_ts).sum())
ai_context = {
    "data_source": "上传的真实时序 CSV" if use_real_data else "内置样例数据",
    "pv_capacity_kw": pv_capacity,
    "pv_efficiency": pv_efficiency,
    "storage_kwh": storage_kwh,
    "p_ch_max_kw": p_ch_max,
    "p_dis_max_kw": p_dis_max,
    "price_peak": price_peak,
    "price_flat": price_flat,
    "price_valley": price_valley,
    "carbon_weight": carbon_weight,
    "pv_daily_kwh": float(pv_forecast.sum()),
    "load_daily_kwh": float(load_forecast.sum()),
    "daily_cost": daily_cost,
    "baseline_daily_cost": baseline_daily_cost,
    "daily_saving": baseline_daily_cost - daily_cost,
    "daily_carbon_kg": daily_carbon_kg,
    "baseline_daily_carbon_kg": baseline_daily_carbon_kg,
    "metrics": metrics,
    "carbon_economy": carbon_economy,
    "dispatch": {
        "peak_demand_kw": float(res["peak_demand"]) if res is not None else None,
        "daily_charge_kwh": float(res["charge"].sum()) if res is not None else None,
        "daily_discharge_kwh": float(res["discharge"].sum()) if res is not None else None,
    },
    "hourly": {
        "hours": list(range(T)),
        "price": price_buy.tolist(),
        "pv": pv_forecast.tolist(),
        "load": load_forecast.tolist(),
        "grid_buy": res["grid_buy"].tolist(),
        "charge": res["charge"].tolist(),
        "discharge": res["discharge"].tolist(),
        "soc": res["soc"].tolist(),
    },
}

pio.templates.default = "plotly_white"
layout_theme = dict(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#424242', family="sans-serif"),
    xaxis=dict(showgrid=True, gridcolor='#f0f0f0', zeroline=False),
    yaxis=dict(showgrid=True, gridcolor='#f0f0f0', zeroline=False),
    hovermode="x unified",
    margin=dict(l=20, r=20, t=40, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
)

fig1 = go.Figure()
fig1.add_trace(go.Scatter(x=hours, y=load_forecast, name="园区负荷", mode="lines",
                          line=dict(color='#2196f3', width=3, shape='spline')))
fig1.add_trace(go.Scatter(x=hours, y=pv_forecast, name="光伏出力", mode="lines", fill='tozeroy',
                          line=dict(color='#ff9800', width=3, shape='spline'), fillcolor='rgba(255, 152, 0, 0.15)'))
fig1.update_layout(height=340, **layout_theme)

fig2 = go.Figure()
if res is not None:
    fig2.add_trace(go.Bar(x=hours, y=res["charge"], name="储能充电 (消纳)", marker_color='#66bb6a', opacity=0.85))
    fig2.add_trace(go.Bar(x=hours, y=-res["discharge"], name="储能放电 (顶峰)", marker_color='#ef5350', opacity=0.85))
    fig2.add_trace(go.Scatter(x=hours, y=res["soc"], name="荷电状态 (SOC)", mode="lines+markers", yaxis="y2",
                              line=dict(color='#2e7d32', width=4)))
    fig2.update_layout(
        yaxis2=dict(title="SOC (kWh)", overlaying='y', side='right', showgrid=False, color='#2e7d32'),
        height=380, barmode='relative', **layout_theme
    )

fig3 = go.Figure()
fig3.add_trace(
    go.Scatter(x=hours, y=load_forecast, name="原始园区负荷", mode="lines", line=dict(color='#b0bec5', dash='dash')))
if res is not None:
    grid_curve = res["grid_buy"] + pv_forecast
    fig3.add_trace(
        go.Scatter(x=hours, y=grid_curve, name="优化后电网取电", fill='tozeroy', line=dict(color='#2e7d32', width=3)))
    peak_limit = res["peak_demand"]
    fig3.add_hline(y=peak_limit, line_dash="dot", line_color="red",
                   annotation_text=f"最大需量控制线: {peak_limit:.1f} kW")
fig3.update_layout(
    title="📉 基于需量控制的园区负荷削峰效果",
    xaxis_title="小时", yaxis_title="功率 (kW)",
    height=340, **layout_theme
)

# 🌱 碳排放时序图：基线（无储能）与优化后逐时碳排放对比
fig_carbon = go.Figure()
carbon_baseline = baseline_grid_buy * emission_factor_ts
fig_carbon.add_trace(go.Scatter(
    x=hours, y=carbon_baseline, name="基线碳排放 (无储能)", mode="lines",
    line=dict(color='#b0bec5', width=2.5, dash='dash')))
if res is not None:
    carbon_opt = res["grid_buy"] * emission_factor_ts
    fig_carbon.add_trace(go.Scatter(
        x=hours, y=carbon_opt, name="优化后碳排放", mode="lines", fill='tozeroy',
        line=dict(color='#2e7d32', width=3, shape='spline'),
        fillcolor='rgba(46, 125, 50, 0.15)'))
    fig_carbon.add_trace(go.Scatter(
        x=hours, y=emission_factor_ts, name="分时碳因子", mode="lines", yaxis="y2",
        line=dict(color='#ffa726', width=2, dash='dot')))
fig_carbon.update_layout(
    title="🌱 碳排放时序对比（逐时）",
    xaxis_title="小时", yaxis_title="碳排放 (kgCO₂)",
    yaxis2=dict(title="碳因子 (tCO₂/MWh)", overlaying='y', side='right', showgrid=False, color='#ffa726'),
    height=360, **layout_theme
)

nav_selection = st.radio(
    "导航菜单",
    ["📊 核心调度与效益", "🔍 多方案深度对比", "📉 敏感性边界分析", "📄 智能评估报告导出", "🤖 AI 智能助手"],
    horizontal=True,
    label_visibility="collapsed"
)

if nav_selection == "📊 核心调度与效益":
    st.markdown("**📌 年度综合效益核算**")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    # 计算一个边际减排成本（多降一吨碳，需要多花多少钱）
    carbon_marginal_cost = (metrics['annual_saving'] / metrics['co2_reduction']) if metrics['co2_reduction'] > 0 else 0
    m1.metric("⚡ 光伏自用率", f"{metrics['self_use_rate'] * 100:.1f}%")
    m2.metric("🌱 年减碳量", f"{metrics['co2_reduction']:.1f} 吨")
    m3.metric("💰 年电费节省", f"{metrics['annual_saving'] / 10000:.2f} 万元")
    m4.metric("⏳ 静态回收期", f"{metrics['payback']:.1f} 年")
    m5.metric("📊 内部收益率 (IRR)", irr_text,
              help="按储能投资与10年净现金流测算的内部收益率，用于衡量项目自身盈利能力。")
    # 新增：高级投资指标
    m6.metric("📈 减排经济性", f"{carbon_marginal_cost:.0f} 元/吨",
              help="每减少一吨碳排放对应的电费节省，该值越高说明降碳方案越具经济性。")
    st.markdown("<br>", unsafe_allow_html=True)
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.markdown("<h4 style='text-align: center; color: #2e7d32; margin-bottom: 0;'>📈 时序预测曲线 (24h)</h4>",
                    unsafe_allow_html=True)
        st.plotly_chart(fig1, use_container_width=True)
    with col_chart2:
        st.markdown("<h4 style='text-align: center; color: #2e7d32; margin-bottom: 0;'>⚡ 逐时智能调度策略</h4>",
                    unsafe_allow_html=True)
        st.plotly_chart(fig2, use_container_width=True)
    st.markdown("<h4 style='text-align: center; color: #2e7d32; margin-bottom: 0;'>🌱 碳排放时序对比 (24h)</h4>",
                unsafe_allow_html=True)
    st.plotly_chart(fig_carbon, use_container_width=True)
    st.markdown("<h4 style='text-align: center; color: #2e7d32; margin-bottom: 0;'>📉 需量控制与削峰填谷</h4>",
                unsafe_allow_html=True)
    st.plotly_chart(fig3, use_container_width=True)
    st.caption(f"当前数据源：{'上传的真实时序 CSV' if use_real_data else '内置样例数据（未上传 CSV 时默认使用）'}")
    st.markdown("**🗂 方案入库与历史记录**")
    storage_name = backend_label()
    if user is None:
        st.info("当前为匿名试用：计算与图表全部可用；登录后可保存方案并查看个人历史。")
        if st.button("🔐 登录 / 注册后可保存", key="save_login"):
            st.session_state["auth_panel"] = True
            st.rerun()
    else:
        save_col, info_col = st.columns([1, 3])
        with save_col:
            if st.button("💾 保存当前方案", key="save_scenario"):
                scenario_name = f"{'上传数据' if use_real_data else '样例数据'} · {storage_kwh:.0f} kWh"
                scenario_params = {key: float(value) for key, value in params.items()
                                   if key != "emission_factor_ts"}
                scenario_metrics = {key: (None if value is None else float(value))
                                    for key, value in metrics.items()}
                try:
                    saved_id, _ = save_scenario(scenario_name, scenario_params, scenario_metrics,
                                                user_id=user["id"])
                    st.success(f"已保存到 {storage_name}，方案 ID：{saved_id}（账号：{user['username']}）")
                except Exception as exc:
                    st.error(f"保存失败：{exc}")
        with info_col:
            st.caption(f"当前账号：{user['username']} ｜ 存储：{storage_name} ｜ 数据表：scenarios / datasets")
            if storage_name.startswith("SQLite"):
                st.caption("提示：配置 SUPABASE_DB_URL 后，云端可持久化保存历史。")

        with st.expander("查看我的历史方案（最近 10 条）", expanded=False):
            try:
                history = list_scenarios(10, user_id=user["id"])
            except Exception as exc:
                history = None
                st.caption(f"历史记录不可用：{exc}")
            if history is not None:
                if history:
                    history_df = pd.DataFrame(history).rename(columns={
                        "id": "ID", "name": "方案名称", "created_at": "保存时间",
                        "storage_kwh": "储能(kWh)", "carbon_weight": "降碳权重",
                        "irr": "IRR", "annual_saving": "年节省(元)",
                        "co2_reduction": "年减碳(吨)", "payback": "回收期(年)",
                    })
                    history_df["IRR"] = history_df["IRR"].apply(
                        lambda value: f"{value * 100:.1f}%" if value is not None else "—")
                    st.dataframe(history_df, use_container_width=True, hide_index=True)
                    st.caption(f"数据来源：{storage_name}（仅显示账号 {user['username']} 的记录）")
                else:
                    st.caption("暂无历史记录，点击上方「保存当前方案」即可入库。")

elif nav_selection == "🔍 多方案深度对比":
    st.markdown("**🔍 多配置方案测算对比**")
    st.info("系统自动测算 100kWh / 200kWh / 300kWh 三种储能配置的经济与减排效益。")
    compare_results = []
    compare_api_used = False
    try:
        compare_resp = requests.post(
            f"{API_BASE}/api/compare",
            json={
                "pv": pv_forecast.tolist(),
                "load": load_forecast.tolist(),
                "price_buy": price_buy.tolist(),
                "emission_factor_ts": emission_factor_ts.tolist(),
                "params": {
                    "storage_kwh": float(storage_kwh),
                    "p_ch_max": float(p_ch_max),
                    "p_dis_max": float(p_dis_max),
                    "carbon_weight": float(carbon_weight),
                },
                "storage_caps": [100, 200, 300],
            },
            timeout=90,
        )
        compare_resp.raise_for_status()
        for item in compare_resp.json()["results"]:
            m_temp = item["metrics"]
            if m_temp is None:
                continue
            cap = item["storage_kwh"]
            compare_results.append({
                "储能容量": f"{cap:.0f} kWh",
                "光伏自用率": f"{m_temp['self_use_rate'] * 100:.1f}%",
                "年减碳量": f"{m_temp['co2_reduction']:.1f} 吨",
                "年电费节省": f"{m_temp['annual_saving'] / 10000:.2f} 万元",
                "静态回收期": f"{m_temp['payback']:.1f} 年"
            })
        compare_api_used = True
    except Exception:
        for cap in [100, 200, 300]:
            temp_params = params.copy()
            temp_params["storage_kwh"] = cap
            res_temp = run_optimization(pv_forecast, load_forecast, price_buy, temp_params)
            if res_temp is not None:
                m_temp = compute_metrics(res_temp, pv_forecast, price_buy, temp_params, baseline_grid_buy)
                compare_results.append({
                    "储能容量": f"{cap} kWh",
                    "光伏自用率": f"{m_temp['self_use_rate'] * 100:.1f}%",
                    "年减碳量": f"{m_temp['co2_reduction']:.1f} 吨",
                    "年电费节省": f"{m_temp['annual_saving'] / 10000:.2f} 万元",
                    "静态回收期": f"{m_temp['payback']:.1f} 年"
                })
    df_compare = pd.DataFrame(compare_results)
    st.dataframe(df_compare, use_container_width=True, hide_index=True)
    fig_compare = go.Figure()
    fig_compare.add_trace(
        go.Bar(x=df_compare["储能容量"], y=[float(x.split()[0]) for x in df_compare["年减碳量"]], name="年减碳量 (吨)",
               marker_color='#43a047'))
    fig_compare.add_trace(
        go.Scatter(x=df_compare["储能容量"], y=[float(x.split()[0]) for x in df_compare["静态回收期"]],
                   name="回收期 (年)", mode='lines+markers+text', text=df_compare["静态回收期"],
                   textposition="top center", yaxis="y2", marker_color='#ff7043', line=dict(width=3)))
    fig_compare.update_layout(**{
        **layout_theme,
        "title": "不同储能配置的减碳与回收期对比",
        "yaxis": dict(title="年减碳量 (吨)", showgrid=True, gridcolor='#f0f0f0', zeroline=False),
        "yaxis2": dict(title="回收期 (年)", overlaying='y', side='right', showgrid=False),
        "height": 450,
        "margin": dict(t=60)
    })
    st.plotly_chart(fig_compare, use_container_width=True)

    st.markdown("---")
    st.markdown("**⚖️ 经济—碳排权衡前沿（帕累托）**")
    st.caption("系统在降碳权重 0~1 之间按碳价等效取 11 档（高权重区间加密），输出每档的日运行成本与日碳排放，并筛出非支配解形成帕累托前沿。")
    pareto_points = []
    pareto_front = []
    pareto_baseline = {}
    pareto_api_used = False
    try:
        pareto_resp = requests.post(
            f"{API_BASE}/api/pareto",
            json={
                "pv": pv_forecast.tolist(),
                "load": load_forecast.tolist(),
                "price_buy": price_buy.tolist(),
                "emission_factor_ts": emission_factor_ts.tolist(),
                "params": {
                    "storage_kwh": float(storage_kwh),
                    "p_ch_max": float(p_ch_max),
                    "p_dis_max": float(p_dis_max),
                    "carbon_weight": float(carbon_weight),
                },
                "steps": 11,
            },
            timeout=90,
        )
        pareto_resp.raise_for_status()
        pareto_payload = pareto_resp.json()
        pareto_points = pareto_payload["points"]
        pareto_front = pareto_payload["pareto"]
        pareto_baseline = pareto_payload["baseline"]
        pareto_api_used = True
    except Exception:
        for weight in pareto_weight_grid(11):
            temp_params = params.copy()
            temp_params["carbon_weight"] = float(weight)
            res_temp = run_optimization(pv_forecast, load_forecast, price_buy, temp_params)
            if res_temp is None:
                continue
            daily_energy_cost = float((res_temp["grid_buy"] * price_buy).sum())
            daily_degradation = 0.05 * float((res_temp["charge"] + res_temp["discharge"]).sum())
            daily_demand = 30.0 * float(res_temp["peak_demand"])
            pareto_points.append({
                "weight": round(float(weight), 2),
                "cost": daily_energy_cost + daily_degradation + daily_demand,
                "carbon": float((res_temp["grid_buy"] * emission_factor_ts).sum()),
            })
        pareto_points.sort(key=lambda item: (item["cost"], item["carbon"]))
        best_carbon = float("inf")
        for point in pareto_points:
            if point["carbon"] < best_carbon - 1e-6:
                pareto_front.append(point)
                best_carbon = point["carbon"]
        baseline_energy_cost = float((baseline_grid_buy * price_buy).sum())
        baseline_demand = 30.0 * float(baseline_grid_buy.max())
        pareto_baseline = {
            "cost": baseline_energy_cost + baseline_demand,
            "carbon": float((baseline_grid_buy * emission_factor_ts).sum()),
        }

    if pareto_points:
        fig_pareto = go.Figure()
        fig_pareto.add_trace(go.Scatter(
            x=[point["cost"] for point in pareto_points],
            y=[point["carbon"] for point in pareto_points],
            mode="markers",
            name="权重扫描点",
            marker=dict(color="#bdbdbd", size=7),
            text=[f"权重 {point['weight']:.3f}" for point in pareto_points],
            hovertemplate="成本 %{x:.0f} 元<br>碳排 %{y:.1f} kg<br>%{text}<extra></extra>",
        ))
        fig_pareto.add_trace(go.Scatter(
            x=[point["cost"] for point in pareto_front],
            y=[point["carbon"] for point in pareto_front],
            mode="lines+markers",
            name="帕累托前沿",
            line=dict(color="#2e7d32", width=3),
            marker=dict(color="#2e7d32", size=9, symbol="diamond"),
            hovertemplate="成本 %{x:.0f} 元<br>碳排 %{y:.1f} kg<extra></extra>",
        ))
        if res is not None:
            current_cost = (float((res["grid_buy"] * price_buy).sum())
                            + 0.05 * float((res["charge"] + res["discharge"]).sum())
                            + 30.0 * float(res["peak_demand"]))
            current_carbon = float((res["grid_buy"] * emission_factor_ts).sum())
            fig_pareto.add_trace(go.Scatter(
                x=[current_cost], y=[current_carbon],
                mode="markers+text", name="当前方案",
                text=[f"当前权重 {carbon_weight:.2f}"], textposition="top center",
                marker=dict(color="#e53935", size=13, symbol="star"),
                hovertemplate="成本 %{x:.0f} 元<br>碳排 %{y:.1f} kg<extra></extra>",
            ))
        fig_pareto.add_trace(go.Scatter(
            x=[pareto_baseline["cost"]], y=[pareto_baseline["carbon"]],
            mode="markers+text", name="无储能基线",
            text=["无储能基线"], textposition="bottom right",
            marker=dict(color="#78909c", size=11, symbol="x"),
            hovertemplate="成本 %{x:.0f} 元<br>碳排 %{y:.1f} kg<extra></extra>",
        ))
        fig_pareto.update_layout(**{
            **layout_theme,
            "title": "经济—碳排权衡前沿（相对无储能基线）",
            "xaxis": dict(title="日运行成本（元/日）", showgrid=True, gridcolor='#f0f0f0', zeroline=False),
            "yaxis": dict(title="日碳排放（kgCO₂/日）", showgrid=True, gridcolor='#f0f0f0', zeroline=False),
            "height": 480,
            "margin": dict(t=60),
        })
        st.plotly_chart(fig_pareto, use_container_width=True)
        st.caption("沿前沿由左上向右下移动，表示用更高的运行成本换取更低的碳排放；红星为当前权重下的方案，灰叉为不配置储能的基线。")
    else:
        st.caption("当前数据下未得到有效扫描结果，请检查输入参数或后端状态。")

elif nav_selection == "📉 敏感性边界分析":
    st.markdown("**📉 电价波动敏感性分析**")
    st.info("系统测算当电价在 ±20% 范围波动时，项目经济性的边界与抗风险能力。")
    price_factors = [0.8, 0.9, 1.0, 1.1, 1.2]
    sensitivity_results = []
    sensitivity_api_used = False
    try:
        sensitivity_resp = requests.post(
            f"{API_BASE}/api/sensitivity",
            json={
                "pv": pv_forecast.tolist(),
                "load": load_forecast.tolist(),
                "price_buy": price_buy.tolist(),
                "emission_factor_ts": emission_factor_ts.tolist(),
                "params": {
                    "storage_kwh": float(storage_kwh),
                    "p_ch_max": float(p_ch_max),
                    "p_dis_max": float(p_dis_max),
                    "carbon_weight": float(carbon_weight),
                },
                "price_factors": price_factors,
            },
            timeout=90,
        )
        sensitivity_resp.raise_for_status()
        for item in sensitivity_resp.json()["results"]:
            if item["annual_saving"] is None:
                continue
            factor = item["factor"]
            sensitivity_results.append({
                "电价情景": f"{round((factor - 1) * 100)}%" if factor != 1.0 else "基准",
                "年电费节省 (万元)": item["annual_saving"] / 10000,
                "静态回收期 (年)": item["payback"]
            })
        sensitivity_api_used = True
    except Exception:
        for factor in price_factors:
            price_buy_sens = price_buy * factor
            baseline_cost_sens = (baseline_grid_buy * price_buy_sens).sum()
            res_sens = run_optimization(pv_forecast, load_forecast, price_buy_sens, params)
            if res_sens is not None:
                daily_cost = (res_sens["grid_buy"] * price_buy_sens).sum()
                annual_saving = max(0, (baseline_cost_sens - daily_cost)) * 365
                capex = params["storage_kwh"] * 1000
                net_cashflow = annual_saving - capex * 0.02
                payback = capex / net_cashflow if net_cashflow > 0 else 999
                sensitivity_results.append({
                    "电价情景": f"{round((factor - 1) * 100)}%" if factor != 1.0 else "基准",
                    "年电费节省 (万元)": annual_saving / 10000,
                    "静态回收期 (年)": payback
                })
    df_sens = pd.DataFrame(sensitivity_results)
    fig_sens = go.Figure()
    fig_sens.add_trace(
        go.Bar(x=df_sens["电价情景"], y=df_sens["年电费节省 (万元)"], name="年电费节省 (万元)", marker_color='#81c784',
               yaxis="y"))
    fig_sens.add_trace(
        go.Scatter(x=df_sens["电价情景"], y=df_sens["静态回收期 (年)"], name="回收期 (年)", mode='lines+markers+text',
                   text=[f"{x:.1f}年" for x in df_sens["静态回收期 (年)"]], textposition="top center",
                   marker_color='#ef5350', line=dict(width=3), yaxis="y2"))
    fig_sens.update_layout(**{
        **layout_theme,
        "title": "电价波动对经济性的敏感性分析",
        "yaxis": dict(title="年电费节省 (万元)", showgrid=True, gridcolor='#f0f0f0', zeroline=False),
        "yaxis2": dict(title="静态回收期 (年)", overlaying='y', side='right', showgrid=False),
        "height": 450,
        "margin": dict(t=60)
    })
    st.plotly_chart(fig_sens, use_container_width=True)

elif nav_selection == "📄 智能评估报告导出":
    st.markdown("**📄 生成智能评估报告**")
    st.write("基于当前系统参数，自动生成排版精美的专业报告。")
    # 报告里展示当前碳因子说明（分时时序）
    report_html = f"""
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            body {{ font-family: 'Microsoft YaHei', sans-serif; background-color: #ffffff; color: #333333; padding: 40px; line-height: 1.6; }}
            .header {{ border-top: 8px solid #2e7d32; padding-top: 20px; margin-bottom: 30px; }}
            h1 {{ color: #1b5e20; text-align: center; margin-top: 0; }}
            h3 {{ color: #2e7d32; border-bottom: 2px solid #c8e6c9; padding-bottom: 8px; margin-top: 30px; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
            th, td {{ border: 1px solid #e0e0e0; padding: 12px; text-align: left; }}
            th {{ background-color: #f1f8e9; color: #2e7d32; font-weight: bold; }}
            tr:nth-child(even) {{ background-color: #fafafa; }}
            .highlight {{ color: #2e7d32; font-weight: bold; font-size: 1.2em; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🌿 光储荷协同优化调度方案评估报告</h1>
            <p style="text-align: center; color: #757575; font-size: 14px;">—— 基于多目标优化与智能测算生成（分时碳排核算） ——</p>
        </div>
        <h3>01. 系统基础参数</h3>
        <table>
            <tr><th>光伏装机容量</th><td>{pv_capacity} kW</td><th>储能配置容量</th><td>{storage_kwh} kWh</td></tr>
            <tr><th>降碳权重设定</th><td>{carbon_weight}</td><th>碳核算方式</th><td>分时区域电网碳排放强度时序</td></tr>
            <tr><th>数据源</th><td>{'上传自定义时序CSV' if use_real_data else '内置样例时序数据'}</td><td></td><td></td></tr>
        </table>
        <h3>02. 节能减排核心指标 (年度)</h3>
        <table>
            <tr><th>光伏自用率</th><td class="highlight">{metrics['self_use_rate'] * 100:.1f}%</td></tr>
            <tr><th>年减少外购电量</th><td>{metrics['annual_grid_reduction']:.0f} kWh</td></tr>
            <tr><th>年 CO₂ 减排量</th><td class="highlight">{metrics['co2_reduction']:.1f} 吨</td></tr>
        </table>
        <h3>03. 经济效益指标 (年度)</h3>
        <table>
            <tr><th>年电费节约</th><td class="highlight">{metrics['annual_saving'] / 10000:.2f} 万元</td></tr>
            <tr><th>静态投资回收期</th><td>{metrics['payback']:.1f} 年</td></tr>
            <tr><th>内部收益率 (IRR)</th><td class="highlight">{irr_text}</td></tr>
            <tr><th>10年净现值 (NPV)</th><td>{metrics['npv'] / 10000:.2f} 万元</td></tr>
        </table>
        <p style="margin-top: 50px; text-align: center; color: #9e9e9e; font-size: 12px; border-top: 1px solid #eeeeee; padding-top: 20px;">
            Generated by Photovoltaic-Storage-Load Optimization Platform
        </p>
    </body>
    </html>
    """
    col_btn, col_tip = st.columns([1, 2])
    with col_btn:
        st.download_button(
            label="📥 下载评估报告",
            data=report_html.encode('utf-8'),
            file_name="optimization_report.html",
            mime="text/html",
            use_container_width=True
        )
    with col_tip:
        st.info("💡 下载后双击文件即可在浏览器中打开，按 `Ctrl+P` 可直接另存为 PDF。")
    st.markdown("<br><b>👀 报告在线预览</b>", unsafe_allow_html=True)
    components.html(report_html, height=500, scrolling=True)

elif nav_selection == "🤖 AI 智能助手":
    st.markdown("**🤖 AI 智能助手**")
    applied_notes = st.session_state.pop("param_apply_notes", None)
    if applied_notes:
        st.success("已应用：" + "；".join(applied_notes))
        applied_parser = st.session_state.pop("param_parser", "")
        if applied_parser:
            st.caption(f"来源：{applied_parser}")
    if ai_ready:
        model_name = ai_config.get("model") or "OpenAI 兼容模型"
        st.success(f"已配置大模型（{model_name}），可进行方案解读、智能问答与报告生成。")
        st.caption(f"接口：{ai_config.get('base_url')}。该状态只表示配置已填写，实际可用性以调用结果为准。")
        with st.expander("🔌 测试大模型连接", expanded=False):
            if st.button("发起测试调用", key="ai_test_btn"):
                with st.spinner("正在测试连接..."):
                    try:
                        reply = chat_completion(
                            [{"role": "user", "content": "只回复：连接正常"}],
                            ai_config, temperature=0, timeout=20,
                        )
                        st.success(f"连接正常：{reply[:80]}")
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"连接失败：{exc}")
    else:
        st.info("未检测到大模型配置：当前使用离线规则回答。云端接口请在左侧填入 API Key；"
                "本地 Ollama 只需把 Base URL 改为 http://localhost:11434/v1，Key 可留空。")

    current_params = {
        "storage_kwh": storage_kwh,
        "p_ch_max": p_ch_max,
        "p_dis_max": p_dis_max,
        "pv_capacity": pv_capacity,
        "pv_efficiency": pv_efficiency,
        "price_peak": price_peak,
        "price_flat": price_flat,
        "price_valley": price_valley,
        "carbon_weight": carbon_weight,
    }

    tab_explain, tab_tune, tab_chat, tab_report = st.tabs(
        ["🔎 方案解读", "🛠 自然语言调参", "💬 智能问答", "📄 诊断报告"]
    )

    with tab_explain:
        st.caption("把当前方案的成本、碳排放、逐时充放电与 SOC 交给大模型，用通俗语言解读调度逻辑。")
        if st.button("🧠 解读当前方案", type="primary", key="ai_explain_btn"):
            with st.spinner("AI 正在解读调度方案..."):
                reply = explain_schedule(ai_context, ai_config)
            st.session_state.ai_explain = reply
            st.session_state.ai_explain_actions, st.session_state.ai_explain_notes = extract_actions(
                reply, current_params
            )
            st.session_state.ai_explain_base = dict(current_params)

        if st.session_state.get("ai_explain"):
            st.markdown(st.session_state.ai_explain)

            explain_actions = st.session_state.get("ai_explain_actions") or {}
            explain_notes = st.session_state.get("ai_explain_notes") or []
            explain_base = st.session_state.get("ai_explain_base") or {}
            stale = bool(explain_base) and any(
                abs(float(current_params.get(name, 0)) - float(value)) > 1e-9
                for name, value in explain_base.items()
            )
            if stale:
                st.warning("当前参数已变化，这份解读已过期，请重新点击“解读当前方案”。")
            if explain_actions:
                with st.container(border=True):
                    st.markdown("**⚡ 一键应用解读建议**")
                    st.dataframe(_action_rows(explain_base, explain_actions),
                                 hide_index=True, use_container_width=True)
                    st.caption("应用后会按新参数重新优化。")
                    if st.button("应用并重算", key="ai_explain_apply_btn", type="primary",
                                 use_container_width=True, disabled=stale):
                        updates = dict(explain_actions)
                        notes = list(explain_notes)
                        if use_real_data:
                            dropped = [key for key in ("pv_capacity", "pv_efficiency") if key in updates]
                            for key in dropped:
                                updates.pop(key, None)
                            if dropped:
                                notes.append("当前使用上传数据，光伏装机/效率不可调，已忽略相关修改")
                        if updates:
                            st.session_state["pending_param_update"] = {
                                PARAM_KEY_MAP[name]: value for name, value in updates.items()
                            }
                            st.session_state["param_apply_notes"] = notes
                            st.session_state["param_parser"] = "AI 方案解读建议"
                            for key in ("ai_explain", "ai_explain_actions",
                                        "ai_explain_notes", "ai_explain_base"):
                                st.session_state.pop(key, None)
                            st.rerun()
                        else:
                            st.warning("解读建议中的参数在当前数据模式下不可调整。")
            else:
                st.caption("本次解读未包含可执行参数建议。")
            st.caption("AI 不会自动修改参数；点击“应用并重算”后才会生效。")

    with tab_tune:
        st.caption("输入调参指令后自动识别并修改左侧参数，无需二次确认。")
        with st.expander("支持调整哪些参数和说法？"):
            st.markdown(
                "- 储能容量：`储能降到 150 度`、`储能容量设为 200`\n"
                "- 充放电功率：`充电功率设为 80`、`放电功率降到 60`\n"
                "- 光伏装机：`光伏装机提高到 800kW`\n"
                "- 系统效率：`效率设为 95%`\n"
                "- 电价：`峰段电价设为 1.3`、`平段电价 0.8`、`谷段电价 0.2`\n"
                "- 峰谷价差：`峰谷价差拉大`、`峰谷价差收窄`、`峰谷价差拉小`\n"
                "- 降碳权重：`降碳权重设为 0.5`"
            )
            st.caption("配置可用的大模型时支持更自由的说法；离线规则只识别上面的固定表达。")

        with st.form("nl_tune_form"):
            command = st.text_input("调参指令", key="nl_param_command",
                                    placeholder="例如：储能降到 150 度，峰谷价差拉大")
            submitted = st.form_submit_button("应用并重算", type="primary")

        if submitted:
            if not command.strip():
                st.warning("请先输入调参指令。")
            else:
                updates, notes, parser = {}, [], "离线规则解析"
                llm_result = None
                if ai_ready:
                    with st.spinner("大模型正在解析并应用..."):
                        llm_result = parse_instruction_llm(command, current_params, ai_config)
                if llm_result:
                    updates, notes = llm_result
                    parser = "大模型解析"
                else:
                    updates, notes = parse_instruction(command, current_params)
                if use_real_data:
                    dropped = [key for key in ("pv_capacity", "pv_efficiency") if key in updates]
                    for key in dropped:
                        updates.pop(key, None)
                    if dropped:
                        notes.append("当前使用上传数据，光伏装机/效率不可调，已忽略相关修改")
                if not updates:
                    st.warning("没有识别到可调整的参数。可以试试：储能降到 150 度 / 峰谷价差拉大 / 降碳权重设为 0.5。")
                else:
                    st.session_state["pending_param_update"] = {
                        PARAM_KEY_MAP[name]: value for name, value in updates.items()
                    }
                    st.session_state["param_apply_notes"] = notes
                    st.session_state["param_parser"] = parser
                    st.rerun()

    with tab_chat:
        st.caption("AI 会结合当前参数、计算结果和内置知识库回答。")
        if "ai_messages" not in st.session_state:
            st.session_state.ai_messages = []
        for msg in st.session_state.ai_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        quick_questions = [
            "为什么我的 IRR 是这个水平？",
            "怎么提高光伏自用率？",
            "储能容量配多少更合适？",
            "这份方案的主要风险是什么？",
        ]
        quick_rows = [st.columns(2), st.columns(2)]
        quick_prompt = None
        for idx, question in enumerate(quick_questions):
            if quick_rows[idx // 2][idx % 2].button(question, key=f"ai_quick_{idx}",
                                                    use_container_width=True):
                quick_prompt = question

        with st.form("ai_chat_form", clear_on_submit=True):
            prompt = st.text_input("提问", key="ai_chat_prompt",
                                   placeholder="问问 AI，例如：储能容量改成 300kWh 收益会变好吗？")
            asked = st.form_submit_button("发送")
        final_prompt = (prompt if asked and prompt.strip() else None) or quick_prompt
        if final_prompt:
            st.session_state.ai_messages.append({"role": "user", "content": final_prompt})
            with st.chat_message("user"):
                st.markdown(final_prompt)
            with st.chat_message("assistant"):
                with st.spinner("AI 正在结合当前方案思考..."):
                    answer = answer_question(final_prompt, ai_context,
                                             st.session_state.ai_messages[:-1], ai_config)
                st.markdown(answer)
            st.session_state.ai_messages.append({"role": "assistant", "content": answer})
            st.session_state.ai_messages = st.session_state.ai_messages[-20:]

    with tab_report:
        st.caption("基于当前参数、日汇总与逐时时序自动生成 Markdown 诊断报告，可下载留档。")
        if st.button("✨ 生成 AI 诊断报告", type="primary", key="ai_report_btn"):
            with st.spinner("正在生成诊断报告..."):
                st.session_state.ai_report = generate_report(ai_context, ai_config)
            st.session_state.ai_actions, st.session_state.ai_action_notes = extract_actions(
                st.session_state.ai_report, current_params
            )

        if st.session_state.get("ai_report"):
            st.markdown(st.session_state.ai_report)

            report_actions = st.session_state.get("ai_actions") or {}
            report_notes = st.session_state.get("ai_action_notes") or []
            if report_actions:
                st.markdown("**⚡ 一键应用报告建议**")
                for note in report_notes:
                    st.caption(f"- {note}")
                if st.button("应用建议并重算", key="ai_apply_action_btn", use_container_width=True):
                    updates = dict(report_actions)
                    notes = list(report_notes)
                    if use_real_data:
                        dropped = [key for key in ("pv_capacity", "pv_efficiency") if key in updates]
                        for key in dropped:
                            updates.pop(key, None)
                        if dropped:
                            notes.append("当前使用上传数据，光伏装机/效率不可调，已忽略相关修改")
                    if updates:
                        st.session_state["pending_param_update"] = {
                            PARAM_KEY_MAP[key]: value for key, value in updates.items()
                        }
                        st.session_state["param_apply_notes"] = notes
                        st.session_state["param_parser"] = "AI 诊断报告建议"
                        st.rerun()
                    else:
                        st.warning("报告建议中的参数在当前数据模式下不可调整。")
            else:
                st.caption("本次报告未包含可执行参数建议，可按正文手动调整。")

            st.download_button(
                "📥 下载 AI 报告 (Markdown)",
                data=st.session_state.ai_report.encode("utf-8"),
                file_name="AI诊断报告.md",
                mime="text/markdown",
            )

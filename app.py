
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, acf, pacf
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.arima import AutoARIMA
from sktime.forecasting.trend import STLForecaster
from sktime.forecasting.exp_smoothing import ExponentialSmoothing
from sktime.forecasting.model_selection import temporal_train_test_split
from sktime.performance_metrics.forecasting import mean_absolute_percentage_error, mean_squared_error
from sklearn.metrics import r2_score
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera

st.set_page_config(page_title="시계열 분석 대시보드", layout="wide", page_icon="🍊")

# ── 컬러 팔레트 ──────────────────────────────────────────────
CLR_ACCENT        = "#F97316"   # Primary 오렌지: 버튼, 예측선, 이상치 마커
CLR_ACCENT_HOVER  = "#EA580C"
CLR_ACCENT_ACTIVE = "#C2410C"
CLR_ACCENT_LIGHT  = "#FDBA74"   # 사이드바 테두리 등 보조 하이라이트
CLR_BLUE          = "#1D4ED8"   # 원본 데이터 및 실제값 선
CLR_SLATE         = "#94A3B8"   # 무채색: 학습 데이터 선, Train/Test 구분선

st.markdown(f"""
    <style>
    div.stButton > button[kind="primary"] {{
        background-color: {CLR_ACCENT}; color: white; border: none; border-radius: 8px; font-weight: 600;
    }}
    div.stButton > button[kind="primary"]:hover {{ background-color: {CLR_ACCENT_HOVER}; }}
    div.stButton > button[kind="primary"]:active {{ background-color: {CLR_ACCENT_ACTIVE}; }}
    section[data-testid="stSidebar"] {{
        background-color: #FFF7ED;
        border-right: 2px solid {CLR_ACCENT_LIGHT};
    }}
    </style>""", unsafe_allow_html=True)

st.markdown(f"""
<div style="position: fixed; top: 60px; right: 20px; z-index: 999;
            background-color: #FFF7ED; border: 1px solid {CLR_ACCENT_LIGHT};
            border-radius: 8px; padding: 8px 14px; text-align: center;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
    <div style="font-size: 11px; color: #64748B;">Dashboard Developed by</div>
    <div style="font-size: 14px; font-weight: 700; color: {CLR_ACCENT};">C321028 박솔</div>
</div>
""", unsafe_allow_html=True)

# =======================================================================
# 헬퍼 함수
# =======================================================================

def to_period_index(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.index, pd.PeriodIndex):
        return df
    if not isinstance(df.index, pd.DatetimeIndex):
        return df
    freq = pd.infer_freq(df.index) or "M"
    if "MS" in freq or "ME" in freq or freq == "M":
        freq = "M"
    elif "AS" in freq or "YS" in freq or "A" in freq:
        freq = "A"
    elif "W" in freq:
        freq = "W"
    elif "D" in freq:
        freq = "D"
    df.index = df.index.to_period(freq)
    return df


def fill_missing(df: pd.DataFrame):
    n = int(df.isnull().sum().sum())
    if n > 0:
        df = df.interpolate(method="linear", limit_direction="both")
        if df.isnull().sum().sum() > 0:
            df = df.ffill().bfill()
    return df, n


def hampel_filter(series: pd.Series, sigma: float = 3.0, half_win: int = 10):
    stl_fit = STL(series.to_timestamp(), robust=True).fit()
    resid   = stl_fit.resid
    k, w    = 1.4826, 2 * half_win + 1
    med = resid.rolling(w, center=True).median()
    mad = resid.rolling(w, center=True).apply(
              lambda x: np.median(np.abs(x - np.median(x))))
    mask    = (resid < med - sigma * k * mad) | (resid > med + sigma * k * mad)
    cleaned = resid.copy()
    cleaned[mask] = med[mask]
    out = stl_fit.trend + stl_fit.seasonal + cleaned
    out.index = series.index
    return out, resid.index[mask]


def tracking_signal(y_true, y_pred) -> float:
    err = np.asarray(y_true) - np.asarray(y_pred)
    mad = np.mean(np.abs(err))
    return float(np.sum(err) / mad) if mad else 0.0


def infer_sp(freqstr: str) -> int:
    if not freqstr:
        return 1
    f = freqstr.upper()
    if "M" in f: return 12
    if "W" in f: return 52
    if "D" in f: return 7
    return 1


def make_forecast_fig(y_train, y_test, y_pred, model_name: str, ts: float):
    split_dt = y_test.to_timestamp().index[0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_train.to_timestamp().index, y=y_train.to_timestamp().values,
        name="학습 데이터", line=dict(color=CLR_SLATE, width=1.5), opacity=0.7))
    fig.add_trace(go.Scatter(
        x=y_test.to_timestamp().index, y=y_test.to_timestamp().values,
        name="실제값", line=dict(color=CLR_BLUE, width=2.0)))
    fig.add_trace(go.Scatter(
        x=y_pred.to_timestamp().index, y=y_pred.to_timestamp().values,
        name=f"{model_name} 예측", line=dict(color=CLR_ACCENT, width=2.0, dash="dash")))
    fig.add_shape(type="line", x0=split_dt, x1=split_dt, y0=0, y1=1,
                  xref="x", yref="paper",
                  line=dict(color=CLR_SLATE, dash="dot"))
    fig.add_annotation(x=split_dt, y=1, yref="paper",
                       text="Train | Test", showarrow=False,
                       yanchor="bottom", font=dict(color=CLR_SLATE))
    fig.update_layout(
        template="plotly_white",
        title=dict(text=f"{model_name}  ·  TS = {ts:.3f}", font=dict(size=15)),
        xaxis_title="기간", yaxis_title="값",
        legend=dict(orientation="h", y=1.08, x=0),
        height=380)
    return fig


def run_forecasting(y: pd.Series, fh_val: int, sp_val: int,
                    criterion: str = "MAPE", validation_mode: str = "Hold-out"):
    fh = np.arange(1, fh_val + 1)
    # 모델 순서: Naive → ETS → STLForecaster → AutoARIMA (단순→복잡 흐름)
    candidates_factory = {
        "Naive":         lambda: NaiveForecaster(strategy="last", sp=sp_val),
        "ETS":           lambda: ExponentialSmoothing(
                             trend="add", seasonal="add" if sp_val > 1 else None, sp=sp_val),
        "STLForecaster": lambda: STLForecaster(sp=sp_val),
        "AutoARIMA":     lambda: AutoARIMA(sp=sp_val, suppress_warnings=True),
    }
    y_train, y_test = temporal_train_test_split(y, test_size=fh_val)
    rows, figs = [], []

    for name, factory in candidates_factory.items():
        with st.spinner(f"[{name}] 학습 중…"):
            if validation_mode == "Hold-out":
                mdl = factory()
                mdl.fit(y_train)
                y_hat = mdl.predict(fh)
                mae  = float(np.mean(np.abs(y_test.values - y_hat.values)))
                mape = float(mean_absolute_percentage_error(y_test, y_hat))
                rmse = float(np.sqrt(mean_squared_error(y_test, y_hat)))
                r2   = float(r2_score(y_test, y_hat))
                ts   = tracking_signal(y_test.values.flatten(), y_hat.values.flatten())
                y_hat_plot = y_hat
            else:
                # Walk-Forward 검증 (최대 5 fold)
                n    = len(y)
                init = max(sp_val * 2, n - fh_val * 5)
                maes, mapes, rmses, r2s, tss = [], [], [], [], []
                for start in range(init, n - fh_val + 1, fh_val):
                    tr = (y.iloc[max(0, start - init):start]
                          if validation_mode == "Sliding Window (Rolling)"
                          else y.iloc[:start])
                    te = y.iloc[start:start + fh_val]
                    if len(te) == 0 or len(tr) < max(sp_val, 2):
                        continue
                    try:
                        mdl_cv = factory()
                        mdl_cv.fit(tr)
                        hat_cv = mdl_cv.predict(np.arange(1, len(te) + 1))
                        n_min  = min(len(te), len(hat_cv))
                        te_t, hat_t = te.iloc[:n_min], hat_cv.iloc[:n_min]
                        maes.append(np.mean(np.abs(te_t.values - hat_t.values)))
                        mapes.append(mean_absolute_percentage_error(te_t, hat_t))
                        rmses.append(np.sqrt(mean_squared_error(te_t, hat_t)))
                        r2s.append(r2_score(te_t, hat_t))
                        tss.append(tracking_signal(te_t.values.flatten(), hat_t.values.flatten()))
                    except Exception:
                        continue
                mae  = float(np.mean(maes))  if maes  else np.nan
                mape = float(np.mean(mapes)) if mapes else np.nan
                rmse = float(np.mean(rmses)) if rmses else np.nan
                r2   = float(np.mean(r2s))   if r2s   else np.nan
                ts   = float(np.mean(tss))   if tss   else np.nan
                # 시각화용: Hold-out split 기준 예측
                mdl = factory()
                mdl.fit(y_train)
                y_hat_plot = mdl.predict(fh)
        rows.append({"Model": name, "MAE": round(mae, 4), "MAPE": round(mape, 4),
                     "RMSE": round(rmse, 4), "R2": round(r2, 4), "TS": round(ts, 4)})
        figs.append(make_forecast_fig(y_train, y_test, y_hat_plot, name, ts))

    df_m = pd.DataFrame(rows)
    if criterion == "RMSE":
        best_idx = df_m["RMSE"].idxmin()
    elif criterion == "MAE":
        best_idx = df_m["MAE"].idxmin()
    elif criterion == "TS":
        best_idx = df_m["TS"].abs().idxmin()
    else:
        best_idx = df_m["MAPE"].idxmin()
    return df_m, df_m.loc[best_idx, "Model"], figs


# =======================================================================
# 사이드바
# =======================================================================

st.sidebar.title("🍊 분석 설정")
st.sidebar.divider()

st.sidebar.markdown("**🗂 데이터 파일**")
uploaded_file = st.sidebar.file_uploader(
    "CSV 업로드", type=["csv"], label_visibility="collapsed",
    help="첫 번째 열: 날짜 인덱스 / 두 번째 열: 분석 대상 수치 데이터로 구성된 CSV를 업로드하세요.")

st.sidebar.divider()
st.sidebar.markdown("**⚙️ 예측 파라미터**")

fh_input = st.sidebar.number_input(
    "예측 시평 (Forecast Horizon)", min_value=1, value=12, step=1,
    help="예측할 미래 기간 수입니다. (권장: 전체 데이터 길이의 10~20% 수준)")

detected_sp = st.session_state.get("detected_sp", 12)
sp_input = st.sidebar.number_input(
    "계절 주기 (Seasonal Period)", min_value=1, value=detected_sp, step=1,
    help="데이터의 주기를 설정합니다. (예: 월별=12, 주별=52, 일별=7)")

sigma_val = st.sidebar.slider(
    "이상치 임계값 (σ)", min_value=1.0, max_value=5.0, value=3.0, step=0.5,
    help="Hampel 필터 이상치 임계값입니다. (3σ가 통계적 표준입니다)")

criterion = st.sidebar.selectbox(
    "최적 모델 선정 기준", ["MAPE", "RMSE", "MAE", "TS"],
    help="모델 성능 평가 지표: MAPE(상대오차), RMSE(오차크기), TS(예측 편향성)")

st.sidebar.divider()
st.sidebar.markdown("**🔄 모델 검증 방식**")
validation_mode = st.sidebar.selectbox(
    "검증 방식", ["Hold-out", "Sliding Window (Rolling)", "Expanding Window"],
    help="단기 예측 평가의 신뢰도를 높이기 위해 Sliding 또는 Expanding Window 검증 방식을 권장합니다.")

# =======================================================================
# 메인 타이틀
# =======================================================================

st.title("📈 단변량 시계열 분석 대시보드")
st.markdown("시계열분석 프로젝트 1 _ 산업데이터공학과 23학번 박솔")
st.divider()

# =======================================================================
# 파일 로드 & 세션 초기화
# =======================================================================

if uploaded_file is not None:
    if st.session_state.get("file_name") != uploaded_file.name:
        df_raw   = pd.read_csv(uploaded_file, index_col=0, parse_dates=True)
        col_name = df_raw.columns[0]
        y_df     = to_period_index(pd.DataFrame(df_raw[col_name]))
        st.session_state.update({
            "file_name":          uploaded_file.name,
            "y_raw":              y_df[col_name],
            "y_current":          y_df[col_name],
            "target_col":         col_name,
            "detected_sp":        infer_sp(y_df.index.freqstr),
            "preprocessing_done": False,
            "adf_done":           False,
            "run_stl":            False,
            "run_comparison":     False,
        })

if uploaded_file is None:
    st.markdown(f"""
    <div style="text-align: center; padding: 60px 20px; background-color: #FFF7ED; border: 2px dashed {CLR_ACCENT_LIGHT}; border-radius: 12px; margin-top: 20px;">
        <h2 style="color: {CLR_ACCENT}; margin-bottom: 15px;">👋 시계열 분석 대시보드에 오신 것을 환영합니다!</h2>
        <p style="color: #64748B; font-size: 16px; line-height: 1.6;">
            왼쪽 사이드바에서 <b>단변량 시계열 CSV 파일</b>을 업로드하여 분석을 시작해 보세요.<br>
            자동화된 EDA 부터 전처리와 모델학습까지의 파이프라인이 즉시 실행됩니다!
        </p>
        <div style="font-size: 45px; margin-top: 20px;">📂 ➔ 📈 ➔ 🤖</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

if "y_current" not in st.session_state:
    st.stop()

y          = st.session_state["y_current"]
target_col = st.session_state["target_col"]

# =======================================================================
# SECTION 1 · 데이터 개요
# =======================================================================

with st.container(border=True):
    st.markdown("### 📋 1. 시계열 데이터 탐색 (EDA)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("총 관측 수",  f"{len(y):,} 개")
    m2.metric("샘플링 주기", y.index.freqstr or "N/A")
    m3.metric("시작 시점",   str(y.index[0]))
    m4.metric("종료 시점",   str(y.index[-1]))

    col_chart, col_stat = st.columns([3, 1])
    with col_chart:
        y_ts = st.session_state["y_raw"].to_timestamp()
        fig_raw = go.Figure(go.Scatter(
            x=y_ts.index, y=y_ts.values, name=target_col,
            line=dict(color=CLR_BLUE, width=2.0),
            fill="tozeroy", fillcolor="rgba(29,78,216,0.06)"))
        fig_raw.update_layout(
            template="plotly_white", title=f"원본 시계열: {target_col}",
            xaxis_title="기간", yaxis_title="값", height=300)
        st.plotly_chart(fig_raw, use_container_width=True)
    with col_stat:
        st.markdown("**기술 통계**")
        desc = y.describe()
        desc.index = ["개수", "평균", "표준편차", "최솟값", "1사분위", "중앙값", "3사분위", "최댓값"]
        st.dataframe(desc.to_frame("값").style.format("{:.2f}"),
                     use_container_width=True, height=290)

    # ── 원본 ACF / PACF 시각화 ──
    y_raw_vals = pd.Series(
        np.asarray(st.session_state["y_raw"]).reshape(-1)
    ).dropna().values
    n_raw      = len(y_raw_vals)
    max_lag_r  = min(20, n_raw // 2 - 1)
    if max_lag_r >= 1:
        try:
            ci_r      = 1.96 / np.sqrt(n_raw)
            acf_r     = acf(y_raw_vals,  nlags=max_lag_r, fft=True)[1:]
            pacf_r    = pacf(y_raw_vals, nlags=max_lag_r)[1:]
            lags_r    = list(range(1, max_lag_r + 1))
            fig_ap    = make_subplots(rows=1, cols=2,
                                      subplot_titles=["ACF (자기상관함수)", "PACF (편자기상관함수)"])
            for ap_col, (vals, clr) in enumerate([(acf_r, CLR_BLUE), (pacf_r, CLR_ACCENT)], start=1):
                fig_ap.add_trace(go.Bar(x=lags_r, y=vals, marker_color=clr,
                                        opacity=0.7, showlegend=False), row=1, col=ap_col)
                fig_ap.add_hline(y= ci_r, line_dash="dash", line_color=CLR_SLATE,
                                 line_width=1, row=1, col=ap_col)
                fig_ap.add_hline(y=-ci_r, line_dash="dash", line_color=CLR_SLATE,
                                 line_width=1, row=1, col=ap_col)
                fig_ap.add_hline(y=0, line_color="black", line_width=0.5, row=1, col=ap_col)
            fig_ap.update_layout(template="plotly_white", height=260,
                                  title="원본 시계열 ACF / PACF  (점선: 95% 신뢰구간)")
            st.plotly_chart(fig_ap, use_container_width=True)
        except Exception:
            st.warning("데이터가 부족하여 ACF/PACF 차트를 표시할 수 없습니다.")
    else:
        st.warning("데이터가 부족하여 ACF/PACF 차트를 표시할 수 없습니다.")

st.divider()

# =======================================================================
# SECTION 2 · 데이터 전처리
# =======================================================================

with st.container(border=True):
    st.markdown("### 🔧 2. 데이터 정제 및 전처리")

    if st.button("전처리 실행", type="primary",
                 help="① 선형 보간으로 결측치를 대체하고 ② Hampel 필터(STL 잔차 기반)로 이상치를 탐지·교체합니다. σ 값은 사이드바에서 조절하세요."):
        y_raw_df         = pd.DataFrame(st.session_state["y_raw"])
        y_filled_df, n_m = fill_missing(y_raw_df)
        y_filled         = y_filled_df[target_col]
        y_clean, out_idx = hampel_filter(y_filled, sigma=sigma_val)
        st.session_state.update({
            "n_missing":          n_m,
            "n_outlier":          len(out_idx),
            "y_filled":           y_filled,
            "outlier_idx":        out_idx,
            "y_current":          y_clean,
            "preprocessing_done": True,
            "adf_done":           False,
            "run_stl":            False,
            "run_comparison":     False,
        })
        st.rerun()

    if st.session_state.get("preprocessing_done"):
        n_m   = st.session_state["n_missing"]
        n_o   = st.session_state["n_outlier"]
        y_f   = st.session_state["y_filled"]
        y_c   = st.session_state["y_current"]
        o_idx = st.session_state["outlier_idx"]

        pm1, pm2, pm3 = st.columns(3)
        pm1.metric("결측치",      f"{n_m} 개",   delta="선형 보간 처리",      delta_color="off")
        pm2.metric("이상치",      f"{n_o} 개",   delta=f"σ={sigma_val} 기준", delta_color="off")
        pm3.metric("최종 데이터", f"{len(y_c)} 개", delta="전처리 완료",       delta_color="normal")

        t1, t2, t3 = st.tabs(["결측치 처리 결과", "이상치 탐지 결과", "최종 전처리 데이터"])

        with t1:
            fig_m = go.Figure(go.Scatter(
                x=y_f.to_timestamp().index, y=y_f.to_timestamp().values,
                line=dict(color=CLR_BLUE, width=2)))
            fig_m.update_layout(template="plotly_white", title="결측치 보간 후", height=280)
            st.plotly_chart(fig_m, use_container_width=True)

        with t2:
            y_f_ts = y_f.to_timestamp()
            fig_o  = go.Figure()
            fig_o.add_trace(go.Scatter(x=y_f_ts.index, y=y_f_ts.values,
                                       name="원본", line=dict(color=CLR_BLUE, width=1.5)))
            if len(o_idx) > 0:
                fig_o.add_trace(go.Scatter(
                    x=y_f_ts[o_idx].index, y=y_f_ts[o_idx].values,
                    mode="markers", name="이상치",
                    marker=dict(color=CLR_ACCENT, size=9, symbol="circle")))
            fig_o.update_layout(template="plotly_white", title="이상치 탐지 결과", height=280)
            st.plotly_chart(fig_o, use_container_width=True)

        with t3:
            fig_c = go.Figure(go.Scatter(
                x=y_c.to_timestamp().index, y=y_c.to_timestamp().values,
                name="전처리 완료", line=dict(color=CLR_ACCENT, width=2),
                fill="tozeroy", fillcolor="rgba(249,115,22,0.06)"))
            fig_c.update_layout(template="plotly_white", title="전처리 완료 데이터", height=280)
            st.plotly_chart(fig_c, use_container_width=True)

st.divider()

# =======================================================================
# SECTION 3 · ADF 정상성 검정
# =======================================================================

if not st.session_state.get("preprocessing_done"):
    st.info("전처리를 먼저 완료해 주세요.")
    st.stop()

with st.container(border=True):
    st.markdown("### 🔍 3. 시계열 정상성 진단")

    if st.button("ADF 검정 실행", type="primary", key="adf_btn",
                 help="단위근 검정(ADF). 귀무가설(비정상성) 기각(p<0.05) 시 정상 시계열로 판정합니다."):
        adf_out = adfuller(st.session_state["y_current"])
        st.session_state.update({"adf_result": adf_out, "adf_done": True})
        st.rerun()

    if st.session_state.get("adf_done"):
        adf_out = st.session_state["adf_result"]
        p_val   = adf_out[1]

        col_tbl, col_verdict = st.columns([1, 1])

        with col_tbl:
            adf_ser = pd.Series({
                "Test Statistic":       adf_out[0],
                "p-value":              p_val,
                "Lags Used":            adf_out[2],
                "Observations Used":    adf_out[3],
                "Critical Value (1%)":  adf_out[4]["1%"],
                "Critical Value (5%)":  adf_out[4]["5%"],
                "Critical Value (10%)": adf_out[4]["10%"],
            }, name="값")
            st.dataframe(adf_ser.to_frame().style.format("{:.4f}"),
                         use_container_width=True)

        with col_verdict:
            if p_val < 0.05:
                st.markdown(f"""
                <div style="padding: 18px; border-radius: 8px; background-color: #F0FDF4; border-left: 5px solid #22C55E; margin-bottom: 15px;">
                    <h4 style="margin: 0 0 8px 0; color: #166534;">✅ 정상 시계열 (Stationary)</h4>
                    <span style="font-size: 14px; color: #15803D; line-height: 1.5;">
                        <b>p-value < 0.05</b>: 단위근이 존재하지 않아 데이터가 안정적입니다.<br>바로 다음 단계(모델 비교)를 진행하셔도 좋습니다.
                    </span>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="padding: 18px; border-radius: 8px; background-color: #FFF7ED; border-left: 5px solid {CLR_ACCENT}; margin-bottom: 15px;">
                    <h4 style="margin: 0 0 8px 0; color: {CLR_ACCENT_ACTIVE};">⚠️ 비정상 시계열 (Non-Stationary)</h4>
                    <span style="font-size: 14px; color: #9A3412; line-height: 1.5;">
                        <b>p-value ≥ 0.05</b>: 데이터에 추세나 계절성 성분이 감지되었습니다.<br>하단의 <b>STL 분해 실행</b> 버튼을 눌러 패턴을 먼저 파악하세요.
                    </span>
                </div>
                """, unsafe_allow_html=True)
                if st.button("STL 분해 실행", type="primary", key="stl_btn",
                             help="단위근 검정(ADF). 귀무가설(비정상성) 기각(p<0.05) 시 정상 시계열로 판정합니다."):
                    st.session_state["run_stl"] = True
                    st.rerun()

st.divider()

# =======================================================================
# SECTION 4 · STL 분해 (비정상 시계열 한정)
# =======================================================================

if st.session_state.get("run_stl"):
    with st.container(border=True):
        st.markdown("### 📊 4. 시계열 패턴 분해 (STL)")

        y_decomp = st.session_state["y_current"].to_timestamp()
        stl_fit  = STL(y_decomp, robust=True).fit()

        var_r = np.var(stl_fit.resid)
        f_t   = max(0.0, 1 - var_r / np.var(stl_fit.trend    + stl_fit.resid))
        f_s   = max(0.0, 1 - var_r / np.var(stl_fit.seasonal + stl_fit.resid))

        fig_stl = make_subplots(
            rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06,
            subplot_titles=["Observed (원본)", "Trend (추세)",
                            "Seasonal (계절성)", "Residual (잔차)"])
        fig_stl.add_trace(go.Scatter(
            x=stl_fit.observed.index, y=stl_fit.observed.values,
            line=dict(color=CLR_BLUE, width=2), name="Observed"), row=1, col=1)
        fig_stl.add_trace(go.Scatter(
            x=stl_fit.trend.index, y=stl_fit.trend.values,
            line=dict(color=CLR_ACCENT, width=2), name="Trend"), row=2, col=1)
        fig_stl.add_trace(go.Scatter(
            x=stl_fit.seasonal.index, y=stl_fit.seasonal.values,
            line=dict(color="#16A34A", width=2), name="Seasonal"), row=3, col=1)
        fig_stl.add_trace(go.Scatter(
            x=stl_fit.resid.index, y=stl_fit.resid.values,
            mode="markers", marker=dict(color=CLR_SLATE, size=4), name="Residual"), row=4, col=1)
        fig_stl.add_hline(y=0, line_dash="dash", line_color="black", row=4, col=1)
        fig_stl.update_layout(template="plotly_white", height=780,
                               showlegend=False, title="STL 분해 결과")
        st.plotly_chart(fig_stl, use_container_width=True)

        sc1, sc2 = st.columns(2)
        sc1.metric("추세 강도 (F_t)", f"{f_t:.3f}",
                   help="F_t = max(0, 1 − Var(R) / Var(T+R)). 1에 가까울수록 추세 성분이 지배적입니다.")
        sc2.metric("계절성 강도 (F_s)", f"{f_s:.3f}",
                   help="F_s = max(0, 1 − Var(R) / Var(S+R)). 1에 가까울수록 계절성 성분이 지배적입니다.")

        st.info("💡 STL 성분 해석 가이드: Trend(장기적 방향성), Seasonal(주기적 반복 패턴), Residual(무작위 노이즈)")

        auto_title = "추세(Trend) 중심" if f_t >= f_s else "계절성(Seasonal) 중심"
        basis = (f"F_t({f_t:.3f}) ≥ F_s({f_s:.3f})" if f_t >= f_s
                 else f"F_s({f_s:.3f}) > F_t({f_t:.3f})")
        tip = ("STLForecaster · AutoARIMA 권장" if f_t >= f_s
               else "STLForecaster · NaiveForecaster 권장")

        mode = st.radio("분석 초점 선택 방식", ["🤖 시스템 추천", "✋ 수동 선택"],
                        horizontal=True,
                        help="F값 기반 자동 추천 또는 도메인 지식 기반 수동 선택.")
        if mode == "🤖 시스템 추천":
            st.success(f"**시스템 추천: {auto_title}** ({basis}) — {tip}")
        else:
            pick = st.radio("초점 직접 선택",
                            ["추세(Trend) 중심", "계절성(Seasonal) 중심"],
                            horizontal=True, key="manual_focus")
            tip2 = ("STLForecaster · AutoARIMA 권장" if "추세" in pick
                    else "STLForecaster · NaiveForecaster 권장")
            st.info(f"**수동 선택: {pick}** — {tip2}")

    st.divider()

# =======================================================================
# SECTION 5 · 모델별 예측 비교
# =======================================================================

is_adf     = st.session_state.get("adf_done", False)
p_ready    = st.session_state["adf_result"][1] if is_adf else 1.0
show_model = is_adf and (p_ready < 0.05 or st.session_state.get("run_stl"))

if not show_model:
    st.stop()

with st.container(border=True):
    st.markdown("### ⚖️ 5. 예측 모델 성능 비교")
    st.caption(f"예측 시평 **{int(fh_input)}** 기간 | 계절 주기 **{int(sp_input)}** | 선정 기준 **{criterion}** | 검증 방식 **{validation_mode}**")

    if st.button("모델 학습 및 비교 실행", type="primary", key="compare_btn",
                 help="Naive → ETS → STLForecaster → AutoARIMA 순서로 학습하고 선택한 기준으로 최적 모델을 자동 선정합니다."):
        df_m, best, charts = run_forecasting(
            st.session_state["y_current"], int(fh_input), int(sp_input),
            criterion, validation_mode)
        st.session_state.update({
            "comparison_results": {"metrics": df_m, "best": best,
                                   "charts": charts, "criterion": criterion,
                                   "validation_mode": validation_mode},
            "run_comparison": True,
        })
        st.rerun()

if st.session_state.get("run_comparison") and "comparison_results" in st.session_state:
    cr       = st.session_state["comparison_results"]
    df_m     = cr["metrics"]
    best     = cr["best"]
    used     = cr["criterion"]
    val_used = cr.get("validation_mode", "Hold-out")

    st.success(f"**{used}** 기준 최적 모델: **{best}**  ({val_used})")

    def _primary_metric_html(row, crit):
        if crit == "RMSE":
            return f"{row['RMSE']:.3f}", "RMSE"
        if crit == "MAE" and "MAE" in row:
            return f"{row['MAE']:.3f}", "MAE"
        if crit == "TS":
            return f"{row['TS']:.3f}", "TS"
        return f"{row['MAPE']:.2%}", "MAPE"

    cols = st.columns(len(df_m))
    for col_el, (_, row) in zip(cols, df_m.iterrows()):
        is_best = row["Model"] == best
        border  = f"2px solid {CLR_ACCENT}" if is_best else "1px solid #E2E8F0"
        badge   = "  ⭐" if is_best else ""
        val_str, metric_label = _primary_metric_html(row, used)
        mae_line = f"MAE {row['MAE']:.3f} · " if "MAE" in row else ""
        col_el.markdown(f"""
<div style="border:{border}; border-radius:10px; padding:0.8rem; text-align:center;">
  <div style="font-size:0.85rem; color:#64748B; margin-bottom:4px">{row['Model']}{badge}</div>
  <div style="font-size:1.5rem; font-weight:700; color:{CLR_ACCENT if is_best else '#1E293B'}">{val_str}</div>
  <div style="font-size:0.75rem; color:#94A3B8; margin-bottom:4px">{metric_label}</div>
  <div style="font-size:0.85rem">{mae_line}MAPE {row['MAPE']:.2%}</div>
  <div style="font-size:0.85rem">RMSE {row['RMSE']:.3f} · R² {row['R2']:.3f}</div>
</div>""", unsafe_allow_html=True)

    st.markdown("###")

    st.subheader("📋 평가 지표 요약")
    # 배경색 하이라이팅 제거, 최적 모델에 ⭐ 표시
    df_display = df_m.copy()
    df_display["Model"] = df_display["Model"].apply(
        lambda m: f"⭐ {m}" if m == best else m)
    st.dataframe(df_display, use_container_width=True, hide_index=True)

    # 한 줄 인사이트 코멘트
    best_row = df_m[df_m["Model"] == best].iloc[0]
    if used == "MAPE":
        insight_val = f"MAPE {best_row['MAPE']:.2%}"
    elif used == "RMSE":
        insight_val = f"RMSE {best_row['RMSE']:.4f}"
    elif used == "MAE" and "MAE" in best_row:
        insight_val = f"MAE {best_row['MAE']:.4f}"
    else:
        insight_val = f"TS {best_row['TS']:.4f}"
    st.info(f"⭐ 분석 결과, **{best}** 모델이 {used} 기준 {insight_val}로 가장 우수한 예측 성능을 보였습니다.")

    st.subheader("📉 모델별 예측 차트")
    for fig in cr["charts"]:
        st.plotly_chart(fig, use_container_width=True)

st.divider()

# =======================================================================
# SECTION 6 · 잔차 검증
# =======================================================================

if not st.session_state.get("run_comparison"):
    st.stop()

with st.container(border=True):
    st.markdown("### 🧪 6. 최종 모델 잔차 검증")

    if st.button("잔차 검정 실행", type="primary", key="resid_btn",
                 help="최적 모델 잔차에 대해 자기상관(Ljung-Box), 이분산성(ARCH), 정규성(Jarque-Bera)을 진단합니다."):
        with st.spinner("잔차 분석 중…"):
            best_name = st.session_state["comparison_results"]["best"]
            y_cur     = st.session_state["y_current"]
            sp        = int(sp_input)

            mdl_map = {
                "Naive":         NaiveForecaster(strategy="last", sp=sp),
                "AutoARIMA":     AutoARIMA(sp=sp, suppress_warnings=True),
                "STLForecaster": STLForecaster(sp=sp),
                "ETS":           ExponentialSmoothing(
                                     trend="add",
                                     seasonal="add" if sp > 1 else None,
                                     sp=sp),
            }
            mdl = mdl_map[best_name]
            mdl.fit(y_cur)
            resid = (y_cur - mdl.predict(fh=y_cur.index)).dropna()

            tests = []
            # ① 백색잡음 검정 (Ljung-Box)
            lb_p = acorr_ljungbox(resid, lags=[1]).iloc[0, 1]
            tests.append({
                "검정 항목":        "① 백색잡음 (Ljung-Box)",
                "통계량 / p-value": f"p = {lb_p:.4f}",
                "해석": ("잔차에 자기상관 없음 ⭕  — 모델이 패턴을 충분히 학습함"
                         if lb_p > 0.05 else
                         "잔차에 자기상관 존재 ❌  — 모델이 설명하지 못한 패턴 잔존"),
            })
            # ② 이분산성 검정 (ARCH)
            try:
                arch_p = het_arch(resid)[1]
                tests.append({
                    "검정 항목":        "② 이분산성 (ARCH)",
                    "통계량 / p-value": f"p = {arch_p:.4f}",
                    "해석": ("분산 일정 (등분산) ⭕  — 잔차 변동폭이 안정적"
                             if arch_p > 0.05 else
                             "분산 불일정 (이분산) ❌  — 시간에 따라 변동폭 변화"),
                })
            except Exception:
                tests.append({
                    "검정 항목":        "② 이분산성 (ARCH)",
                    "통계량 / p-value": "–",
                    "해석": "⚠️ 측정 불가 — 데이터 부족",
                })
            # ③ 잔차 자기상관성 (ACF/PACF) — 아래 차트 참조
            tests.append({
                "검정 항목":        "③ 자기상관성 (ACF/PACF)",
                "통계량 / p-value": "시각화 참고",
                "해석": "아래 차트에서 막대가 95% 신뢰구간(점선) 내에 있으면 자기상관 없음 ⭕",
            })
            # ④ 정규성 검정 (Jarque-Bera) — 왜도·첨도 포함
            jb_stat, jb_p, jb_skew, jb_kurt = jarque_bera(resid)
            tests.append({
                "검정 항목":        "④ 정규성 (Jarque-Bera)",
                "통계량 / p-value": f"p = {jb_p:.4f}",
                "해석": (f"정규분포 근사 ⭕  (왜도 {jb_skew:.3f}, 첨도 {jb_kurt:.3f})"
                         if jb_p > 0.05 else
                         f"비정규분포 ❌  (왜도 {jb_skew:.3f}, 첨도 {jb_kurt:.3f})"),
            })

            st.session_state.update({
                "residual_df":     pd.DataFrame(tests),
                "residual_series": resid.values,
                "run_residual":    True,
            })
            st.rerun()

    if st.session_state.get("run_residual"):
        best_name = st.session_state["comparison_results"]["best"]
        st.markdown(f"#### `{best_name}` 모델 잔차 검정 결과")
        df_res = st.session_state["residual_df"]

        st.dataframe(df_res, use_container_width=True, hide_index=True)

        # ── ACF / PACF 시각화 ──
        resid_vals = st.session_state["residual_series"]
        n_obs      = len(resid_vals)
        max_lags   = min(20, n_obs // 2 - 1)
        ci         = 1.96 / np.sqrt(n_obs)

        acf_vals  = acf(resid_vals,  nlags=max_lags, fft=True)[1:]
        pacf_vals = pacf(resid_vals, nlags=max_lags)[1:]
        lags      = list(range(1, max_lags + 1))

        fig_cp = make_subplots(rows=1, cols=2,
                               subplot_titles=["ACF (자기상관함수)", "PACF (편자기상관함수)"])

        for col_idx, (vals, color) in enumerate(
                [(acf_vals, CLR_BLUE), (pacf_vals, CLR_ACCENT)], start=1):
            fig_cp.add_trace(
                go.Bar(x=lags, y=vals, marker_color=color, opacity=0.75,
                       showlegend=False),
                row=1, col=col_idx)
            fig_cp.add_hline(y= ci, line_dash="dash", line_color=CLR_SLATE,
                             line_width=1, row=1, col=col_idx)
            fig_cp.add_hline(y=-ci, line_dash="dash", line_color=CLR_SLATE,
                             line_width=1, row=1, col=col_idx)
            fig_cp.add_hline(y=0, line_color="black", line_width=0.5,
                             row=1, col=col_idx)

        fig_cp.update_layout(template="plotly_white", height=320,
                             title="잔차 ACF / PACF  (점선: 95% 신뢰구간)")
        st.plotly_chart(fig_cp, use_container_width=True)

        st.info("💡 ACF/PACF 진단 가이드: 시차(Lag)에 따른 막대가 95% 신뢰구간(점선) 안에 모두 위치해야 잔차에 자기상관이 없는 백색잡음으로 판정합니다.")

st.divider()

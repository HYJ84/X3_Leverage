"""
7종 티커(1배 · 3배 레버리지) 차트 분석기 & 일일 공포·탐욕 지수
- 기준 시점: 2026-12-02
- 기술 스택: Python 3.12, Streamlit, Plotly, yfinance, pandas
- 실행 방법: python -m streamlit run app.py --server.headless true
"""

from __future__ import annotations

from datetime import datetime, timedelta
import html
import os
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import certifi
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st


def _ensure_ascii_ca_bundle() -> None:
    """Windows에서 libcurl(curl_cffi)이 한글 경로의 cacert.pem을 읽지 못하는 오류(curl 77)를 방지합니다."""
    for var in ("SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE"):
        existing = os.environ.get(var)
        if existing and os.path.exists(existing) and existing.isascii():
            return

    src = certifi.where()
    if src.isascii():
        return

    temp_dir = tempfile.gettempdir()
    if not temp_dir.isascii():
        temp_dir = (
            os.environ.get("PUBLIC")
            or os.environ.get("ProgramData")
            or "C:\\Windows\\Temp"
        )
    dst = os.path.join(temp_dir, "certifi_cacert.pem")
    if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
        shutil.copy2(src, dst)

    os.environ["CURL_CA_BUNDLE"] = dst
    os.environ["REQUESTS_CA_BUNDLE"] = dst
    os.environ["SSL_CERT_FILE"] = dst


_ensure_ascii_ca_bundle()

from curl_cffi import requests as curl_requests
import yfinance as yf


# =============================================================================
# 1. 종목 매핑 · 기간 · 고정 다크 팔레트 상수 정의
# =============================================================================
TICKER_UNIVERSE: Dict[str, Dict[str, str]] = {
    "금광": {"base": "GDX", "lev": "GDXU"},
    "기술": {"base": "XLK", "lev": "TECL"},
    "반도체": {"base": "SOXX", "lev": "SOXL"},
    "항공우주·방산": {"base": "ITA", "lev": "DFEN"},
    "금융": {"base": "XLF", "lev": "FAS"},
    "주택건설": {"base": "ITB", "lev": "NAIL"},
    "바이오텍": {"base": "XBI", "lev": "LABU"},
}

CHART_YEARS = 30
CHART_DAYS = 365 * CHART_YEARS

INTERVAL_MAP: Dict[str, str] = {
    "일봉": "1d",
    "주봉": "1wk",
    "월봉": "1mo",
    "년봉": "1y",
}

MA_UNIT_LABELS: Dict[str, str] = {"1d": "일선", "1wk": "주선", "1mo": "월선", "1y": "년선"}

MA_COLORS: List[str] = ["#E06C75", "#F97316", "#EAB308", "#4ADE80", "#3B82F6"]

DARK_PALETTE: Dict[str, str] = {
    "mode": "dark",
    "bg": "#101012",
    "surface": "#17171C",
    "surface_alt": "#1E1F26",
    "border": "#2B2D38",
    "text": "#F3F4F6",
    "subtext": "#D1D5DB",
    "muted": "#9CA3AF",
    "grid": "rgba(255, 255, 255, 0.07)",
    "accent": "#3B82F6",
    "accent_soft": "rgba(59, 130, 246, 0.16)",
    "hover_bg": "#1F2128",
    "hover_border": "#3A3E4C",
    "rsi_line": "#C084FC",
    "rsi_band": "rgba(192, 132, 252, 0.07)",
    "kr_up": "#F04452",
    "kr_down": "#3182F6",
    "us_up": "#00C073",
    "us_down": "#F04452",
}

CNN_FG_URL = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"

FG_SUB_INDICATORS: List[Tuple[str, str]] = [
    ("market_momentum_sp500", "시장 모멘텀 (S&P 500)"),
    ("stock_price_strength", "주가 강도 (52주 신고가/저가)"),
    ("stock_price_breadth", "주가 폭 (거래량 확산)"),
    ("put_call_options", "풋/콜 옵션 비율"),
    ("market_volatility_vix", "시장 변동성 (VIX)"),
    ("junk_bond_demand", "정크본드 수요"),
    ("safe_haven_demand", "안전자산 수요"),
]


# =============================================================================
# 2. 데이터 수집 및 yfinance MultiIndex 방어 정규화 함수
# =============================================================================
def normalize_yfinance_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    최신 yfinance(0.2.51+ / 1.x)가 단일 티커 조회 시에도 MultiIndex 컬럼
    예: ('Close', 'GDX') 형태로 반환하는 이슈를 안전하게 단일 컬럼으로 평탄화합니다.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    cleaned = df.copy()

    if isinstance(cleaned.columns, pd.MultiIndex):
        price_fields = {"Open", "High", "Low", "Close", "Volume", "Adj Close"}
        level0_values = set(map(str, cleaned.columns.get_level_values(0)))
        level1_values = set(map(str, cleaned.columns.get_level_values(1)))

        if level0_values & price_fields:
            cleaned.columns = cleaned.columns.get_level_values(0)
        elif level1_values & price_fields:
            cleaned.columns = cleaned.columns.get_level_values(1)
        else:
            cleaned.columns = cleaned.columns.get_level_values(0)

    cleaned = cleaned.loc[:, ~cleaned.columns.duplicated()].copy()

    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in cleaned.columns for col in required_cols):
        return pd.DataFrame()

    cleaned.index = pd.to_datetime(cleaned.index)
    if getattr(cleaned.index, "tz", None) is not None:
        cleaned.index = cleaned.index.tz_localize(None)

    cleaned = cleaned[required_cols].dropna(subset=["Open", "High", "Low", "Close"])
    cleaned = cleaned.sort_index()
    return cleaned


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ohlcv(
    ticker: str,
    display_days: int,
    interval: str,
    max_ma_period: int = 120,
) -> Tuple[pd.DataFrame, pd.Timestamp]:
    """
    이동평균선과 RSI가 차트 첫날부터 끊기지 않도록 여유 기간(버퍼)을 더해
    Yahoo Finance에서 주가 데이터를 받아온 뒤, 실제 표시 시작일을 함께 반환합니다.
    """
    end_dt = datetime.now()
    display_start_dt = end_dt - timedelta(days=display_days)

    if interval == "1d":
        buffer_days = max(int(max_ma_period * 1.7) + 45, 220)
    elif interval == "1wk":
        buffer_days = max(max_ma_period * 7 + 60, 420)
    else:
        buffer_days = 365 * 2

    # yfinance는 년봉을 지원하지 않으므로 월봉을 받아 연 단위로 합칩니다.
    download_interval = "1mo" if interval == "1y" else interval

    fetch_start_dt = display_start_dt - timedelta(days=buffer_days)

    try:
        raw_df = yf.download(
            tickers=ticker,
            start=fetch_start_dt.strftime("%Y-%m-%d"),
            end=(end_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
            interval=download_interval,
            auto_adjust=True,
            progress=False,
            multi_level_index=False,
        )
    except TypeError:
        raw_df = yf.download(
            tickers=ticker,
            start=fetch_start_dt.strftime("%Y-%m-%d"),
            end=(end_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
            interval=download_interval,
            auto_adjust=True,
            progress=False,
        )

    clean_df = normalize_yfinance_df(raw_df)
    if interval == "1y" and not clean_df.empty:
        clean_df = (
            clean_df.resample("YE")
            .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
            .dropna(subset=["Open", "High", "Low", "Close"])
        )
        clean_df.index = clean_df.index.to_period("Y").to_timestamp()
    return clean_df, pd.Timestamp(display_start_dt)


# =============================================================================
# 3. 공포·탐욕 지수 수집, 파싱, 대체 계산 함수
# =============================================================================
def translate_fg_rating(rating_en: str, score: Optional[float] = None) -> Tuple[str, str]:
    """공포·탐욕 등급(영문 또는 점수)을 한글 등급명과 색상 hex로 변환합니다."""
    normalized = (rating_en or "").strip().lower().replace("_", " ")
    mapping = {
        "extreme fear": ("극단적 공포", "#EF4444"),
        "fear": ("공포", "#F97316"),
        "neutral": ("중립", "#9CA3AF"),
        "greed": ("탐욕", "#22C55E"),
        "extreme greed": ("극단적 탐욕", "#10B981"),
    }
    if normalized in mapping:
        return mapping[normalized]

    if score is not None and not pd.isna(score):
        if score < 25:
            return "극단적 공포", "#EF4444"
        if score < 45:
            return "공포", "#F97316"
        if score <= 55:
            return "중립", "#9CA3AF"
        if score < 75:
            return "탐욕", "#22C55E"
        return "극단적 탐욕", "#10B981"

    return "-", "#9CA3AF"


def _parse_fg_timestamp(raw_ts: Any) -> str:
    """CNN 타임스탬프(ISO 문자열 또는 밀리초 epoch)를 YYYY-MM-DD 문자열로 변환합니다."""
    if raw_ts is None or raw_ts == "":
        return datetime.now().strftime("%Y-%m-%d")
    try:
        if isinstance(raw_ts, (int, float)):
            unit = "ms" if float(raw_ts) > 1e11 else "s"
            return pd.to_datetime(raw_ts, unit=unit).strftime("%Y-%m-%d")
        return pd.to_datetime(str(raw_ts)).strftime("%Y-%m-%d")
    except Exception:
        return datetime.now().strftime("%Y-%m-%d")


def _to_float_or_none(val: Any) -> Optional[float]:
    try:
        if val is None or pd.isna(val):
            return None
        return float(val)
    except Exception:
        return None


def parse_cnn_fear_greed_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """CNN Fear & Greed JSON 응답을 앱에서 쓰기 쉬운 딕셔너리로 정규화합니다."""
    fg = payload.get("fear_and_greed") or {}
    score = _to_float_or_none(fg.get("score"))
    if score is None:
        raise ValueError("CNN payload missing fear_and_greed.score")

    rating_ko, color = translate_fg_rating(str(fg.get("rating", "")), score)
    updated_at = _parse_fg_timestamp(fg.get("timestamp"))

    indicators: List[Dict[str, Any]] = []
    for key, label_ko in FG_SUB_INDICATORS:
        section = payload.get(key)
        if not isinstance(section, dict):
            continue
        sub_score = _to_float_or_none(section.get("score"))
        sub_rating_ko, sub_color = translate_fg_rating(
            str(section.get("rating", "")), sub_score
        )
        raw_value: Optional[float] = None
        series_data = section.get("data")
        if isinstance(series_data, list) and series_data:
            last_pt = series_data[-1]
            if isinstance(last_pt, dict):
                raw_value = _to_float_or_none(last_pt.get("y"))

        indicators.append(
            {
                "key": key,
                "name": label_ko,
                "score": sub_score,
                "rating_ko": sub_rating_ko,
                "color": sub_color,
                "value": raw_value,
            }
        )

    hist_rows: List[Tuple[pd.Timestamp, float]] = []
    hist_data = (payload.get("fear_and_greed_historical") or {}).get("data") or []
    for pt in hist_data:
        if not isinstance(pt, dict):
            continue
        x_val = _to_float_or_none(pt.get("x"))
        y_val = _to_float_or_none(pt.get("y"))
        if x_val is None or y_val is None:
            continue
        unit = "ms" if x_val > 1e11 else "s"
        hist_rows.append((pd.to_datetime(x_val, unit=unit), y_val))

    if hist_rows:
        history_df = pd.DataFrame(hist_rows, columns=["date", "score"]).set_index("date").sort_index()
    else:
        history_df = pd.DataFrame(columns=["score"])

    return {
        "score": score,
        "rating_ko": rating_ko,
        "color": color,
        "updated_at": updated_at,
        "previous_close": _to_float_or_none(fg.get("previous_close")),
        "previous_1_week": _to_float_or_none(fg.get("previous_1_week")),
        "previous_1_month": _to_float_or_none(fg.get("previous_1_month")),
        "previous_1_year": _to_float_or_none(fg.get("previous_1_year")),
        "indicators": indicators,
        "history": history_df,
        "source": "CNN",
    }


def _compute_fallback_fear_greed() -> Dict[str, Any]:
    """CNN 접근이 불가할 때 Yahoo Finance 대표 시장 지표를 조합해 0~100 심리지수를 계산합니다."""
    end_dt = datetime.now()
    start_str = (end_dt - timedelta(days=260)).strftime("%Y-%m-%d")
    end_str = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")

    def _dl_close(symbol: str) -> pd.Series:
        try:
            df = yf.download(
                tickers=symbol,
                start=start_str,
                end=end_str,
                interval="1d",
                auto_adjust=True,
                progress=False,
                multi_level_index=False,
            )
        except TypeError:
            df = yf.download(
                tickers=symbol,
                start=start_str,
                end=end_str,
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
        clean = normalize_yfinance_df(df)
        return clean["Close"] if not clean.empty else pd.Series(dtype=float)

    spx = _dl_close("^GSPC")
    vix = _dl_close("^VIX")
    hyg = _dl_close("HYG")
    ief = _dl_close("IEF")
    spy = _dl_close("SPY")
    tlt = _dl_close("TLT")

    sub_scores: List[float] = []
    indicators: List[Dict[str, Any]] = []
    history_series_list: List[pd.Series] = []
    updated_at = datetime.now().strftime("%Y-%m-%d")

    def _clip_score(series: pd.Series) -> pd.Series:
        return series.clip(lower=0.0, upper=100.0)

    if len(spx) >= 125:
        ma125 = spx.rolling(125).mean()
        mom_pct = (spx / ma125 - 1.0) * 100.0
        mom_score = _clip_score(50.0 + mom_pct * 5.0).dropna()
        if not mom_score.empty:
            val = float(mom_score.iloc[-1])
            r_ko, r_col = translate_fg_rating("", val)
            sub_scores.append(val)
            history_series_list.append(mom_score.rename("mom"))
            indicators.append(
                {
                    "key": "market_momentum_sp500",
                    "name": "시장 모멘텀 (S&P 500)",
                    "score": val,
                    "rating_ko": r_ko,
                    "color": r_col,
                    "value": float(spx.iloc[-1]),
                }
            )
            updated_at = pd.Timestamp(spx.index[-1]).strftime("%Y-%m-%d")

    if len(vix) >= 50:
        vix_ma50 = vix.rolling(50).mean()
        vix_diff = (vix_ma50 - vix) / vix_ma50.replace(0.0, float("nan")) * 100.0
        vix_score = _clip_score(50.0 + vix_diff * 1.6).dropna()
        if not vix_score.empty:
            val = float(vix_score.iloc[-1])
            r_ko, r_col = translate_fg_rating("", val)
            sub_scores.append(val)
            history_series_list.append(vix_score.rename("vix"))
            indicators.append(
                {
                    "key": "market_volatility_vix",
                    "name": "시장 변동성 (VIX)",
                    "score": val,
                    "rating_ko": r_ko,
                    "color": r_col,
                    "value": float(vix.iloc[-1]),
                }
            )

    if not hyg.empty and not ief.empty:
        ratio = (hyg / ief).dropna()
        if len(ratio) >= 20:
            ret20 = (ratio / ratio.shift(20) - 1.0) * 100.0
            junk_score = _clip_score(50.0 + ret20 * 12.0).dropna()
            if not junk_score.empty:
                val = float(junk_score.iloc[-1])
                r_ko, r_col = translate_fg_rating("", val)
                sub_scores.append(val)
                history_series_list.append(junk_score.rename("junk"))
                indicators.append(
                    {
                        "key": "junk_bond_demand",
                        "name": "정크본드 수요 (HYG/IEF)",
                        "score": val,
                        "rating_ko": r_ko,
                        "color": r_col,
                        "value": float(ret20.iloc[-1]),
                    }
                )

    if not spy.empty and not tlt.empty:
        sh_ratio = (spy / tlt).dropna()
        if len(sh_ratio) >= 20:
            sh_ret20 = (sh_ratio / sh_ratio.shift(20) - 1.0) * 100.0
            sh_score = _clip_score(50.0 + sh_ret20 * 6.0).dropna()
            if not sh_score.empty:
                val = float(sh_score.iloc[-1])
                r_ko, r_col = translate_fg_rating("", val)
                sub_scores.append(val)
                history_series_list.append(sh_score.rename("safe"))
                indicators.append(
                    {
                        "key": "safe_haven_demand",
                        "name": "안전자산 수요 (SPY/TLT)",
                        "score": val,
                        "rating_ko": r_ko,
                        "color": r_col,
                        "value": float(sh_ret20.iloc[-1]),
                    }
                )

    if not sub_scores:
        return {}

    if history_series_list:
        hist_combo = pd.concat(history_series_list, axis=1).mean(axis=1).dropna()
        history_df = hist_combo.to_frame(name="score")
        total_score = float(hist_combo.iloc[-1])
        prev_close = float(hist_combo.iloc[-2]) if len(hist_combo) >= 2 else None
        prev_1w = float(hist_combo.iloc[-6]) if len(hist_combo) >= 6 else None
        prev_1m = float(hist_combo.iloc[-22]) if len(hist_combo) >= 22 else None
    else:
        total_score = sum(sub_scores) / len(sub_scores)
        history_df = pd.DataFrame(columns=["score"])
        prev_close = prev_1w = prev_1m = None

    rating_ko, color = translate_fg_rating("", total_score)
    return {
        "score": total_score,
        "rating_ko": rating_ko,
        "color": color,
        "updated_at": updated_at,
        "previous_close": prev_close,
        "previous_1_week": prev_1w,
        "previous_1_month": prev_1m,
        "previous_1_year": None,
        "indicators": indicators,
        "history": history_df,
        "source": "Market",
    }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fear_and_greed(date_key: str) -> Dict[str, Any]:
    """
    날짜 키(YYYY-MM-DD)와 1시간 TTL을 사용해 매일 자동 갱신되는 공포·탐욕 지수를 조회합니다.
    CNN API 조회 실패 시 시장 지표 기반 대체 계산으로 폴백합니다.
    """
    _ = date_key
    headers = {
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://edition.cnn.com/markets/fear-and-greed",
        "Origin": "https://edition.cnn.com",
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
    }

    for requester in (
        lambda: curl_requests.get(CNN_FG_URL, impersonate="chrome", headers=headers, timeout=10),
        lambda: requests.get(CNN_FG_URL, headers=headers, timeout=10),
    ):
        try:
            resp = requester()
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, dict) and payload.get("fear_and_greed"):
                    return parse_cnn_fear_greed_payload(payload)
        except Exception:
            continue

    try:
        return _compute_fallback_fear_greed()
    except Exception:
        return {}


# =============================================================================
# 4. 기술적 지표 및 간결 상태 헬퍼
# =============================================================================
def calculate_wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    J. Welles Wilder의 표준 RSI 공식(RMA / SMMA 지수평활, alpha = 1 / period)을 적용합니다.
    트레이딩뷰·증권사 차트 표준과 동일한 평활 방식입니다.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, float("nan"))
    rsi = 100.0 - (100.0 / (1.0 + rs))

    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_loss_zero = (avg_loss == 0.0) & (avg_gain > 0.0)
    rsi = rsi.mask(only_loss_zero, 100.0)
    rsi = rsi.mask(both_zero, 50.0)
    return rsi


def add_indicators(
    df: pd.DataFrame,
    ma_configs: List[Tuple[bool, int, str]],
    ma_type: str = "SMA",
    rsi_period: int = 14,
) -> pd.DataFrame:
    """활성화된 이동평균선(SMA/EMA)과 Wilder's RSI 컬럼을 DataFrame에 추가합니다."""
    enriched = df.copy()
    for enabled, window, _ in ma_configs:
        if enabled and window >= 2:
            if ma_type == "EMA":
                enriched[f"MA_{window}"] = (
                    enriched["Close"].ewm(span=window, adjust=False).mean()
                )
            else:
                enriched[f"MA_{window}"] = enriched["Close"].rolling(window=window).mean()

    enriched["RSI"] = calculate_wilder_rsi(enriched["Close"], period=rsi_period)
    enriched["RSI_SIGNAL"] = enriched["RSI"].rolling(window=rsi_period).mean()
    return enriched


def calculate_max_drawdown(close: pd.Series) -> float:
    """기간 내 고점 대비 최대 하락률(MDD, %)을 계산합니다."""
    if close is None or close.empty:
        return 0.0
    running_max = close.cummax()
    drawdowns = (close / running_max - 1.0) * 100.0
    return float(drawdowns.min())


def evaluate_buy_signal(base_daily_df: pd.DataFrame, rsi_period: int = 14) -> Dict[str, Any]:
    """1배수 일봉 기준으로 (1) 200일선 아래 여부와 (2) RSI 과매도(<= 30) 여부를 판별합니다."""
    if base_daily_df is None or base_daily_df.empty:
        return {
            "base_close": None,
            "ma200": None,
            "rsi": None,
            "below_ma200": False,
            "rsi_oversold": False,
            "is_buy": False,
        }

    base_close = float(base_daily_df["Close"].iloc[-1])
    ma200_val = base_daily_df["Close"].rolling(window=200).mean().iloc[-1]
    rsi_val = calculate_wilder_rsi(base_daily_df["Close"], period=rsi_period).iloc[-1]

    ma200 = None if pd.isna(ma200_val) else float(ma200_val)
    rsi = None if pd.isna(rsi_val) else float(rsi_val)
    below_ma200 = bool(ma200 is not None and base_close < ma200)
    rsi_oversold = bool(rsi is not None and rsi <= 30.0)
    is_buy = bool(below_ma200 and rsi_oversold)

    return {
        "base_close": base_close,
        "ma200": ma200,
        "rsi": rsi,
        "below_ma200": below_ma200,
        "rsi_oversold": rsi_oversold,
        "is_buy": is_buy,
    }


def describe_rsi_status(rsi_value: float) -> Tuple[str, str, str]:
    """RSI 수치를 간결한 상태 텍스트와 색상으로 바꿉니다."""
    if pd.isna(rsi_value):
        return "-", "-", "#9CA3AF"
    if rsi_value >= 70.0:
        return f"{rsi_value:.0f}", "과열", "#F04452"
    if rsi_value >= 55.0:
        return f"{rsi_value:.0f}", "상승", "#FFD166"
    if rsi_value >= 45.0:
        return f"{rsi_value:.0f}", "보통", "#D1D5DB"
    if rsi_value > 30.0:
        return f"{rsi_value:.0f}", "약세", "#38BDF8"
    return f"{rsi_value:.0f}", "과매도", "#3182F6"


# =============================================================================
# 5. Plotly 다크 차트 생성 (메인 / 비교 / 공포·탐욕 추이)
# =============================================================================
def build_main_chart(
    df: pd.DataFrame,
    ticker: str,
    ticker_label: str,
    ma_configs: List[Tuple[bool, int, str]],
    ma_type: str,
    rsi_period: int,
    interval: str,
    korea_color_mode: bool,
    draw_color: str,
    draw_width: int,
    palette: Dict[str, str],
    large_text: bool,
) -> go.Figure:
    """캔들스틱+5이동평균선(상단) + RSI/시그널(하단) 2단 토스/트레이딩뷰 스타일 차트를 생성합니다."""
    _ = ticker_label
    if korea_color_mode:
        up_color = palette["kr_up"]
        down_color = palette["kr_down"]
    else:
        up_color = palette["us_up"]
        down_color = palette["us_down"]

    chart_bg = "#131722"
    grid_color = "rgba(255, 255, 255, 0.05)"
    crosshair_color = "rgba(255, 255, 255, 0.35)"
    base_font_size = 14 if large_text else 12
    chart_height = 840 if large_text else 780
    unit_label = MA_UNIT_LABELS.get(interval, "선")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        row_heights=[0.74, 0.26],
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name=ticker,
            increasing=dict(line=dict(color=up_color, width=0.85), fillcolor=up_color),
            decreasing=dict(line=dict(color=down_color, width=0.85), fillcolor=down_color),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    for enabled, window, color in ma_configs:
        col_name = f"MA_{window}"
        if enabled and col_name in df.columns:
            ma_label = f"{window}{unit_label}"
            ma_width = 1.6 if window >= 200 else (1.1 if window <= 5 else 1.3)
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df[col_name],
                    mode="lines",
                    name=ma_label,
                    line=dict(color=color, width=ma_width),
                    connectgaps=True,
                    showlegend=False,
                    hovertemplate=f"{ma_label} ({ma_type}): $%{{y:,.2f}}<extra></extra>",
                ),
                row=1,
                col=1,
            )

    # RSI + Signal (SMA)
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["RSI"],
            mode="lines",
            name=f"RSI({rsi_period})",
            line=dict(color="#A855F7", width=1.4),
            showlegend=False,
            hovertemplate=f"RSI({rsi_period}): %{{y:.2f}}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    if "RSI_SIGNAL" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["RSI_SIGNAL"],
                mode="lines",
                name=f"Signal({rsi_period})",
                line=dict(color="#3B82F6", width=1.2),
                connectgaps=True,
                showlegend=False,
                hovertemplate=f"Signal({rsi_period}): %{{y:.2f}}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    for level in (70, 30):
        fig.add_hline(
            y=level,
            line=dict(color="rgba(255, 255, 255, 0.25)", width=1.0, dash="dash"),
            row=2,
            col=1,
        )
    fig.add_hrect(
        y0=30,
        y1=70,
        fillcolor="rgba(168, 85, 247, 0.06)",
        line_width=0,
        row=2,
        col=1,
    )

    # 기본 표시 구간 (전체 30년 데이터는 유지하고 최근 창 + 오른쪽 15% 여백으로 시작)
    window_days_map = {
        "1d": 540,
        "1wk": 1825,
        "1mo": 5475,
        "1y": CHART_DAYS,
    }
    first_dt = pd.Timestamp(df.index[0])
    last_dt = pd.Timestamp(df.index[-1])
    win_days = window_days_map.get(interval, 540)
    vis_start = max(first_dt, last_dt - pd.Timedelta(days=win_days))
    span_days = max((last_dt - vis_start).days, 30)
    right_pad_days = max(int(span_days * 0.15), 14)
    vis_end = last_dt + pd.Timedelta(days=right_pad_days)

    vis_slice = df.loc[df.index >= vis_start]
    if vis_slice.empty:
        vis_slice = df
    y_min = float(vis_slice["Low"].min())
    y_max = float(vis_slice["High"].max())
    y_pad = max((y_max - y_min) * 0.08, 0.5)

    latest_close = float(df["Close"].iloc[-1])
    fig.add_hline(
        y=latest_close,
        line=dict(color="rgba(59, 130, 246, 0.55)", width=1.0, dash="dot"),
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=1.0,
        xref="paper",
        y=latest_close,
        yref="y",
        text=f" {latest_close:,.2f} ",
        showarrow=False,
        xanchor="left",
        yanchor="middle",
        bgcolor="#3B82F6",
        font=dict(color="#FFFFFF", size=base_font_size, family="Pretendard, sans-serif"),
        borderpad=3,
    )

    latest_rsi = df["RSI"].iloc[-1] if "RSI" in df.columns else float("nan")
    latest_sig = df["RSI_SIGNAL"].iloc[-1] if "RSI_SIGNAL" in df.columns else float("nan")
    rsi_txt = f"{float(latest_rsi):.2f}" if not pd.isna(latest_rsi) else "-"
    sig_txt = f"{float(latest_sig):.2f}" if not pd.isna(latest_sig) else "-"

    fig.add_annotation(
        x=0.005,
        xref="paper",
        y=0.97,
        yref="y2 domain",
        text=(
            f"RSI ({rsi_period}, {rsi_period})  "
            f"<span style='color:#A855F7;'>{rsi_txt}</span>  "
            f"<span style='color:#3B82F6;'>{sig_txt}</span>"
        ),
        showarrow=False,
        xanchor="left",
        yanchor="top",
        font=dict(color=palette["subtext"], size=base_font_size),
    )

    rsi_yshift = 0
    sig_yshift = 0
    if not pd.isna(latest_rsi) and not pd.isna(latest_sig):
        if abs(float(latest_rsi) - float(latest_sig)) < 9.0:
            if float(latest_rsi) >= float(latest_sig):
                rsi_yshift, sig_yshift = 9, -9
            else:
                rsi_yshift, sig_yshift = -9, 9

    if not pd.isna(latest_rsi):
        fig.add_annotation(
            x=1.0,
            xref="paper",
            y=float(latest_rsi),
            yref="y2",
            yshift=rsi_yshift,
            text=f" {float(latest_rsi):.2f} ",
            showarrow=False,
            xanchor="left",
            yanchor="middle",
            bgcolor="#A855F7",
            font=dict(color="#FFFFFF", size=base_font_size - 1),
            borderpad=2,
        )

    if not pd.isna(latest_sig):
        fig.add_annotation(
            x=1.0,
            xref="paper",
            y=float(latest_sig),
            yref="y2",
            yshift=sig_yshift,
            text=f" {float(latest_sig):.2f} ",
            showarrow=False,
            xanchor="left",
            yanchor="middle",
            bgcolor="#3B82F6",
            font=dict(color="#FFFFFF", size=base_font_size - 1),
            borderpad=2,
        )

    fig.update_layout(
        height=chart_height,
        paper_bgcolor=chart_bg,
        plot_bgcolor=chart_bg,
        font=dict(
            color=palette["text"],
            size=base_font_size,
            family="Pretendard, Malgun Gothic, AppleGothic, -apple-system, sans-serif",
        ),
        margin=dict(l=8, r=76, t=12, b=24),
        showlegend=False,
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=palette["hover_bg"],
            bordercolor=palette["hover_border"],
            font=dict(color=palette["text"], size=base_font_size),
        ),
        dragmode="pan",
        xaxis_rangeslider_visible=False,
        newshape=dict(
            line=dict(color=draw_color, width=draw_width),
            fillcolor="rgba(255, 209, 102, 0.16)",
            opacity=0.92,
        ),
    )

    xaxis_common = dict(
        range=[vis_start, vis_end],
        showgrid=True,
        gridcolor=grid_color,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor=crosshair_color,
        spikethickness=1,
        spikedash="dash",
        linecolor=palette["border"],
        tickfont=dict(color=palette["muted"], size=base_font_size),
    )
    fig.update_xaxes(**xaxis_common)
    fig.update_yaxes(
        side="right",
        showgrid=True,
        gridcolor=grid_color,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor=crosshair_color,
        spikethickness=1,
        spikedash="dash",
        linecolor=palette["border"],
        tickfont=dict(color=palette["muted"], size=base_font_size),
    )
    fig.update_yaxes(
        range=[y_min - y_pad, y_max + y_pad],
        fixedrange=False,
        tickformat=",.2f",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        range=[0, 100],
        tickvals=[0, 25, 50, 75, 100],
        tickformat=".2f",
        row=2,
        col=1,
    )
    return fig


def build_fear_greed_chart(history_df: pd.DataFrame, large_text: bool) -> go.Figure:
    """공포·탐욕 지수 일별 추이 차트를 생성합니다."""
    palette = DARK_PALETTE
    base_font_size = 14 if large_text else 11
    fig = go.Figure()

    if history_df is not None and not history_df.empty:
        fig.add_trace(
            go.Scatter(
                x=history_df.index,
                y=history_df["score"],
                mode="lines",
                name="공포·탐욕 지수",
                line=dict(color="#38BDF8", width=2.2),
                hovertemplate="%{x|%Y-%m-%d}: %{y:.1f}<extra></extra>",
            )
        )

    for level, color in ((25, "#EF4444"), (50, "#9CA3AF"), (75, "#22C55E")):
        fig.add_hline(
            y=level,
            line=dict(color=color, width=1.0, dash="dash"),
        )

    fig.update_layout(
        height=240 if large_text else 210,
        paper_bgcolor=palette["surface"],
        plot_bgcolor=palette["surface"],
        font=dict(
            color=palette["text"],
            size=base_font_size,
            family="Pretendard, Malgun Gothic, AppleGothic, -apple-system, sans-serif",
        ),
        margin=dict(l=12, r=24, t=18, b=16),
        showlegend=False,
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=palette["hover_bg"],
            bordercolor=palette["hover_border"],
            font=dict(color=palette["text"], size=base_font_size),
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=palette["grid"],
        linecolor=palette["border"],
        tickfont=dict(color=palette["subtext"], size=base_font_size),
    )
    fig.update_yaxes(
        side="right",
        range=[0, 100],
        tickvals=[0, 25, 50, 75, 100],
        showgrid=True,
        gridcolor=palette["grid"],
        linecolor=palette["border"],
        tickfont=dict(color=palette["subtext"], size=base_font_size),
    )
    return fig


# =============================================================================
# 6. 다크 전용 CSS · 공포/탐욕 · 요약 카드 · 비교 카드 렌더링
# =============================================================================
def _render_html(markup: str) -> None:
    """
    HTML을 한 줄로 압축해 렌더링합니다.
    들여쓰기·빈 줄이 남아 있으면 Markdown이 코드 블록으로 인식해 HTML 코드가 화면에 그대로 보이는 문제를 방지합니다.
    """
    compact = " ".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def inject_dark_css(large_text: bool) -> None:
    """고정 다크 테마와 보통/큰 글씨 설정에 맞춰 가독성 높은 스타일을 적용합니다."""
    palette = DARK_PALETTE
    body_size = "18px" if large_text else "15px"
    heading_size = "1.85rem" if large_text else "1.55rem"
    step_label_size = "1.08rem" if large_text else "0.96rem"
    control_size = "1.04rem" if large_text else "0.94rem"
    pill_size = "1.32rem" if large_text else "1.15rem"
    seg_size = "1.18rem" if large_text else "1.04rem"
    hero_ticker_size = "3.3rem" if large_text else "2.75rem"
    hero_price_size = "2.75rem" if large_text else "2.35rem"
    tab_size = "1.08rem" if large_text else "0.96rem"

    _render_html(
        f"""
        <style>
        html, body, .stApp {{
            background-color: {palette["bg"]} !important;
            color: {palette["text"]} !important;
            font-family: Pretendard, "Malgun Gothic", "Apple SD Gothic Neo", -apple-system, sans-serif;
            font-size: {body_size};
        }}
        header[data-testid="stHeader"] {{
            background-color: {palette["bg"]} !important;
        }}
        .block-container {{
            padding-top: 1.4rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1320px;
        }}
        h1, h2, h3, h4 {{
            color: {palette["text"]} !important;
            letter-spacing: -0.02em;
        }}
        h1 {{
            font-size: {heading_size} !important;
            font-weight: 800 !important;
            margin-bottom: 0.25rem !important;
        }}
        p, li, span, label, div[data-testid="stMarkdownContainer"] {{
            color: {palette["text"]};
        }}
        div[data-testid="stWidgetLabel"] p {{
            color: {palette["text"]} !important;
            font-weight: 700 !important;
            font-size: {step_label_size} !important;
        }}
        /* 티커 알약 버튼 (대형 가독성 강화) */
        button[kind="pills"],
        button[kind="pillsActive"] {{
            min-height: 52px !important;
            padding: 0.55rem 1.2rem !important;
            font-size: {pill_size} !important;
            font-weight: 800 !important;
            letter-spacing: 0.02em !important;
            border-radius: 12px !important;
        }}
        button[kind="pills"] *,
        button[kind="pillsActive"] * {{
            font-size: {pill_size} !important;
            font-weight: 800 !important;
        }}
        /* 세그먼트 컨트롤 (배수 · 봉) */
        div[data-baseweb="button-group"] button,
        button[kind="segmented_control"],
        button[kind="segmented_controlActive"] {{
            min-height: 48px !important;
            padding: 0.45rem 1.05rem !important;
            font-size: {seg_size} !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
        }}
        button[kind="segmented_control"] *,
        button[kind="segmented_controlActive"] * {{
            font-size: {seg_size} !important;
            font-weight: 700 !important;
        }}
        button[kind="pills"],
        button[kind="segmented_control"] {{
            background-color: {palette["surface"]} !important;
            color: {palette["text"]} !important;
            border: 1px solid {palette["border"]} !important;
        }}
        button[kind="pillsActive"],
        button[kind="segmented_controlActive"] {{
            background-color: {palette["accent"]} !important;
            color: #FFFFFF !important;
            border: 1px solid {palette["accent"]} !important;
        }}
        button[kind="pillsActive"] *,
        button[kind="segmented_controlActive"] * {{
            color: #FFFFFF !important;
        }}
        /* 1배 <-> 3배 원클릭 전환 버튼 */
        div[data-testid="stButton"] button {{
            min-height: 46px !important;
            background-color: {palette["surface_alt"]} !important;
            color: {palette["text"]} !important;
            border: 1px solid {palette["accent"]} !important;
            border-radius: 12px !important;
            font-size: {control_size} !important;
            font-weight: 700 !important;
        }}
        div[data-testid="stButton"] button:hover {{
            background-color: {palette["accent"]} !important;
            color: #FFFFFF !important;
        }}
        /* Expander / Tabs */
        div[data-testid="stExpander"] {{
            background-color: {palette["surface"]} !important;
            border: 1px solid {palette["border"]} !important;
            border-radius: 14px !important;
            margin-top: 8px;
        }}
        div[data-testid="stExpander"] summary p {{
            color: {palette["text"]} !important;
            font-weight: 700 !important;
            font-size: {step_label_size} !important;
        }}
        button[data-baseweb="tab"] {{
            font-size: {tab_size} !important;
            font-weight: 700 !important;
            padding: 0.7rem 1.1rem !important;
            color: {palette["subtext"]} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {palette["accent"]} !important;
        }}
        /* Hero Summary Card */
        .hero-card {{
            background-color: {palette["surface"]};
            border: 1px solid {palette["border"]};
            border-radius: 18px;
            padding: 20px 24px;
            margin: 10px 0 14px 0;
        }}
        .hero-top {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 14px;
            border-bottom: 1px solid {palette["border"]};
            padding-bottom: 14px;
            margin-bottom: 14px;
        }}
        .hero-title-wrap {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 12px;
        }}
        .hero-title {{
            font-size: {hero_ticker_size};
            font-weight: 900;
            color: {palette["text"]};
            line-height: 1.1;
            letter-spacing: 0.01em;
        }}
        .mult-tag {{
            display: inline-block;
            padding: 5px 12px;
            border-radius: 999px;
            background-color: {palette["surface_alt"]};
            border: 1px solid {palette["border"]};
            color: {palette["subtext"]};
            font-size: {control_size};
            font-weight: 700;
        }}
        .buy-badge {{
            display: inline-block;
            padding: 6px 18px;
            border-radius: 999px;
            background-color: #10B981;
            color: #052E16;
            font-size: 1.25rem;
            font-weight: 900;
            letter-spacing: 0.04em;
            box-shadow: 0 0 18px rgba(16, 185, 129, 0.45);
        }}
        .hero-price-box {{
            text-align: right;
        }}
        .hero-price {{
            font-size: {hero_price_size};
            font-weight: 800;
            color: {palette["text"]};
            line-height: 1.15;
        }}
        .hero-change {{
            font-size: {step_label_size};
            font-weight: 700;
            margin-top: 4px;
        }}
        .hero-date {{
            font-size: 0.85rem;
            color: {palette["muted"]};
            margin-top: 2px;
        }}
        .hero-badges {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 12px;
        }}
        .status-box {{
            background-color: {palette["surface_alt"]};
            border: 1px solid {palette["border"]};
            border-radius: 12px;
            padding: 14px 16px;
        }}
        .status-box-met {{
            background-color: rgba(16, 185, 129, 0.14);
            border: 1px solid #10B981;
        }}
        .status-label {{
            font-size: 0.88rem;
            color: {palette["subtext"]};
            font-weight: 600;
            margin-bottom: 5px;
        }}
        .status-val {{
            font-size: {step_label_size};
            font-weight: 800;
            color: {palette["text"]};
        }}
        .status-sub {{
            font-size: 0.85rem;
            color: {palette["muted"]};
            margin-top: 4px;
            font-weight: 600;
        }}
        /* 공포 · 탐욕 지수 카드 */
        .fg-card {{
            background-color: {palette["surface"]};
            border: 1px solid {palette["border"]};
            border-radius: 16px;
            padding: 16px 20px;
            margin: 6px 0 8px 0;
        }}
        .fg-header {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 10px;
            margin-bottom: 10px;
        }}
        .fg-title {{
            font-size: {step_label_size};
            font-weight: 800;
            color: {palette["text"]};
        }}
        .fg-meta {{
            font-size: 0.85rem;
            color: {palette["muted"]};
        }}
        .fg-score-row {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 12px;
            margin-bottom: 10px;
        }}
        .fg-score {{
            font-size: {hero_price_size};
            font-weight: 800;
            line-height: 1.05;
        }}
        .fg-badge {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: {control_size};
            font-weight: 800;
            background-color: {palette["surface_alt"]};
            border: 1px solid {palette["border"]};
        }}
        .fg-bar-wrap {{
            position: relative;
            height: 10px;
            border-radius: 999px;
            background: linear-gradient(90deg, #EF4444 0%, #F97316 28%, #9CA3AF 50%, #22C55E 72%, #10B981 100%);
            margin-bottom: 6px;
        }}
        .fg-marker {{
            position: absolute;
            top: -4px;
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background-color: #FFFFFF;
            border: 3px solid {palette["bg"]};
            transform: translateX(-50%);
            box-shadow: 0 0 0 2px rgba(255,255,255,0.35);
        }}
        .fg-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 10px;
            margin: 8px 0 12px 0;
        }}
        .fg-sub-card {{
            background-color: {palette["surface_alt"]};
            border: 1px solid {palette["border"]};
            border-radius: 12px;
            padding: 12px 14px;
        }}
        .fg-sub-name {{
            font-size: 0.88rem;
            color: {palette["subtext"]};
            font-weight: 600;
            margin-bottom: 6px;
        }}
        .fg-sub-bottom {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 8px;
        }}
        .fg-sub-rating {{
            font-size: {control_size};
            font-weight: 800;
        }}
        .fg-sub-score {{
            font-size: 0.90rem;
            color: {palette["muted"]};
            font-weight: 700;
        }}
        .fg-detail {{
            background-color: {palette["surface_alt"]};
            border: 1px solid {palette["border"]};
            border-radius: 12px;
            padding: 14px 16px;
            margin: 10px 0 14px 0;
        }}
        .fg-detail-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            margin-bottom: 6px;
        }}
        .fg-detail-name {{
            font-size: {step_label_size};
            font-weight: 800;
            color: {palette["text"]};
        }}
        .fg-detail-meta {{
            font-size: 0.88rem;
            color: {palette["muted"]};
            margin-bottom: 10px;
        }}
        .fg-detail-label {{
            font-size: 0.85rem;
            font-weight: 700;
            color: {palette["accent"]};
            margin-top: 8px;
            margin-bottom: 3px;
        }}
        .fg-detail-text {{
            font-size: {control_size};
            line-height: 1.6;
            color: {palette["subtext"]};
        }}
        .chart-strip {{
            background-color: #131722;
            border: 1px solid {palette["border"]};
            border-bottom: none;
            border-radius: 12px 12px 0 0;
            padding: 10px 16px 6px 16px;
            margin-top: 6px;
        }}
        .chart-strip-row {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 12px;
            font-size: {control_size};
            line-height: 1.5;
        }}
        .chart-strip-item {{
            font-weight: 700;
        }}
        .chart-strip-muted {{
            color: {palette["muted"]};
            font-weight: 600;
        }}
        </style>
        """
    )


FG_INTERPRETATIONS: Dict[str, Dict[str, str]] = {
    "market_momentum_sp500": {
        "what": "S&P 500 지수가 최근 125거래일 이동평균선보다 얼마나 위 또는 아래에 있는지로 시장의 상승 탄력을 측정합니다.",
        "greed": "지수가 125일 평균보다 위에 있어 상승 흐름이 강합니다. 투자자들이 위험을 적극적으로 감수하는 국면이지만, 평균과의 차이가 지나치게 벌어지면 단기 조정 가능성도 함께 커집니다.",
        "neutral": "지수가 125일 평균 부근에서 움직이고 있어 뚜렷한 방향성이 없는 상태입니다. 다음 방향을 정하기 위한 숨고르기 구간으로 볼 수 있습니다.",
        "fear": "지수가 125일 평균 아래로 내려와 상승 탄력이 약해졌습니다. 투자자들이 주식 비중을 줄이며 방어적으로 움직이는 국면입니다.",
    },
    "stock_price_strength": {
        "what": "뉴욕증권거래소(NYSE)에서 52주 신고가를 기록한 종목 수와 52주 신저가를 기록한 종목 수의 차이를 봅니다.",
        "greed": "신고가 종목이 신저가 종목보다 훨씬 많습니다. 일부 대형주만이 아니라 시장 전반이 고르게 강세라는 뜻입니다.",
        "neutral": "신고가와 신저가 종목 수가 비슷해 시장 내부의 힘이 팽팽한 상태입니다.",
        "fear": "신저가 종목이 신고가 종목보다 많습니다. 하락하는 종목이 시장 전반으로 퍼지고 있다는 신호입니다.",
    },
    "stock_price_breadth": {
        "what": "맥클렐런 거래량 합산 지수(McClellan Volume Summation Index)로, 오르는 종목에 몰린 거래량과 내리는 종목에 몰린 거래량을 비교합니다.",
        "greed": "상승 종목 쪽으로 거래량이 몰리고 있습니다. 매수세가 넓게 퍼져 있어 상승의 질이 좋은 편입니다.",
        "neutral": "상승 종목과 하락 종목의 거래량이 비슷해 매수·매도 세력이 균형을 이루고 있습니다.",
        "fear": "하락 종목 쪽으로 거래량이 몰리고 있습니다. 매도세가 시장 전반에서 우세하다는 뜻입니다.",
    },
    "put_call_options": {
        "what": "풋옵션(하락에 베팅) 거래량을 콜옵션(상승에 베팅) 거래량으로 나눈 5일 평균 비율입니다. 비율이 높을수록 하락에 대비하는 투자자가 많습니다.",
        "greed": "풋/콜 비율이 낮아 상승에 베팅하는 투자자가 우세합니다. 다만 지나치게 낮으면 낙관이 과열됐다는 경고로도 해석합니다.",
        "neutral": "하락 대비와 상승 베팅 수요가 평균적인 수준입니다.",
        "fear": "풋옵션 수요가 많아 하락에 대비(헤지)하는 투자자가 늘었습니다. 역발상 관점에서는 공포가 극심할 때 바닥 신호로 보기도 합니다.",
    },
    "market_volatility_vix": {
        "what": "'공포지수'로 불리는 VIX(S&P 500 변동성 지수)를 50일 평균과 비교합니다. VIX가 오르면 시장 불안이 커졌다는 뜻입니다.",
        "greed": "VIX가 평균보다 낮아 시장이 안정적이고 투자자들이 안심하고 있습니다. 변동성이 너무 낮으면 방심 구간이 될 수 있습니다.",
        "neutral": "VIX가 평균 수준으로, 시장 불안이 특별히 크지도 작지도 않은 상태입니다.",
        "fear": "VIX가 평균보다 높아 시장 불안이 커졌습니다. 주가가 크게 출렁일 수 있으니 레버리지 상품은 특히 주의가 필요합니다.",
    },
    "junk_bond_demand": {
        "what": "투기등급(정크) 회사채와 우량 채권의 금리 차이(스프레드)를 봅니다. 차이가 좁을수록 투자자들이 위험자산을 선호한다는 뜻입니다.",
        "greed": "정크본드 수요가 강해 금리 차이가 좁습니다. 투자자들이 높은 수익을 위해 위험을 기꺼이 감수하고 있습니다.",
        "neutral": "정크본드 수요가 평균적인 수준으로, 신용시장의 위험 선호가 보통입니다.",
        "fear": "정크본드를 피하면서 금리 차이가 벌어졌습니다. 기업 부도 위험을 걱정하는 투자자가 늘었다는 신호입니다.",
    },
    "safe_haven_demand": {
        "what": "최근 20거래일 동안 주식과 미국 국채의 수익률 차이를 비교합니다. 국채가 더 좋으면 안전자산으로 돈이 몰리고 있다는 뜻입니다.",
        "greed": "주식 수익률이 국채보다 좋습니다. 안전자산보다 주식 같은 위험자산으로 돈이 들어가고 있습니다.",
        "neutral": "주식과 국채의 수익률이 비슷해 자금 흐름이 한쪽으로 쏠리지 않은 상태입니다.",
        "fear": "국채 수익률이 주식보다 좋습니다. 투자자들이 주식을 팔고 안전자산으로 피신하고 있다는 신호입니다.",
    },
}


def _fg_tone(rating_ko: str) -> str:
    """한글 등급명을 해석 문구 키(greed / neutral / fear)로 변환합니다."""
    if "탐욕" in rating_ko:
        return "greed"
    if "공포" in rating_ko:
        return "fear"
    return "neutral"


def render_fg_indicator_details(indicators: List[Dict[str, Any]]) -> None:
    """세부 지표 항목 버튼을 보여주고, 누른 항목의 한글 상세 해석을 표시합니다."""
    if not indicators:
        st.caption("세부 지표 데이터가 없습니다.")
        return

    by_key = {str(item.get("key")): item for item in indicators}
    selected_key = st.pills(
        "항목을 누르면 자세한 해석이 나옵니다",
        options=list(by_key.keys()),
        selection_mode="single",
        format_func=lambda k: f"{by_key[k].get('name', k)} · {by_key[k].get('rating_ko', '-')}",
        key="fg_detail_pick",
    )
    if not selected_key:
        return

    item = by_key[selected_key]
    rating_ko = str(item.get("rating_ko", "-"))
    color = str(item.get("color", "#9CA3AF"))
    texts = FG_INTERPRETATIONS.get(selected_key, {})
    tone = _fg_tone(rating_ko)
    interpretation = texts.get(tone, "")
    if rating_ko.startswith("극단적"):
        interpretation += " 현재는 '극단적' 단계로, 시장 심리가 한쪽으로 크게 쏠려 있어 반대 방향으로 되돌림이 나올 가능성도 염두에 두는 것이 좋습니다."

    score = item.get("score")
    value = item.get("value")
    meta_parts: List[str] = []
    if score is not None:
        meta_parts.append(f"점수 {float(score):.0f} / 100")
    if value is not None:
        meta_parts.append(f"지표값 {float(value):,.2f}")

    _render_html(
        f"""
        <div class="fg-detail">
            <div class="fg-detail-head">
                <span class="fg-detail-name">{html.escape(str(item.get('name', '')))}</span>
                <span class="fg-badge" style="color: {color};">{html.escape(rating_ko)}</span>
            </div>
            <div class="fg-detail-meta">{html.escape(' · '.join(meta_parts))}</div>
            <div class="fg-detail-label">이 지표는?</div>
            <div class="fg-detail-text">{html.escape(texts.get('what', ''))}</div>
            <div class="fg-detail-label">지금 상황 해석</div>
            <div class="fg-detail-text">{html.escape(interpretation)}</div>
        </div>
        """
    )


def render_fear_greed_card(fg_data: Dict[str, Any]) -> None:
    """매일 업데이트되는 공포·탐욕 지수 요약 카드를 렌더링합니다."""
    if not fg_data or fg_data.get("score") is None:
        st.warning("공포·탐욕 지수를 불러오지 못했습니다.")
        return

    score = float(fg_data["score"])
    clamped = max(0.0, min(100.0, score))
    rating_ko = html.escape(str(fg_data.get("rating_ko", "-")))
    color = str(fg_data.get("color", "#9CA3AF"))
    updated_at = html.escape(str(fg_data.get("updated_at", "")))

    prev_close = fg_data.get("previous_close")
    delta_text = ""
    if prev_close is not None:
        diff = score - float(prev_close)
        delta_text = f"전일 대비 {diff:+.1f}"

    _render_html(
        f"""
        <div class="fg-card">
            <div class="fg-header">
                <div class="fg-title">공포 · 탐욕 지수</div>
                <div class="fg-meta">업데이트: {updated_at}</div>
            </div>
            <div class="fg-score-row">
                <div class="fg-score" style="color: {color};">{score:.0f}</div>
                <div class="fg-badge" style="color: {color};">{rating_ko}</div>
                <div class="fg-meta">{html.escape(delta_text)}</div>
            </div>
            <div class="fg-bar-wrap">
                <div class="fg-marker" style="left: {clamped:.1f}%;"></div>
            </div>
        </div>
        """
    )


def render_fear_greed_expander(fg_data: Dict[str, Any], large_text: bool) -> None:
    """클릭 시 펼쳐지는 공포·탐욕 세부 지표, 한글 해석 및 일별 추이 차트를 렌더링합니다."""
    if not fg_data or fg_data.get("score") is None:
        return

    with st.expander("공포 · 탐욕 세부 지표 보기", expanded=False):
        history_chips: List[Tuple[str, Optional[float]]] = [
            ("전일", fg_data.get("previous_close")),
            ("1주 전", fg_data.get("previous_1_week")),
            ("1개월 전", fg_data.get("previous_1_month")),
            ("1년 전", fg_data.get("previous_1_year")),
        ]
        available_chips = [(lbl, val) for lbl, val in history_chips if val is not None]
        if available_chips:
            chip_html = "".join(
                f"""
                <div class="fg-sub-card">
                    <div class="fg-sub-name">{lbl}</div>
                    <div class="fg-sub-bottom">
                        <span class="fg-sub-rating" style="color: {translate_fg_rating('', val)[1]};">
                            {val:.0f} · {translate_fg_rating('', val)[0]}
                        </span>
                    </div>
                </div>
                """
                for lbl, val in available_chips
            )
            _render_html(f'<div class="fg-grid">{chip_html}</div>')

        render_fg_indicator_details(fg_data.get("indicators") or [])

        history_df = fg_data.get("history")
        if isinstance(history_df, pd.DataFrame) and not history_df.empty:
            fg_fig = build_fear_greed_chart(history_df, large_text=large_text)
            st.plotly_chart(fg_fig, width="stretch", config={"displaylogo": False})


def render_chart_legend_bar(
    view_df: pd.DataFrame,
    ma_configs: List[Tuple[bool, int, str]],
    korea_color_mode: bool,
) -> None:
    """차트 상단에 토스증권 스타일 OHLC + 이동평균선 수치 바를 렌더링합니다."""
    if view_df is None or view_df.empty:
        return

    latest = view_df.iloc[-1]
    prev_close = float(view_df.iloc[-2]["Close"]) if len(view_df) >= 2 else float(latest["Close"])
    up_color = DARK_PALETTE["kr_up"] if korea_color_mode else DARK_PALETTE["us_up"]
    down_color = DARK_PALETTE["kr_down"] if korea_color_mode else DARK_PALETTE["us_down"]

    def _ohlc_span(label: str, val: float) -> str:
        pct = ((val / prev_close) - 1.0) * 100.0 if prev_close else 0.0
        col = up_color if pct >= 0 else down_color
        return (
            f'<span class="chart-strip-item">'
            f'<span class="chart-strip-muted">{label}</span> '
            f'<span style="color:#F3F4F6;">&#36;{val:,.2f}</span> '
            f'<span style="color:{col};">({pct:+.2f}%)</span>'
            f"</span>"
        )

    ohlc_html = "".join(
        [
            _ohlc_span("시작", float(latest["Open"])),
            _ohlc_span("고가", float(latest["High"])),
            _ohlc_span("저가", float(latest["Low"])),
            _ohlc_span("종가", float(latest["Close"])),
        ]
    )

    ma_items: List[str] = ['<span class="chart-strip-muted">이동평균선</span>']
    for enabled, window, color in ma_configs:
        col_name = f"MA_{window}"
        if enabled and col_name in view_df.columns:
            val = latest[col_name]
            if not pd.isna(val):
                ma_items.append(
                    f'<span class="chart-strip-item">'
                    f'<span style="color:{color};">{window}</span> '
                    f'<span style="color:#E5E7EB;">&#36;{float(val):,.2f}</span>'
                    f"</span>"
                )

    _render_html(
        f"""
        <div class="chart-strip">
            <div class="chart-strip-row">{ohlc_html}</div>
            <div class="chart-strip-row" style="margin-top: 2px;">{"".join(ma_items)}</div>
        </div>
        """
    )


def render_hero_summary(
    active_ticker: str,
    base_ticker: str,
    is_leveraged: bool,
    view_df: pd.DataFrame,
    signal: Dict[str, Any],
    korea_color_mode: bool,
    palette: Dict[str, str],
) -> None:
    """티커 현재가, 등락, 1배수 일봉 기준 (1) 200일선 아래 여부 · (2) RSI 과매도 여부 · 매수 신호를 표시합니다."""
    latest = view_df.iloc[-1]
    prev_close = view_df.iloc[-2]["Close"] if len(view_df) >= 2 else latest["Close"]
    day_diff = float(latest["Close"] - prev_close)
    day_pct = (day_diff / prev_close * 100.0) if prev_close else 0.0

    up_color = palette["kr_up"] if korea_color_mode else palette["us_up"]
    down_color = palette["kr_down"] if korea_color_mode else palette["us_down"]

    if day_diff > 0:
        day_color = up_color
        day_arrow = "▲"
    elif day_diff < 0:
        day_color = down_color
        day_arrow = "▼"
    else:
        day_color = palette["muted"]
        day_arrow = "•"

    latest_date_str = pd.Timestamp(view_df.index[-1]).strftime("%Y-%m-%d")
    safe_ticker = html.escape(active_ticker)
    safe_base = html.escape(base_ticker)
    mult_label = "3배" if is_leveraged else "1배"
    buy_badge_html = '<span class="buy-badge">매수</span>' if signal.get("is_buy") else ""

    base_close = signal.get("base_close")
    ma200 = signal.get("ma200")
    below_ma200 = bool(signal.get("below_ma200"))
    if ma200 is None or base_close is None:
        ma_box_cls = "status-box"
        ma_val_html = '<span style="color: #9CA3AF;">데이터 부족</span>'
        ma_sub_html = "200일선 계산 불가"
    elif below_ma200:
        ma_box_cls = "status-box status-box-met"
        ma_val_html = '<span style="color: #10B981;">충족 · 200일선 아래</span>'
        ma_sub_html = f"&#36;{base_close:,.2f} &lt; 200일선 &#36;{ma200:,.2f}"
    else:
        ma_box_cls = "status-box"
        ma_val_html = '<span style="color: #D1D5DB;">미충족 · 200일선 위</span>'
        ma_sub_html = f"&#36;{base_close:,.2f} &ge; 200일선 &#36;{ma200:,.2f}"

    sig_rsi = signal.get("rsi")
    rsi_oversold = bool(signal.get("rsi_oversold"))
    if sig_rsi is None:
        rsi_box_cls = "status-box"
        rsi_val_html = '<span style="color: #9CA3AF;">데이터 부족</span>'
        rsi_sub_html = "기준 30 이하"
    elif rsi_oversold:
        rsi_box_cls = "status-box status-box-met"
        rsi_val_html = f'<span style="color: #10B981;">충족 · 과매도 (RSI {sig_rsi:.1f})</span>'
        rsi_sub_html = "기준 30 이하"
    else:
        rsi_box_cls = "status-box"
        rsi_val_html = f'<span style="color: #D1D5DB;">미충족 · RSI {sig_rsi:.1f}</span>'
        rsi_sub_html = "기준 30 이하"

    _render_html(
        f"""
        <div class="hero-card">
            <div class="hero-top">
                <div class="hero-title-wrap">
                    <div class="hero-title">{safe_ticker}</div>
                    <span class="mult-tag">{mult_label}</span>
                    {buy_badge_html}
                </div>
                <div class="hero-price-box">
                    <div class="hero-price">&#36;{float(latest['Close']):,.2f}</div>
                    <div class="hero-change" style="color: {day_color};">
                        {day_arrow} {abs(day_diff):,.2f} ({day_pct:+.2f}%)
                    </div>
                    <div class="hero-date">{latest_date_str}</div>
                </div>
            </div>
            <div class="hero-badges">
                <div class="{ma_box_cls}">
                    <div class="status-label">1. 200일선 아래 ({safe_base} 1배)</div>
                    <div class="status-val">{ma_val_html}</div>
                    <div class="status-sub">{ma_sub_html}</div>
                </div>
                <div class="{rsi_box_cls}">
                    <div class="status-label">2. RSI 과매도 ({safe_base} 1배)</div>
                    <div class="status-val">{rsi_val_html}</div>
                    <div class="status-sub">{rsi_sub_html}</div>
                </div>
            </div>
        </div>
        """
    )


# =============================================================================
# 7. 메인 Streamlit 앱 실행부
# =============================================================================
def main() -> None:
    st.set_page_config(
        page_title="차트 분석기",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    palette = DARK_PALETTE

    # 상단: 제목 + ⚙️ 설정 팝오버 (글자 크기 · 이동평균선 · RSI · 색상 · 그리기 도구)
    top_left, top_right = st.columns([5, 1], vertical_alignment="center")
    with top_left:
        st.title("📈 차트")
    with top_right:
        with st.popover("⚙️ 설정", width="stretch"):
            font_choice = st.segmented_control(
                "글자 크기",
                options=["보통", "크게"],
                default="보통",
                selection_mode="single",
                required=True,
                key="ui_font",
            )
            korea_color_mode = st.toggle(
                "한국식 색상 (상승 빨강 / 하락 파랑)",
                value=True,
                key="adv_kr_color",
            )
            st.divider()
            ma_type = st.radio(
                "이동평균선",
                options=["SMA", "EMA"],
                horizontal=True,
                key="adv_ma_type",
            )
            default_windows = [5, 20, 60, 100, 200]
            ma_configs: List[Tuple[bool, int, str]] = []
            for idx, default_win in enumerate(default_windows):
                c_chk, c_num = st.columns([1, 1.3], vertical_alignment="center")
                with c_chk:
                    enabled = st.checkbox(
                        f"MA {idx + 1}",
                        value=True,
                        key=f"ma_on_{idx}",
                    )
                with c_num:
                    window = int(
                        st.number_input(
                            f"MA {idx + 1} 기간",
                            min_value=2,
                            max_value=300,
                            value=default_win,
                            step=1,
                            label_visibility="collapsed",
                            key=f"ma_win_{idx}",
                        )
                    )
                ma_configs.append((enabled, window, MA_COLORS[idx]))
            rsi_period = int(
                st.number_input(
                    "RSI 기간",
                    min_value=2,
                    max_value=50,
                    value=14,
                    step=1,
                    key="adv_rsi_period",
                )
            )
            st.divider()
            draw_color_map = {
                "노랑": "#FFD166",
                "파랑": "#38BDF8",
                "빨강": "#F04452",
                "초록": "#00C073",
                "흰색": "#FFFFFF",
            }
            draw_color_label = st.selectbox(
                "그리기 선 색상",
                options=list(draw_color_map.keys()),
                index=0,
                key="adv_draw_color",
            )
            draw_color = draw_color_map[draw_color_label]
            draw_width = int(st.slider("그리기 선 굵기", min_value=1, max_value=5, value=2, key="adv_draw_width"))

    large_text = font_choice == "크게"
    inject_dark_css(large_text)

    # 본문 상단: 왼쪽 = 종목 선택 컨트롤 / 오른쪽 = 공포·탐욕 지수
    ctrl_col, fg_col = st.columns([2.4, 1], gap="large")

    with ctrl_col:
        sector_options = list(TICKER_UNIVERSE.keys())
        selected_sector = st.pills(
            "종목",
            options=sector_options,
            default=sector_options[0],
            selection_mode="single",
            required=True,
            format_func=lambda s: f"{TICKER_UNIVERSE[s]['base']} · {TICKER_UNIVERSE[s]['lev']}",
            key="main_sector",
        )
        pair_info = TICKER_UNIVERSE[selected_sector or sector_options[0]]

        c_type, c_interval = st.columns([1, 1.4])
        with c_type:
            ticker_mode = st.segmented_control(
                "배수",
                options=["1배", "3배"],
                default="1배",
                selection_mode="single",
                required=True,
                format_func=lambda m: f"1배 {pair_info['base']}" if m == "1배" else f"3배 {pair_info['lev']}",
                key="main_type",
                width="stretch",
            )
        with c_interval:
            selected_interval_label = st.segmented_control(
                f"봉 (최근 {CHART_YEARS}년)",
                options=list(INTERVAL_MAP.keys()),
                default="일봉",
                selection_mode="single",
                required=True,
                key="main_interval",
                width="stretch",
            )

    with fg_col:
        today_key = datetime.now().strftime("%Y-%m-%d")
        fg_data = fetch_fear_and_greed(today_key)
        render_fear_greed_card(fg_data)

    render_fear_greed_expander(fg_data, large_text=large_text)

    is_leveraged = ticker_mode == "3배"
    active_ticker = pair_info["lev"] if is_leveraged else pair_info["base"]
    interval = INTERVAL_MAP[selected_interval_label or "일봉"]

    # 데이터 조회 및 지표 계산 (기간 30년 고정)
    max_ma = max((w for on, w, _ in ma_configs if on), default=60)
    with st.spinner(f"{active_ticker} 불러오는 중..."):
        full_df, display_start_dt = fetch_ohlcv(
            ticker=active_ticker,
            display_days=CHART_DAYS,
            interval=interval,
            max_ma_period=max_ma,
        )

    if full_df.empty:
        st.error(f"`{active_ticker}` 데이터를 불러오지 못했습니다.")
        return

    enriched_df = add_indicators(
        full_df,
        ma_configs=ma_configs,
        ma_type=ma_type,
        rsi_period=rsi_period,
    )
    view_df = enriched_df.loc[enriched_df.index >= display_start_dt].copy()
    if view_df.empty:
        view_df = enriched_df.tail(60).copy()

    if active_ticker == pair_info["base"] and interval == "1d":
        base_daily_df = full_df
    else:
        base_daily_df, _ = fetch_ohlcv(
            ticker=pair_info["base"],
            display_days=400,
            interval="1d",
            max_ma_period=200,
        )

    signal = evaluate_buy_signal(base_daily_df, rsi_period=rsi_period)

    render_hero_summary(
        active_ticker=active_ticker,
        base_ticker=pair_info["base"],
        is_leveraged=is_leveraged,
        view_df=view_df,
        signal=signal,
        korea_color_mode=korea_color_mode,
        palette=palette,
    )

    render_chart_legend_bar(view_df, ma_configs, korea_color_mode)

    fig = build_main_chart(
        df=view_df,
        ticker=active_ticker,
        ticker_label="",
        ma_configs=ma_configs,
        ma_type=ma_type,
        rsi_period=rsi_period,
        interval=interval,
        korea_color_mode=korea_color_mode,
        draw_color=draw_color,
        draw_width=draw_width,
        palette=palette,
        large_text=large_text,
    )
    chart_config = {
        "scrollZoom": True,
        "displaylogo": False,
        "editable": True,
        "modeBarButtonsToAdd": [
            "drawline",
            "drawopenpath",
            "drawrect",
            "drawcircle",
            "eraseshape",
        ],
        "toImageButtonOptions": {
            "format": "png",
            "filename": f"{active_ticker}_{selected_interval_label}_chart",
            "scale": 2,
        },
    }
    st.plotly_chart(fig, width="stretch", config=chart_config)


if __name__ == "__main__":
    main()

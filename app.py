from __future__ import annotations

import io
import itertools
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import brentq, minimize
from sklearn.covariance import LedoitWolf
import streamlit as st

# ==============================================================================
# CẤU HÌNH TRANG & CSS
# ==============================================================================
st.set_page_config(
    page_title="Tối ưu danh mục đầu tư | RSI + MACD → Minimum Variance",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.06), rgba(16, 185, 129, 0.04));
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }
    .hero-box {
        background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
        color: #f8fafc;
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }
    .hero-box h1 {
        font-size: 1.65rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-box p {
        margin: 0;
        color: #e2e8f0;
        font-size: 0.94rem;
        line-height: 1.5;
    }
    .badge {
        display: inline-block;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.45rem;
        margin-top: 0.55rem;
    }
    .badge-real {
        background-color: rgba(16, 185, 129, 0.22);
        color: #a7f3d0;
        border: 1px solid rgba(16, 185, 129, 0.5);
    }
    .badge-demo {
        background-color: rgba(245, 158, 11, 0.24);
        color: #fde68a;
        border: 1px solid rgba(245, 158, 11, 0.55);
    }
    .badge-info {
        background-color: rgba(255, 255, 255, 0.16);
        color: #f1f5f9;
        border: 1px solid rgba(255, 255, 255, 0.3);
    }
    .config-card {
        background: rgba(248, 250, 252, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.32);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 1rem;
    }
    .check-pass {
        color: #047857;
        font-weight: 600;
    }
    .check-fail {
        color: #b91c1c;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "HOSE_2020_2023.csv"
DEFAULT_OUTPUT_NAME = "RSI_MACD_Portfolio_Results.xlsx"
MACD_PRESETS: dict[str, tuple[int, int, int]] = {
    "12 / 26 / 9": (12, 26, 9),
    "8 / 21 / 5": (8, 21, 5),
    "5 / 13 / 4": (5, 13, 4),
    "10 / 30 / 9": (10, 30, 9),
}


# ==============================================================================
# CẤU TRÚC THAM SỐ (GIỐNG NOTEBOOK)
# ==============================================================================
@dataclass(frozen=True)
class Config:
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    rsi_min: float = 50.0
    rsi_max: float = 80.0
    weight_rsi: float = 0.5
    top_n: int = 5
    max_weight: float = 0.25
    lookback: int = 126


# ==============================================================================
# ĐỌC & CHUẨN BỊ DỮ LIỆU
# ==============================================================================
def make_demo() -> pd.DataFrame:
    """Sinh dữ liệu giả định giống hệt Cell 3 của notebook."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2017-01-02", "2023-12-29")
    tickers = [f"DEMO{i:02d}" for i in range(1, 16)]
    market = rng.normal(0.00025, 0.009, len(dates))
    frames = []
    for j, ticker in enumerate(tickers):
        phase = np.sin(np.arange(len(dates)) / 65 + j) * 0.0012
        r = market + phase + rng.normal(0.0002, 0.009 + j * 0.0004, len(dates))
        close = (15 + j) * np.exp(np.cumsum(r))
        op = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, len(dates)))
        frames.append(
            pd.DataFrame({"date": dates, "ticker": ticker, "Open": op, "Close": close})
        )
    return pd.concat(frames, ignore_index=True)


def prepare_data(
    raw: pd.DataFrame, date_format: str = "%m/%d/%Y", adjusted: bool = True
) -> pd.DataFrame:
    """Chuẩn hóa và kiểm tra nghiêm ngặt dữ liệu giá OHLCV."""
    df = raw.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()
    op, cl = ("adj_open", "adj_close") if adjusted else ("open", "close")
    required = ["date", "ticker", op, cl]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc trong CSV: {sorted(missing)}")
    if "volume" in df.columns:
        required.append("volume")
    df = df[required].rename(columns={op: "Open", cl: "Close", "volume": "Volume"})

    if "Volume" in df.columns:
        df["Volume"] = pd.to_numeric(df["Volume"], errors="raise")
        if (~np.isfinite(df["Volume"]) | (df["Volume"] < 0)).any():
            raise ValueError("Khối lượng (Volume) bị thiếu hoặc âm.")

    if date_format == "auto":
        df["date"] = pd.to_datetime(df["date"], format="mixed", errors="raise")
    else:
        df["date"] = pd.to_datetime(df["date"], format=date_format, errors="raise")

    if df["date"].isna().any() or df["ticker"].isna().any():
        raise ValueError("Thiếu giá trị ngày hoặc ticker.")

    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    if df["ticker"].eq("").any():
        raise ValueError("Có ticker rỗng trong dữ liệu.")

    for col in ["Open", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if (~np.isfinite(df[col]) | (df[col] <= 0)).any():
            raise ValueError(f"Giá {col} bị thiếu hoặc không hợp lệ (<= 0).")

    if df.duplicated(["date", "ticker"]).any():
        raise ValueError("Có cặp ngày/ticker trùng nhau; cần kiểm tra lại nguồn dữ liệu.")

    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def build_market_panels(data: pd.DataFrame) -> dict[str, Any]:
    """Chuyển dữ liệu dạng long sang các ma trận date × ticker."""
    closes = data.pivot(index="date", columns="ticker", values="Close").sort_index()
    opens = data.pivot(index="date", columns="ticker", values="Open").reindex_like(closes)
    volumes = (
        data.pivot(index="date", columns="ticker", values="Volume").reindex_like(closes)
        if "Volume" in data.columns
        else None
    )
    dates = closes.index
    returns = closes.pct_change(fill_method=None)
    month_end = dates.to_series().groupby(dates.to_period("M")).last()
    schedule = {
        dates[dates.get_loc(t) + 1]: t
        for t in month_end
        if dates.get_loc(t) + 1 < len(dates)
    }
    return {
        "data": data,
        "closes": closes,
        "opens": opens,
        "volumes": volumes,
        "dates": dates,
        "returns": returns,
        "schedule": schedule,
    }


@st.cache_data(show_spinner=False)
def load_default_csv(path_str: str, date_format: str, adjusted: bool) -> dict[str, Any]:
    raw = pd.read_csv(path_str, encoding="utf-8-sig", low_memory=False)
    data = prepare_data(raw, date_format=date_format, adjusted=adjusted)
    return build_market_panels(data)


@st.cache_data(show_spinner=False)
def load_uploaded_csv(
    file_bytes: bytes, date_format: str, adjusted: bool
) -> dict[str, Any]:
    raw = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig", low_memory=False)
    data = prepare_data(raw, date_format=date_format, adjusted=adjusted)
    return build_market_panels(data)


@st.cache_data(show_spinner=False)
def load_demo_data() -> dict[str, Any]:
    return build_market_panels(make_demo())


@st.cache_data(show_spinner=False)
def load_membership_csv(file_bytes: bytes) -> dict[pd.Timestamp, set[str]]:
    raw_members = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")
    raw_members.columns = raw_members.columns.astype(str).str.strip().str.lower()
    missing = {"date", "ticker"} - set(raw_members.columns)
    if missing:
        raise ValueError(f"File lịch sử thành viên thiếu cột: {sorted(missing)}")
    raw_members["date"] = pd.to_datetime(raw_members["date"], errors="raise")
    raw_members["ticker"] = raw_members["ticker"].astype(str).str.strip().str.upper()
    if raw_members["date"].isna().any() or raw_members["ticker"].eq("").any():
        raise ValueError("File lịch sử thành viên có giá trị trống.")
    return {day: set(g["ticker"]) for day, g in raw_members.groupby("date")}


# ==============================================================================
# LÕI THUẬT TOÁN: RSI + MACD → TOP 5 → MINIMUM VARIANCE → BACKTEST
# ==============================================================================
def allowed_at(
    day: pd.Timestamp,
    closes_cols: pd.Index,
    membership: dict[pd.Timestamp, set[str]] | None,
) -> set[str]:
    if membership is None:
        return set(closes_cols)
    known = [d for d in membership if d <= day]
    return membership[max(known)] if known else set()


def compute_indicators(price_panel: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    if not (0 < cfg.macd_fast < cfg.macd_slow and cfg.rsi_period > 0 and cfg.macd_signal > 0):
        raise ValueError("Chu kỳ chỉ báo không hợp lệ (cần 0 < macd_fast < macd_slow).")
    delta = price_panel.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_up = gains.ewm(
        alpha=1.0 / cfg.rsi_period, adjust=False, min_periods=cfg.rsi_period
    ).mean()
    avg_down = losses.ewm(
        alpha=1.0 / cfg.rsi_period, adjust=False, min_periods=cfg.rsi_period
    ).mean()
    rsi = 100.0 - 100.0 / (1.0 + avg_up / avg_down)
    rsi = rsi.mask((avg_up == 0) & (avg_down == 0), 50.0)

    fast = price_panel.ewm(
        span=cfg.macd_fast, adjust=False, min_periods=cfg.macd_fast
    ).mean()
    slow = price_panel.ewm(
        span=cfg.macd_slow, adjust=False, min_periods=cfg.macd_slow
    ).mean()
    macd = fast - slow
    signal = macd.ewm(
        span=cfg.macd_signal, adjust=False, min_periods=cfg.macd_signal
    ).mean()
    hist = macd - signal
    return {
        "rsi": rsi,
        "macd": macd,
        "signal": signal,
        "hist": hist,
        "hist_norm": hist / price_panel,
    }


def select_stocks(
    day: pd.Timestamp,
    cfg: Config,
    ind: dict[str, pd.DataFrame],
    closes: pd.DataFrame,
    returns: pd.DataFrame,
    membership: dict[pd.Timestamp, set[str]] | None,
) -> pd.DataFrame:
    if cfg.top_n != 5 or not (0.0 <= cfg.weight_rsi <= 1.0):
        raise ValueError("Top N phải là 5; trọng số RSI phải thuộc [0, 1].")
    frame = pd.DataFrame({k: v.loc[day] for k, v in ind.items()})
    frame["close"] = closes.loc[day]
    past = returns.loc[:day].tail(cfg.lookback)
    enough = (
        past.notna().all()
        if len(past) == cfg.lookback
        else pd.Series(False, index=closes.columns)
    )
    frame = frame.loc[frame.index.isin(allowed_at(day, closes.columns, membership))]
    frame = frame.loc[
        frame["rsi"].between(cfg.rsi_min, cfg.rsi_max)
        & frame["hist"].gt(0)
        & frame["close"].notna()
        & enough.reindex(frame.index, fill_value=False)
    ].copy()
    frame["rank_rsi"] = frame["rsi"].rank(pct=True)
    frame["rank_macd"] = frame["hist_norm"].rank(pct=True)
    frame["score"] = cfg.weight_rsi * frame["rank_rsi"] + (1.0 - cfg.weight_rsi) * frame["rank_macd"]
    frame = frame.rename_axis("ticker").reset_index()
    return frame.sort_values(["score", "ticker"], ascending=[False, True]).head(cfg.top_n)


def optimize_weights(
    day: pd.Timestamp,
    selected: pd.DataFrame,
    cfg: Config,
    returns: pd.DataFrame,
    method: str = "min_variance",
) -> pd.Series:
    names = selected["ticker"].tolist()
    if not (0.0 < cfg.max_weight <= 1.0):
        raise ValueError("max_weight phải thuộc (0, 1].")
    if not names:
        return pd.Series(dtype=float)

    n = len(names)
    invested = min(1.0, n * cfg.max_weight)
    initial = np.full(n, invested / n)
    if method == "equal" or n == 1:
        return pd.Series(initial, index=names)
    if method != "min_variance":
        raise ValueError(f"Phương pháp không được hỗ trợ: {method}")

    r = returns.loc[:day, names].tail(cfg.lookback)
    if len(r) != cfg.lookback or r.isna().any().any():
        raise ValueError("Thiếu dữ liệu để ước lượng ma trận hiệp phương sai.")

    cov = LedoitWolf().fit(r.to_numpy()).covariance_
    scale = max(float(np.trace(cov) / n), 1e-12)
    cov = cov / scale

    if np.isclose(invested, n * cfg.max_weight):
        return pd.Series(initial, index=names)

    sol = minimize(
        lambda w: w @ cov @ w,
        initial,
        jac=lambda w: 2.0 * cov @ w,
        method="SLSQP",
        bounds=[(0.0, cfg.max_weight)] * n,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - invested,
                "jac": lambda w: np.ones(n),
            }
        ],
        options={"ftol": 1e-11, "maxiter": 500},
    )
    if not sol.success or not np.isfinite(sol.x).all():
        raise RuntimeError(f"Tối ưu Minimum Variance thất bại: {sol.message}")
    w = sol.x
    if (
        abs(w.sum() - invested) > 1e-7
        or (w < -1e-8).any()
        or (w > cfg.max_weight + 1e-7).any()
    ):
        raise RuntimeError("Nghiệm tỷ trọng vi phạm ràng buộc.")
    return pd.Series(w, index=names)


def portfolio_backtest(
    cfg: Config,
    start: pd.Timestamp,
    end: pd.Timestamp,
    market: dict[str, Any],
    indicator_cache: dict[tuple[int, int, int, int], dict[str, pd.DataFrame]],
    membership: dict[pd.Timestamp, set[str]] | None,
    initial_cash: float,
    cost_rate: float,
    method: str = "min_variance",
    keep_details: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not (0.0 <= cost_rate < 1.0):
        raise ValueError("COST_RATE phải nằm trong [0, 1).")

    closes = market["closes"]
    opens = market["opens"]
    volumes = market["volumes"]
    dates = market["dates"]
    returns = market["returns"]
    schedule = market["schedule"]

    ind_key = (cfg.rsi_period, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    if ind_key not in indicator_cache:
        indicator_cache[ind_key] = compute_indicators(closes, cfg)
    ind = indicator_cache[ind_key]

    cash = float(initial_cash)
    holdings = pd.Series(dtype=float)
    daily: list[dict[str, Any]] = []
    rebals: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    period = dates[(dates >= start_ts) & (dates <= end_ts)]
    if not len(period):
        raise ValueError("Kỳ đánh giá rỗng.")

    for day in period:
        day_cost = 0.0
        blocked = (
            day in schedule
            and volumes is not None
            and len(holdings) > 0
            and volumes.loc[day].reindex(holdings.index).fillna(0).le(0).any()
        )
        if day in schedule and not blocked:
            signal_day = schedule[day]
            selected = select_stocks(signal_day, cfg, ind, closes, returns, membership)
            weights = optimize_weights(signal_day, selected, cfg, returns, method)
            op = opens.loc[day]
            if op.reindex(holdings.index).isna().any():
                raise ValueError(
                    f"Thiếu giá Open của mã đang nắm giữ vào ngày {day.date()}; kiểm tra dữ liệu."
                )
            unavailable = op.reindex(weights.index).isna()
            if volumes is not None:
                unavailable |= volumes.loc[day].reindex(weights.index).fillna(0).le(0)
            missing_buy = weights.index[unavailable]
            if len(missing_buy):
                weights.loc[missing_buy] = 0.0

            all_names = holdings.index.union(weights.index)
            old_value = holdings.reindex(all_names, fill_value=0.0) * op.reindex(
                all_names
            ).fillna(0.0)
            w = weights.reindex(all_names, fill_value=0.0)
            before = cash + old_value.sum()
            if before <= 0:
                raise RuntimeError("Equity không dương.")

            def balance(net: float) -> float:
                return float(net + cost_rate * (net * w - old_value).abs().sum() - before)

            net = float(brentq(balance, 0.0, before)) if cost_rate > 0 else float(before)
            target = net * w
            trade_values = target - old_value
            day_cost = float(cost_rate * trade_values.abs().sum())
            cash = float(before - day_cost - target.sum())
            if cash < -1e-5:
                raise RuntimeError("Tiền mặt âm sau khi cân bằng chi phí.")
            cash = max(cash, 0.0)
            active = target[target > 1e-9]
            holdings = active / op.reindex(active.index)

            if keep_details:
                scores = (
                    selected.set_index("ticker")["score"]
                    if not selected.empty
                    else pd.Series(dtype=float)
                )
                for ticker in all_names:
                    rebals.append(
                        {
                            "signal_date": signal_day,
                            "execution_date": day,
                            "ticker": ticker,
                            "score": scores.get(ticker, np.nan),
                            "prior_weight": float(old_value[ticker] / before),
                            "target_weight": float(w[ticker]),
                            "method": method,
                            "cash_weight": float(cash / net),
                            "unfilled_buy": bool(ticker in missing_buy),
                        }
                    )
                    if abs(trade_values[ticker]) > 1e-9:
                        qty = abs(trade_values[ticker]) / op[ticker]
                        trades.append(
                            {
                                "date": day,
                                "signal_date": signal_day,
                                "ticker": ticker,
                                "side": "BUY" if trade_values[ticker] > 0 else "SELL",
                                "value": float(abs(trade_values[ticker])),
                                "open_price": float(op[ticker]),
                                "quantity": float(qty),
                                "cost": float(abs(trade_values[ticker]) * cost_rate),
                                "method": method,
                            }
                        )
                if not len(all_names):
                    rebals.append(
                        {
                            "signal_date": signal_day,
                            "execution_date": day,
                            "ticker": "CASH",
                            "score": np.nan,
                            "prior_weight": 0.0,
                            "target_weight": 1.0,
                            "cash_weight": 1.0,
                            "method": method,
                            "unfilled_buy": False,
                        }
                    )
            turnover = float(trade_values.abs().sum() / before)
        else:
            turnover = 0.0
            if blocked and keep_details:
                rebals.append(
                    {
                        "signal_date": schedule[day],
                        "execution_date": day,
                        "ticker": "BLOCKED",
                        "method": method,
                        "reason": "Held stock volume = 0; rebalance skipped",
                    }
                )

        marks = closes.loc[day].reindex(holdings.index)
        if marks.isna().any():
            raise ValueError(
                f"Thiếu giá Close của mã đang nắm giữ vào ngày {day.date()}; kiểm tra dữ liệu."
            )
        equity = float(cash + (holdings * marks).sum())
        daily.append(
            {
                "date": day,
                "equity": equity,
                "cash": cash,
                "cost": day_cost,
                "turnover": turnover,
                "holdings": int(len(holdings)),
                "blocked_rebalance": bool(blocked),
            }
        )

    curve = pd.DataFrame(daily).set_index("date")
    curve["return"] = curve["equity"].pct_change()
    curve.iloc[0, curve.columns.get_loc("return")] = (
        curve["equity"].iloc[0] / initial_cash - 1.0
    )
    peak = curve["equity"].cummax().clip(lower=initial_cash)
    curve["drawdown"] = curve["equity"] / peak - 1.0
    return curve, pd.DataFrame(rebals), pd.DataFrame(trades)


def compute_metrics(
    curve: pd.DataFrame, initial_cash: float, risk_free_annual: float
) -> dict[str, Any]:
    r = curve["return"]
    excess = r - ((1.0 + risk_free_annual) ** (1.0 / 252.0) - 1.0)
    sigma = r.std(ddof=1)
    sharpe = np.sqrt(252.0) * excess.mean() / sigma if sigma > 0 else np.nan
    total = curve["equity"].iloc[-1] / initial_cash - 1.0
    return {
        "Return": float(total),
        "CAGR": float((1.0 + total) ** (252.0 / len(curve)) - 1.0),
        "Volatility": float(sigma * np.sqrt(252.0)) if np.isfinite(sigma) else np.nan,
        "Sharpe": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "MaxDrawdown": float(curve["drawdown"].min()),
        "TotalCost": float(curve["cost"].sum()),
        "TotalTurnover": float(curve["turnover"].sum()),
        "AvgHoldings": float(curve["holdings"].mean()),
        "InvestedDays": int(curve["holdings"].gt(0).sum()),
        "BlockedRebalances": int(curve["blocked_rebalance"].sum()),
    }


def generate_configs(
    base_cfg: Config, grid_dict: dict[str, list[Any]], run_grid_search: bool
) -> list[Config]:
    configs = [base_cfg]
    seen = {base_cfg}
    if run_grid_search:
        keys = list(grid_dict.keys())
        for values in itertools.product(*(grid_dict[k] for k in keys)):
            p = dict(zip(keys, values))
            fast, slow, signal = p.pop("macd_tuple")
            c = replace(base_cfg, macd_fast=fast, macd_slow=slow, macd_signal=signal, **p)
            if c not in seen:
                seen.add(c)
                configs.append(c)
    return configs


def compute_split_dates(
    dates: pd.DatetimeIndex,
    base_cfg: Config,
    grid_lookbacks: list[int],
    train_ratio: float,
) -> tuple[int, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    max_lb = max(grid_lookbacks) if grid_lookbacks else base_cfg.lookback
    warmup = max(252, base_cfg.lookback + 1, max_lb + 1)
    if len(dates) < warmup + 126:
        raise ValueError(
            f"Dữ liệu quá ngắn ({len(dates)} phiên); cần tối thiểu {warmup + 126} phiên để warm-up và kiểm định."
        )
    evaluation_dates = dates[warmup:]
    months = evaluation_dates.to_period("M").unique()
    split = int(len(months) * train_ratio)
    if not (2 <= split <= len(months) - 2):
        raise ValueError("Không đủ số tháng để chia Training / Test theo tỷ lệ đã chọn.")
    train_start = evaluation_dates[0]
    train_end = evaluation_dates[evaluation_dates.to_period("M") == months[split - 1]][-1]
    test_start = evaluation_dates[evaluation_dates.to_period("M") == months[split]][0]
    test_end = evaluation_dates[-1]
    return warmup, train_start, train_end, test_start, test_end


def run_integrity_checks(
    best_cfg: Config,
    test_start: pd.Timestamp,
    test_curve: pd.DataFrame,
    test_rebals: pd.DataFrame,
    train_trades: pd.DataFrame,
    test_trades: pd.DataFrame,
    equal_trades: pd.DataFrame,
    volumes: pd.DataFrame | None,
) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []

    c1 = bool(test_curve.index.min() >= test_start)
    checks.append(
        ("Test bắt đầu đúng sau biên chia Training/Test", c1, f"min={test_curve.index.min().date()}")
    )

    c2 = bool((test_curve["cash"] >= -1e-6).all())
    checks.append(
        ("Tiền mặt không âm trong toàn bộ kỳ Test", c2, f"min cash={test_curve['cash'].min():,.2f}")
    )

    c3 = bool((test_curve["holdings"] <= 5).all())
    checks.append(
        ("Số lượng cổ phiếu nắm giữ ≤ 5 mỗi ngày", c3, f"max={int(test_curve['holdings'].max())}")
    )

    if not test_rebals.empty:
        c4 = bool((test_rebals["signal_date"] < test_rebals["execution_date"]).all())
        checks.append(
            ("Không look-ahead bias (signal_date < execution_date)", c4, f"{len(test_rebals)} bản ghi")
        )
        noncash = test_rebals[~test_rebals["ticker"].isin(["CASH", "BLOCKED"])]
        if not noncash.empty:
            c5 = bool((noncash["target_weight"] <= best_cfg.max_weight + 1e-6).all())
            checks.append(
                (
                    f"Tỷ trọng mỗi mã ≤ trần ({best_cfg.max_weight * 100:.0f}%)",
                    c5,
                    f"max={noncash['target_weight'].max() * 100:.2f}%",
                )
            )
            max_err = max(
                abs(g["target_weight"].sum() + g["cash_weight"].iloc[0] - 1.0)
                for _, g in noncash.groupby("execution_date")
            )
            c6 = bool(max_err < 1e-6)
            checks.append(
                ("Tổng tỷ trọng cổ phiếu + tiền mặt = 100%", c6, f"sai số tối đa={max_err:.2e}")
            )

    if volumes is not None:
        all_ok = True
        total_trades = 0
        for logs in [train_trades, test_trades, equal_trades]:
            if not logs.empty:
                total_trades += len(logs)
                if not all(volumes.at[row.date, row.ticker] > 0 for row in logs.itertuples()):
                    all_ok = False
        checks.append(
            ("Không khớp lệnh vào phiên có volume = 0", all_ok, f"đã kiểm tra {total_trades} lệnh")
        )

    return checks


def build_excel_bytes(results: dict[str, Any]) -> bytes:
    """Tạo file Excel 12 sheet giống hệt Cell 14 của notebook."""
    best_cfg: Config = results["best_cfg"]
    config_table = pd.DataFrame(
        [
            {
                **asdict(best_cfg),
                "demo": results["is_demo"],
                "initial_cash": results["initial_cash"],
                "cost_rate": results["cost_rate"],
                "risk_free": results["risk_free_annual"],
                "train_start": results["train_start"],
                "train_end": results["train_end"],
                "test_start": results["test_start"],
                "test_end": results["test_end"],
                "membership_history": results["has_membership"],
            }
        ]
    )
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        results["summary"].to_excel(writer, sheet_name="Summary")
        config_table.to_excel(writer, sheet_name="Config", index=False)
        results["grid_results"].replace([np.inf, -np.inf], np.nan).to_excel(
            writer, sheet_name="Training_Grid", index=False
        )
        results["train_curve"].to_excel(writer, sheet_name="Train_Equity")
        results["test_curve"].to_excel(writer, sheet_name="Test_Equity")
        results["equal_curve"].to_excel(writer, sheet_name="Equal_Equity")
        results["test_rebals"].to_excel(writer, sheet_name="Test_Weights", index=False)
        results["test_trades"].to_excel(writer, sheet_name="Test_Trades", index=False)
        results["train_rebals"].to_excel(writer, sheet_name="Train_Weights", index=False)
        results["train_trades"].to_excel(writer, sheet_name="Train_Trades", index=False)
        results["equal_rebals"].to_excel(writer, sheet_name="Equal_Weights", index=False)
        results["equal_trades"].to_excel(writer, sheet_name="Equal_Trades", index=False)
    return buf.getvalue()


def run_full_pipeline(
    market: dict[str, Any],
    membership: dict[pd.Timestamp, set[str]] | None,
    base_cfg: Config,
    grid_dict: dict[str, list[Any]],
    run_grid_search: bool,
    initial_cash: float,
    cost_rate: float,
    risk_free_annual: float,
    train_ratio: float,
    is_demo: bool,
    progress_bar: Any = None,
    status_text: Any = None,
) -> dict[str, Any]:
    grid_lookbacks = grid_dict["lookback"] if run_grid_search else [base_cfg.lookback]
    warmup, train_start, train_end, test_start, test_end = compute_split_dates(
        market["dates"], base_cfg, grid_lookbacks, train_ratio
    )

    indicator_cache: dict[tuple[int, int, int, int], dict[str, pd.DataFrame]] = {}
    configs = generate_configs(base_cfg, grid_dict, run_grid_search)

    search_rows: list[dict[str, Any]] = []
    best_cfg: Config | None = None
    best_score = -np.inf

    for i, cfg in enumerate(configs, 1):
        if status_text is not None:
            status_text.caption(
                f"Đang chạy Grid Search trên Training: **{i}/{len(configs)}** cấu hình "
                f"| Best Sharpe hiện tại: **{best_score:.4f}**"
                if np.isfinite(best_score)
                else f"Đang chạy Grid Search trên Training: **{i}/{len(configs)}** cấu hình..."
            )
        curve, _, _ = portfolio_backtest(
            cfg=cfg,
            start=train_start,
            end=train_end,
            market=market,
            indicator_cache=indicator_cache,
            membership=membership,
            initial_cash=initial_cash,
            cost_rate=cost_rate,
            method="min_variance",
            keep_details=False,
        )
        m = compute_metrics(curve, initial_cash, risk_free_annual)
        score = m["Sharpe"] if m["InvestedDays"] > 0 and np.isfinite(m["Sharpe"]) else -np.inf
        search_rows.append({**asdict(cfg), **m, "objective": score})
        if score > best_score:
            best_cfg, best_score = cfg, score
        if progress_bar is not None:
            progress_bar.progress(i / len(configs))

    if best_cfg is None:
        raise RuntimeError(
            "Không có cấu hình nào có Sharpe hợp lệ trên Training (không phát sinh đầu tư)."
        )

    grid_results = pd.DataFrame(search_rows).sort_values("objective", ascending=False).reset_index(drop=True)

    if status_text is not None:
        status_text.caption("Đang chạy backtest chi tiết cho Training, Test Min Variance và Test Equal Weight...")

    train_curve, train_rebals, train_trades = portfolio_backtest(
        best_cfg, train_start, train_end, market, indicator_cache, membership,
        initial_cash, cost_rate, "min_variance", True,
    )
    test_curve, test_rebals, test_trades = portfolio_backtest(
        best_cfg, test_start, test_end, market, indicator_cache, membership,
        initial_cash, cost_rate, "min_variance", True,
    )
    equal_curve, equal_rebals, equal_trades = portfolio_backtest(
        best_cfg, test_start, test_end, market, indicator_cache, membership,
        initial_cash, cost_rate, "equal", True,
    )

    summary = pd.DataFrame(
        {
            "Training Min Variance": compute_metrics(train_curve, initial_cash, risk_free_annual),
            "Test Min Variance": compute_metrics(test_curve, initial_cash, risk_free_annual),
            "Test Equal Weight": compute_metrics(equal_curve, initial_cash, risk_free_annual),
        }
    ).T

    checks = run_integrity_checks(
        best_cfg=best_cfg,
        test_start=test_start,
        test_curve=test_curve,
        test_rebals=test_rebals,
        train_trades=train_trades,
        test_trades=test_trades,
        equal_trades=equal_trades,
        volumes=market["volumes"],
    )

    return {
        "best_cfg": best_cfg,
        "grid_results": grid_results,
        "train_curve": train_curve,
        "train_rebals": train_rebals,
        "train_trades": train_trades,
        "test_curve": test_curve,
        "test_rebals": test_rebals,
        "test_trades": test_trades,
        "equal_curve": equal_curve,
        "equal_rebals": equal_rebals,
        "equal_trades": equal_trades,
        "summary": summary,
        "checks": checks,
        "warmup": warmup,
        "train_start": train_start,
        "train_end": train_end,
        "test_start": test_start,
        "test_end": test_end,
        "initial_cash": initial_cash,
        "cost_rate": cost_rate,
        "risk_free_annual": risk_free_annual,
        "train_ratio": train_ratio,
        "is_demo": is_demo,
        "has_membership": bool(membership),
        "n_configs": len(configs),
    }


def format_summary_table(summary: pd.DataFrame) -> pd.DataFrame:
    df = summary.copy()
    return pd.DataFrame(
        {
            "Return (%)": (df["Return"] * 100).round(2),
            "CAGR (%)": (df["CAGR"] * 100).round(2),
            "Volatility (%)": (df["Volatility"] * 100).round(2),
            "Sharpe": df["Sharpe"].round(4),
            "Max Drawdown (%)": (df["MaxDrawdown"] * 100).round(2),
            "Tổng phí": df["TotalCost"].round(2),
            "Total Turnover": df["TotalTurnover"].round(2),
            "Số mã TB": df["AvgHoldings"].round(2),
            "Ngày đầu tư": df["InvestedDays"].astype(int),
            "Lần hoãn (vol=0)": df["BlockedRebalances"].astype(int),
        },
        index=df.index,
    )


def get_rebalance_weight_matrix(rebals: pd.DataFrame) -> pd.DataFrame:
    """Chuyển nhật ký tái cân bằng sang bảng date × (tickers + CASH)."""
    if rebals.empty:
        return pd.DataFrame()
    completed = rebals[rebals["ticker"].ne("BLOCKED")].copy()
    if completed.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for exec_date, grp in completed.groupby("execution_date"):
        entry: dict[str, Any] = {"execution_date": exec_date}
        if (grp["ticker"] == "CASH").all():
            entry["CASH"] = 1.0
        else:
            for r in grp.itertuples():
                if r.ticker != "CASH":
                    entry[r.ticker] = float(r.target_weight)
            entry["CASH"] = float(grp["cash_weight"].iloc[0])
        rows.append(entry)
    mat = pd.DataFrame(rows).set_index("execution_date").fillna(0.0).sort_index()
    # Loại bỏ các cột toàn 0
    mat = mat.loc[:, mat.abs().sum() > 1e-8]
    return mat


# ==============================================================================
# GIAO DIỆN SIDEBAR
# ==============================================================================
with st.sidebar:
    st.markdown("## ⚙️ Cấu hình nghiên cứu")

    st.markdown("### 1. Nguồn dữ liệu")
    source_options = []
    if DEFAULT_CSV_PATH.exists():
        source_options.append("HOSE_2020_2023.csv (mặc định)")
    source_options.extend(["Tải file CSV lên", "Dữ liệu giả định (Demo)"])
    data_source = st.radio("Chọn dữ liệu", source_options, index=0)

    uploaded_csv = None
    if data_source == "Tải file CSV lên":
        uploaded_csv = st.file_uploader(
            "Tải CSV giá cổ phiếu (date, ticker, open/close hoặc adj_open/adj_close)",
            type=["csv"],
        )

    is_demo_mode = data_source == "Dữ liệu giả định (Demo)"
    date_format = "%m/%d/%Y"
    use_adjusted = True
    if not is_demo_mode:
        c_fmt, c_adj = st.columns([1.2, 1])
        with c_fmt:
            date_format = st.selectbox(
                "Định dạng ngày",
                ["%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y", "auto"],
                index=0,
            )
        with c_adj:
            st.write("")
            use_adjusted = st.checkbox("Giá điều chỉnh", value=True, help="Dùng adj_open / adj_close")

    with st.expander("Lịch sử thành viên Universe (tùy chọn)"):
        uploaded_membership = st.file_uploader(
            "CSV date,ticker (mỗi ngày là snapshot đầy đủ)",
            type=["csv"],
            key="membership_uploader",
        )

    st.markdown("### 2. Tài khoản & Backtest")
    initial_cash = float(
        st.number_input(
            "Vốn ban đầu (cùng đơn vị giá)",
            min_value=10_000.0,
            max_value=1_000_000_000.0,
            value=1_000_000.0,
            step=100_000.0,
            format="%.0f",
        )
    )
    cost_rate_pct = st.number_input(
        "Phí giao dịch mỗi chiều (%)",
        min_value=0.0,
        max_value=5.0,
        value=0.15,
        step=0.01,
        format="%.2f",
    )
    cost_rate = cost_rate_pct / 100.0
    rf_pct = st.number_input(
        "Lãi suất phi rủi ro năm (%)",
        min_value=0.0,
        max_value=20.0,
        value=0.0,
        step=0.5,
        format="%.2f",
    )
    risk_free_annual = rf_pct / 100.0
    train_ratio = st.slider(
        "Tỷ lệ giai đoạn Training",
        min_value=0.50,
        max_value=0.85,
        value=0.70,
        step=0.05,
    )

    st.markdown("### 3. Tham số cơ sở (BASE)")
    st.caption("Quy ước V1: Top **5** mã tối đa, tái cân bằng **hàng tháng**.")
    c1, c2 = st.columns(2)
    with c1:
        rsi_period = int(st.number_input("RSI period", min_value=2, max_value=60, value=14, step=1))
        macd_fast = int(st.number_input("MACD fast", min_value=2, max_value=50, value=12, step=1))
        rsi_min = float(st.number_input("RSI tối thiểu", min_value=0.0, max_value=95.0, value=50.0, step=1.0))
        weight_rsi = float(
            st.slider("Trọng số RSI", min_value=0.0, max_value=1.0, value=0.5, step=0.05)
        )
    with c2:
        lookback = int(st.number_input("Lookback (phiên)", min_value=20, max_value=252, value=126, step=7))
        macd_slow = int(st.number_input("MACD slow", min_value=5, max_value=100, value=26, step=1))
        rsi_max = float(st.number_input("RSI tối đa", min_value=5.0, max_value=100.0, value=80.0, step=1.0))
        max_weight_pct = int(
            st.slider("Trần tỷ trọng/mã (%)", min_value=10, max_value=100, value=25, step=5)
        )
    macd_signal = int(st.number_input("MACD signal", min_value=2, max_value=30, value=9, step=1))

    base_cfg = Config(
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        rsi_min=rsi_min,
        rsi_max=rsi_max,
        weight_rsi=weight_rsi,
        top_n=5,
        max_weight=max_weight_pct / 100.0,
        lookback=lookback,
    )

    st.markdown("### 4. Tối ưu tham số (Grid Search)")
    run_grid_search = st.checkbox("Chạy Grid Search trên Training", value=True)

    with st.expander("Tùy chỉnh không gian Grid", expanded=False):
        grid_rsi = st.multiselect(
            "RSI period",
            options=[7, 10, 14, 21],
            default=[10, 14],
            disabled=not run_grid_search,
        )
        grid_macd_labels = st.multiselect(
            "MACD (fast / slow / signal)",
            options=list(MACD_PRESETS.keys()),
            default=["12 / 26 / 9", "8 / 21 / 5"],
            disabled=not run_grid_search,
        )
        grid_w_rsi = st.multiselect(
            "Trọng số RSI",
            options=[0.2, 0.3, 0.5, 0.7, 0.8],
            default=[0.3, 0.5, 0.7],
            disabled=not run_grid_search,
        )
        grid_max_w = st.multiselect(
            "Trần tỷ trọng mỗi mã",
            options=[0.20, 0.25, 0.30, 0.35],
            default=[0.20, 0.30],
            disabled=not run_grid_search,
        )
        grid_lookback = st.multiselect(
            "Lookback (phiên)",
            options=[42, 63, 126, 189],
            default=[63, 126],
            disabled=not run_grid_search,
        )

    grid_dict: dict[str, list[Any]] = {
        "rsi_period": grid_rsi or [base_cfg.rsi_period],
        "macd_tuple": [MACD_PRESETS[lbl] for lbl in grid_macd_labels]
        if grid_macd_labels
        else [(base_cfg.macd_fast, base_cfg.macd_slow, base_cfg.macd_signal)],
        "weight_rsi": grid_w_rsi or [base_cfg.weight_rsi],
        "max_weight": grid_max_w or [base_cfg.max_weight],
        "lookback": grid_lookback or [base_cfg.lookback],
    }

    planned_configs = generate_configs(base_cfg, grid_dict, run_grid_search)
    st.caption(f"Tổng số cấu hình sẽ đánh giá: **{len(planned_configs)}** (đã gồm BASE)")

    run_clicked = st.button("🚀 Chạy tối ưu & Backtest", type="primary", use_container_width=True)


# ==============================================================================
# NẠP DỮ LIỆU & KIỂM TRA HỢP LỆ
# ==============================================================================
market: dict[str, Any] | None = None
data_label = ""
data_sig = ""

try:
    if is_demo_mode:
        market = load_demo_data()
        data_label = "DEMO (dữ liệu giả định)"
        data_sig = "demo"
    elif data_source == "HOSE_2020_2023.csv (mặc định)":
        market = load_default_csv(str(DEFAULT_CSV_PATH), date_format, use_adjusted)
        data_label = "HOSE_2020_2023.csv"
        data_sig = f"default:{date_format}:{use_adjusted}:{DEFAULT_CSV_PATH.stat().st_size}"
    else:
        if uploaded_csv is None:
            st.markdown(
                """
                <div class="hero-box">
                    <h1>📈 Tối Ưu Hóa Danh Mục Đầu Tư — RSI + MACD → Minimum Variance</h1>
                    <p>Hãy tải lên một file CSV giá cổ phiếu ở thanh bên trái (hoặc chuyển sang dữ liệu mặc định / Demo) để bắt đầu.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.info(
                "CSV cần có các cột: `date`, `ticker`, `open`, `close` (hoặc `adj_open`, `adj_close`). "
                "Cột `volume` là tùy chọn (khuyến nghị để loại bỏ khớp lệnh vào phiên không giao dịch)."
            )
            st.stop()
        file_bytes = uploaded_csv.getvalue()
        market = load_uploaded_csv(file_bytes, date_format, use_adjusted)
        data_label = uploaded_csv.name
        data_sig = f"upload:{uploaded_csv.name}:{len(file_bytes)}:{date_format}:{use_adjusted}"

    membership: dict[pd.Timestamp, set[str]] | None = None
    mem_sig = "none"
    if uploaded_membership is not None:
        m_bytes = uploaded_membership.getvalue()
        membership = load_membership_csv(m_bytes)
        mem_sig = f"mem:{uploaded_membership.name}:{len(m_bytes)}"
except Exception as exc:
    st.error(f"❌ Lỗi đọc hoặc kiểm tra dữ liệu: {exc}")
    st.stop()

# Kiểm tra tham số hợp lệ
if base_cfg.macd_fast >= base_cfg.macd_slow:
    st.error("❌ Tham số không hợp lệ: `MACD fast` phải nhỏ hơn `MACD slow`.")
    st.stop()
if base_cfg.rsi_min >= base_cfg.rsi_max:
    st.error("❌ Tham số không hợp lệ: `RSI tối thiểu` phải nhỏ hơn `RSI tối đa`.")
    st.stop()

# Header chính
n_sessions = len(market["dates"])
n_tickers = market["closes"].shape[1]
vol_zero_count = (
    int(market["volumes"].eq(0).sum().sum()) if market["volumes"] is not None else None
)
date_min = market["dates"].min().strftime("%d/%m/%Y")
date_max = market["dates"].max().strftime("%d/%m/%Y")

badge_html = (
    '<span class="badge badge-demo">⚠️ DEMO DATA</span>'
    if is_demo_mode
    else f'<span class="badge badge-real">● {data_label}</span>'
)
mem_badge = (
    '<span class="badge badge-info">Có lịch sử thành viên</span>'
    if membership
    else '<span class="badge badge-info">Không có lịch sử thành viên</span>'
)
st.markdown(
    f"""
    <div class="hero-box">
        <h1>📈 Tối Ưu Danh Mục Đầu Tư: RSI + MACD → Top 5 → Minimum Variance</h1>
        <p>Tái cân bằng hàng tháng · Tối ưu Ledoit–Wolf Minimum Variance có trần tỷ trọng · Kiểm định ngoài mẫu (Out-of-Sample) · Đối chứng Equal Weight</p>
        {badge_html}
        <span class="badge badge-info">{n_tickers} mã × {n_sessions:,} phiên</span>
        <span class="badge badge-info">{date_min} → {date_max}</span>
        {mem_badge}
    </div>
    """,
    unsafe_allow_html=True,
)

if membership is None and not is_demo_mode:
    st.caption(
        "💡 Lưu ý: Không có file lịch sử thành viên Universe — danh mục sử dụng các mã có dữ liệu tại từng thời điểm (có thể tồn tại survivorship bias từ nguồn CSV)."
    )

# ==============================================================================
# QUẢN LÝ TRẠNG THÁI & CHẠY PIPELINE
# ==============================================================================
params_sig = json.dumps(
    {
        "data": data_sig,
        "mem": mem_sig,
        "base": asdict(base_cfg),
        "grid": {
            k: [list(v) if isinstance(v, tuple) else v for v in vals]
            for k, vals in grid_dict.items()
        },
        "run_gs": run_grid_search,
        "cash": initial_cash,
        "cost": cost_rate,
        "rf": risk_free_annual,
        "train_ratio": train_ratio,
    },
    sort_keys=True,
)

should_run = run_clicked or ("opt_results" not in st.session_state)

if should_run:
    prog_placeholder = st.empty()
    status_placeholder = st.empty()
    progress_bar = prog_placeholder.progress(0.0)
    try:
        results = run_full_pipeline(
            market=market,
            membership=membership,
            base_cfg=base_cfg,
            grid_dict=grid_dict,
            run_grid_search=run_grid_search,
            initial_cash=initial_cash,
            cost_rate=cost_rate,
            risk_free_annual=risk_free_annual,
            train_ratio=train_ratio,
            is_demo=is_demo_mode,
            progress_bar=progress_bar,
            status_text=status_placeholder,
        )
        st.session_state["opt_results"] = results
        st.session_state["opt_sig"] = params_sig
        st.session_state["opt_excel"] = build_excel_bytes(results)
    except Exception as exc:
        prog_placeholder.empty()
        status_placeholder.empty()
        st.error(f"❌ Lỗi trong quá trình tối ưu / backtest: {exc}")
        st.stop()
    finally:
        prog_placeholder.empty()
        status_placeholder.empty()
elif st.session_state.get("opt_sig") != params_sig:
    st.warning(
        "⚠️ Bạn đã thay đổi dữ liệu hoặc tham số ở thanh bên. Nhấn **🚀 Chạy tối ưu & Backtest** để cập nhật kết quả mới."
    )

results = st.session_state["opt_results"]
best_cfg: Config = results["best_cfg"]
summary: pd.DataFrame = results["summary"]
train_curve: pd.DataFrame = results["train_curve"]
test_curve: pd.DataFrame = results["test_curve"]
equal_curve: pd.DataFrame = results["equal_curve"]
test_rebals: pd.DataFrame = results["test_rebals"]
train_rebals: pd.DataFrame = results["train_rebals"]
equal_rebals: pd.DataFrame = results["equal_rebals"]
test_trades: pd.DataFrame = results["test_trades"]
train_trades: pd.DataFrame = results["train_trades"]
equal_trades: pd.DataFrame = results["equal_trades"]
grid_results: pd.DataFrame = results["grid_results"]
res_cash: float = results["initial_cash"]

# ==============================================================================
# CÁC TAB HIỂN THỊ CHÍNH
# ==============================================================================
tab_overview, tab_alloc, tab_grid, tab_trades, tab_explore, tab_export = st.tabs(
    [
        "📊 Tổng quan & Kết quả",
        "⚖️ Phân bổ danh mục",
        "🔬 Grid Search (Training)",
        "🧾 Nhật ký giao dịch",
        "📈 Khám phá dữ liệu & Chỉ báo",
        "📥 Xuất báo cáo & Phương pháp",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: TỔNG QUAN & KẾT QUẢ
# ------------------------------------------------------------------------------
with tab_overview:
    mv_test = summary.loc["Test Min Variance"]
    eq_test = summary.loc["Test Equal Weight"]
    mv_train = summary.loc["Training Min Variance"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Lợi suất Test (MinVar)",
        f"{mv_test['Return'] * 100:.2f}%",
        delta=f"{(mv_test['Return'] - eq_test['Return']) * 100:+.2f}% vs Equal",
    )
    k2.metric(
        "Sharpe Test (MinVar)",
        f"{mv_test['Sharpe']:.4f}",
        delta=f"{mv_test['Sharpe'] - eq_test['Sharpe']:+.4f} vs Equal",
    )
    k3.metric(
        "Max Drawdown Test",
        f"{mv_test['MaxDrawdown'] * 100:.2f}%",
        delta=f"{(mv_test['MaxDrawdown'] - eq_test['MaxDrawdown']) * 100:+.2f}% vs Equal",
    )
    k4.metric(
        "Biến động năm (Volatility)",
        f"{mv_test['Volatility'] * 100:.2f}%",
        delta=f"{(mv_test['Volatility'] - eq_test['Volatility']) * 100:+.2f}% vs Equal",
        delta_color="inverse",
    )
    k5.metric(
        "CAGR Test (MinVar)",
        f"{mv_test['CAGR'] * 100:.2f}%",
        delta=f"Train: {mv_train['Sharpe']:.2f} Sharpe",
    )

    st.markdown(
        f"""
        <div class="config-card">
            <b>🔒 Bộ tham số khóa trước Test</b> (chọn từ <b>{results['n_configs']}</b> cấu hình trên Training:
            <code>{results['train_start'].strftime('%d/%m/%Y')} → {results['train_end'].strftime('%d/%m/%Y')}</code> |
            Test: <code>{results['test_start'].strftime('%d/%m/%Y')} → {results['test_end'].strftime('%d/%m/%Y')}</code>)<br>
            <span style="font-size:0.92rem;">
                RSI: <b>{best_cfg.rsi_period}</b> (lọc <b>{best_cfg.rsi_min:.0f}–{best_cfg.rsi_max:.0f}</b>) &nbsp;|&nbsp;
                MACD: <b>{best_cfg.macd_fast}/{best_cfg.macd_slow}/{best_cfg.macd_signal}</b> &nbsp;|&nbsp;
                Trọng số RSI / MACD: <b>{best_cfg.weight_rsi * 100:.0f}% / {(1 - best_cfg.weight_rsi) * 100:.0f}%</b> &nbsp;|&nbsp;
                Trần tỷ trọng: <b>{best_cfg.max_weight * 100:.0f}%</b> &nbsp;|&nbsp;
                Lookback: <b>{best_cfg.lookback} phiên</b> &nbsp;|&nbsp;
                Top N: <b>{best_cfg.top_n}</b>
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Biểu đồ Equity & Drawdown ngoài mẫu
    title_prefix = "DEMO — " if results["is_demo"] else ""
    fig_perf = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.63, 0.37],
        subplot_titles=(
            f"{title_prefix}Đường cong vốn ngoài mẫu — Out-of-Sample Equity (Base 100)",
            "Sụt giảm tối đa — Drawdown (%)",
        ),
    )
    fig_perf.add_trace(
        go.Scatter(
            x=test_curve.index,
            y=test_curve["equity"] / res_cash * 100.0,
            mode="lines",
            name="Min Variance (Top 5)",
            line=dict(color="#2563eb", width=2.4),
        ),
        row=1,
        col=1,
    )
    fig_perf.add_trace(
        go.Scatter(
            x=equal_curve.index,
            y=equal_curve["equity"] / res_cash * 100.0,
            mode="lines",
            name="Equal Weight (Top 5)",
            line=dict(color="#f97316", width=2.0, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig_perf.add_hline(y=100, line_dash="dot", line_color="gray", opacity=0.5, row=1, col=1)

    fig_perf.add_trace(
        go.Scatter(
            x=test_curve.index,
            y=test_curve["drawdown"] * 100.0,
            mode="lines",
            name="DD Min Variance",
            line=dict(color="#2563eb", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.14)",
        ),
        row=2,
        col=1,
    )
    fig_perf.add_trace(
        go.Scatter(
            x=equal_curve.index,
            y=equal_curve["drawdown"] * 100.0,
            mode="lines",
            name="DD Equal Weight",
            line=dict(color="#f97316", width=1.6, dash="dash"),
        ),
        row=2,
        col=1,
    )
    fig_perf.update_yaxes(title_text="Equity (Base 100)", row=1, col=1)
    fig_perf.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    fig_perf.update_layout(
        height=580,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=65, b=35),
    )
    st.plotly_chart(fig_perf, use_container_width=True)

    # Bảng tổng hợp hiệu suất
    st.markdown("### Bảng tổng hợp chỉ tiêu đánh giá")
    st.dataframe(format_summary_table(summary), use_container_width=True)

    # Tùy chọn xem đường cong vốn Training
    with st.expander("Xem thêm đường cong vốn giai đoạn Training (In-Sample)"):
        fig_tr = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.09,
            row_heights=[0.62, 0.38],
            subplot_titles=(
                f"{title_prefix}Đường cong vốn Training (Base 100)",
                "Drawdown Training (%)",
            ),
        )
        fig_tr.add_trace(
            go.Scatter(
                x=train_curve.index,
                y=train_curve["equity"] / res_cash * 100.0,
                name="Training Min Variance",
                line=dict(color="#059669", width=2.2),
            ),
            row=1,
            col=1,
        )
        fig_tr.add_trace(
            go.Scatter(
                x=train_curve.index,
                y=train_curve["drawdown"] * 100.0,
                name="DD Training",
                line=dict(color="#dc2626", width=1.6),
                fill="tozeroy",
                fillcolor="rgba(220, 38, 38, 0.12)",
            ),
            row=2,
            col=1,
        )
        fig_tr.update_layout(height=460, hovermode="x unified", margin=dict(l=40, r=20, t=55, b=30))
        st.plotly_chart(fig_tr, use_container_width=True)

    # Kiểm thử tự động (Cell 15)
    st.markdown("### ✅ Kiểm thử tính toàn vẹn chiến lược (tự động)")
    chk_cols = st.columns(2)
    for idx, (label, passed, detail) in enumerate(results["checks"]):
        with chk_cols[idx % 2]:
            icon = "✅" if passed else "❌"
            cls = "check-pass" if passed else "check-fail"
            st.markdown(
                f"{icon} <span class='{cls}'>{label}</span> — <span style='color:#475569;font-size:0.88rem;'>{detail}</span>",
                unsafe_allow_html=True,
            )


# ------------------------------------------------------------------------------
# TAB 2: PHÂN BỔ DANH MỤC
# ------------------------------------------------------------------------------
with tab_alloc:
    st.markdown("### Danh mục tại kỳ tái cân bằng cuối cùng (Test Min Variance)")
    if not test_rebals.empty:
        completed = test_rebals[test_rebals["ticker"].ne("BLOCKED")].copy()
        if not completed.empty:
            last_exec = completed["execution_date"].max()
            latest = completed[completed["execution_date"].eq(last_exec)].copy()
            st.caption(
                f"Ngày tín hiệu: **{latest['signal_date'].iloc[0].strftime('%d/%m/%Y')}** · "
                f"Ngày khớp lệnh (T+1): **{last_exec.strftime('%d/%m/%Y')}**"
            )

            bars = latest.set_index("ticker")["target_weight"].copy()
            if "CASH" not in bars.index:
                bars.loc["CASH"] = float(latest["cash_weight"].iloc[0])
            bars = bars[bars > 1e-8].sort_values(ascending=False)

            if not bars.empty:
                ca, cb = st.columns([1.2, 1])
                with ca:
                    fig_bar = px.bar(
                        x=bars.index,
                        y=bars.values * 100.0,
                        labels={"x": "Mã cổ phiếu / Tiền mặt", "y": "Tỷ trọng (%)"},
                        title=f"{title_prefix}Tỷ trọng mục tiêu ngày {last_exec.strftime('%d/%m/%Y')}",
                        text=[f"{v * 100:.2f}%" for v in bars.values],
                        color=bars.index,
                        color_discrete_sequence=px.colors.qualitative.Set2,
                    )
                    fig_bar.update_traces(textposition="outside")
                    fig_bar.update_layout(showlegend=False, height=380, yaxis_range=[0, max(bars.values * 100) * 1.25])
                    st.plotly_chart(fig_bar, use_container_width=True)
                with cb:
                    fig_pie = px.pie(
                        names=bars.index,
                        values=bars.values * 100.0,
                        hole=0.45,
                        title="Cơ cấu phân bổ danh mục",
                        color_discrete_sequence=px.colors.qualitative.Set2,
                    )
                    fig_pie.update_traces(textinfo="label+percent")
                    fig_pie.update_layout(height=380)
                    st.plotly_chart(fig_pie, use_container_width=True)

            cols_show = [
                c
                for c in [
                    "execution_date",
                    "ticker",
                    "score",
                    "prior_weight",
                    "target_weight",
                    "cash_weight",
                    "unfilled_buy",
                ]
                if c in latest.columns
            ]
            latest_display = latest[cols_show].copy()
            for col_pct in ["prior_weight", "target_weight", "cash_weight"]:
                if col_pct in latest_display.columns:
                    latest_display[col_pct] = (latest_display[col_pct] * 100).round(2)
            if "score" in latest_display.columns:
                latest_display["score"] = latest_display["score"].round(4)
            st.dataframe(latest_display, use_container_width=True, hide_index=True)

        # Biểu đồ lịch sử phân bổ theo tháng
        st.markdown("### Diễn biến tỷ trọng mục tiêu qua các kỳ tái cân bằng (Test)")
        alloc_mat = get_rebalance_weight_matrix(test_rebals)
        if not alloc_mat.empty:
            alloc_long = alloc_mat.reset_index().melt(
                id_vars="execution_date", var_name="Ticker", value_name="Weight"
            )
            alloc_long["WeightPct"] = alloc_long["Weight"] * 100.0
            alloc_long["DateStr"] = alloc_long["execution_date"].dt.strftime("%Y-%m-%d")
            fig_stack = px.bar(
                alloc_long,
                x="DateStr",
                y="WeightPct",
                color="Ticker",
                title="Phân bổ tỷ trọng mục tiêu theo từng tháng (%)",
                labels={"DateStr": "Ngày tái cân bằng", "WeightPct": "Tỷ trọng (%)"},
                barmode="stack",
            )
            fig_stack.update_layout(height=420, yaxis_range=[0, 102])
            st.plotly_chart(fig_stack, use_container_width=True)

        # Lọc chi tiết từng kỳ
        st.markdown("### Chi tiết lịch sử tái cân bằng")
        reb_choice = st.selectbox(
            "Chọn tập dữ liệu tái cân bằng",
            ["Test Min Variance", "Test Equal Weight", "Training Min Variance"],
        )
        reb_df = {
            "Test Min Variance": test_rebals,
            "Test Equal Weight": equal_rebals,
            "Training Min Variance": train_rebals,
        }[reb_choice]
        if not reb_df.empty:
            exec_dates = sorted(reb_df["execution_date"].unique(), reverse=True)
            selected_date = st.selectbox(
                "Lọc theo ngày khớp lệnh (hoặc Tất cả)",
                ["Tất cả"] + [pd.Timestamp(d).strftime("%Y-%m-%d") for d in exec_dates],
            )
            view_reb = reb_df.copy()
            if selected_date != "Tất cả":
                view_reb = view_reb[
                    view_reb["execution_date"] == pd.Timestamp(selected_date)
                ]
            st.dataframe(view_reb, use_container_width=True, hide_index=True)
    else:
        st.info("Không có bản ghi tái cân bằng nào trong giai đoạn Test.")


# ------------------------------------------------------------------------------
# TAB 3: GRID SEARCH (TRAINING)
# ------------------------------------------------------------------------------
with tab_grid:
    st.markdown("### Kết quả tối ưu tham số trên Training")
    st.caption(
        "Mục tiêu phân bổ mỗi tháng là **Minimum Variance**. Mục tiêu vòng ngoài (chọn bộ tham số chiến lược) là **Sharpe Training sau phí**."
    )

    valid_grid = grid_results.replace([np.inf, -np.inf], np.nan).dropna(subset=["Sharpe"]).copy()
    if not valid_grid.empty:
        valid_grid["Label"] = valid_grid.apply(
            lambda r: f"RSI{int(r.rsi_period)}|MACD({int(r.macd_fast)}/{int(r.macd_slow)}/{int(r.macd_signal)})|w{r.weight_rsi:.1f}|max{r.max_weight:.2f}|LB{int(r.lookback)}",
            axis=1,
        )
        cg1, cg2 = st.columns([1.1, 1])
        with cg1:
            top10 = valid_grid.head(min(10, len(valid_grid))).iloc[::-1]
            fig_top = px.bar(
                top10,
                x="Sharpe",
                y="Label",
                orientation="h",
                color="Sharpe",
                color_continuous_scale="Blues",
                title="Top cấu hình theo Sharpe (Training)",
                text=top10["Sharpe"].map(lambda x: f"{x:.3f}"),
            )
            fig_top.update_traces(textposition="outside")
            fig_top.update_layout(height=420, coloraxis_showscale=False, yaxis_title="")
            st.plotly_chart(fig_top, use_container_width=True)
        with cg2:
            valid_grid["VolPct"] = (valid_grid["Volatility"] * 100.0).round(2)
            valid_grid["CAGRPct"] = (valid_grid["CAGR"] * 100.0).round(2)
            valid_grid["MDDPct"] = (valid_grid["MaxDrawdown"] * 100.0).round(2)
            fig_sc = px.scatter(
                valid_grid,
                x="VolPct",
                y="CAGRPct",
                color="Sharpe",
                color_continuous_scale="Viridis",
                hover_data=["rsi_period", "macd_fast", "macd_slow", "macd_signal", "weight_rsi", "max_weight", "lookback", "MDDPct"],
                labels={"VolPct": "Biến động năm (%)", "CAGRPct": "CAGR (%)", "MDDPct": "Max DD (%)"},
                title="Đánh đổi Rủi ro – Lợi suất (Tất cả cấu hình)",
            )
            fig_sc.update_layout(height=420)
            st.plotly_chart(fig_sc, use_container_width=True)

    grid_display = grid_results.replace([np.inf, -np.inf], np.nan).copy()
    for pct_col in ["Return", "CAGR", "Volatility", "MaxDrawdown"]:
        if pct_col in grid_display.columns:
            grid_display[pct_col] = (grid_display[pct_col] * 100).round(2)
    grid_display["Sharpe"] = grid_display["Sharpe"].round(4)
    grid_display["objective"] = grid_display["objective"].round(4)
    st.dataframe(grid_display, use_container_width=True, hide_index=True)


# ------------------------------------------------------------------------------
# TAB 4: NHẬT KÝ GIAO DỊCH
# ------------------------------------------------------------------------------
with tab_trades:
    st.markdown("### Nhật ký lệnh giao dịch")
    trade_choice = st.radio(
        "Chọn danh mục",
        ["Test Min Variance", "Test Equal Weight", "Training Min Variance"],
        horizontal=True,
    )
    trade_df = {
        "Test Min Variance": test_trades,
        "Test Equal Weight": equal_trades,
        "Training Min Variance": train_trades,
    }[trade_choice]
    reb_check_df = {
        "Test Min Variance": test_rebals,
        "Test Equal Weight": equal_rebals,
        "Training Min Variance": train_rebals,
    }[trade_choice]

    if not reb_check_df.empty and (reb_check_df["ticker"] == "BLOCKED").any():
        blocked_df = reb_check_df[reb_check_df["ticker"] == "BLOCKED"]
        st.warning(
            f"⏸️ Có **{len(blocked_df)}** kỳ tái cân bằng bị hoãn do có mã đang nắm giữ có `volume = 0`: "
            + ", ".join(pd.Timestamp(d).strftime("%d/%m/%Y") for d in blocked_df["execution_date"])
        )

    if not trade_df.empty:
        tc1, tc2, tc3, tc4 = st.columns(4)
        tc1.metric("Tổng số dòng lệnh", f"{len(trade_df):,}")
        tc2.metric("Số lệnh MUA", f"{(trade_df['side'] == 'BUY').sum():,}")
        tc3.metric("Số lệnh BÁN", f"{(trade_df['side'] == 'SELL').sum():,}")
        tc4.metric("Tổng phí giao dịch", f"{trade_df['cost'].sum():,.2f}")

        f1, f2 = st.columns(2)
        with f1:
            tickers_avail = ["Tất cả"] + sorted(trade_df["ticker"].unique().tolist())
            sel_tkr = st.selectbox("Lọc theo mã", tickers_avail)
        with f2:
            sel_side = st.selectbox("Lọc theo chiều", ["Tất cả", "BUY", "SELL"])

        filtered_trades = trade_df.copy()
        if sel_tkr != "Tất cả":
            filtered_trades = filtered_trades[filtered_trades["ticker"] == sel_tkr]
        if sel_side != "Tất cả":
            filtered_trades = filtered_trades[filtered_trades["side"] == sel_side]

        st.dataframe(filtered_trades, use_container_width=True, hide_index=True)

        # Chi phí giao dịch theo từng ngày tái cân bằng
        cost_by_day = trade_df.groupby("date", as_index=False)["cost"].sum()
        fig_cost = px.bar(
            cost_by_day,
            x="date",
            y="cost",
            title=f"Phí giao dịch theo ngày tái cân bằng — {trade_choice}",
            labels={"date": "Ngày khớp lệnh", "cost": "Chi phí"},
        )
        fig_cost.update_layout(height=300)
        st.plotly_chart(fig_cost, use_container_width=True)
    else:
        st.info("Không phát sinh lệnh giao dịch nào trong giai đoạn này.")


# ------------------------------------------------------------------------------
# TAB 5: KHÁM PHÁ DỮ LIỆU & CHỈ BÁO
# ------------------------------------------------------------------------------
with tab_explore:
    st.markdown("### Tổng quan bộ dữ liệu")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Số mã cổ phiếu", f"{n_tickers}")
    d2.metric("Số phiên giao dịch", f"{n_sessions:,}")
    d3.metric(
        "Số dòng volume = 0",
        f"{vol_zero_count:,}" if vol_zero_count is not None else "Không có cột",
    )
    d4.metric("Số phiên warm-up", f"{results['warmup']}")

    st.caption(
        f"**Giai đoạn dữ liệu:** Warm-up: `{market['dates'][0].strftime('%d/%m/%Y')} → {market['dates'][results['warmup']-1].strftime('%d/%m/%Y')}` · "
        f"Training: `{results['train_start'].strftime('%d/%m/%Y')} → {results['train_end'].strftime('%d/%m/%Y')}` · "
        f"Test: `{results['test_start'].strftime('%d/%m/%Y')} → {results['test_end'].strftime('%d/%m/%Y')}`"
    )

    st.markdown("### Minh họa chỉ báo kỹ thuật RSI & MACD (theo bộ tham số khóa tốt nhất)")
    selected_ticker = st.selectbox(
        "Chọn mã cổ phiếu để kiểm tra chỉ báo",
        options=sorted(market["closes"].columns.tolist()),
        index=0,
    )
    ind_view = compute_indicators(market["closes"][[selected_ticker]], best_cfg)
    px_series = market["closes"][selected_ticker]
    rsi_series = ind_view["rsi"][selected_ticker]
    macd_series = ind_view["macd"][selected_ticker]
    sig_series = ind_view["signal"][selected_ticker]
    hist_series = ind_view["hist"][selected_ticker]

    fig_ind = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.44, 0.28, 0.28],
        subplot_titles=(
            f"Giá đóng cửa — {selected_ticker}",
            f"RSI ({best_cfg.rsi_period}) — Vùng lọc: {best_cfg.rsi_min:.0f}–{best_cfg.rsi_max:.0f}",
            f"MACD ({best_cfg.macd_fast}/{best_cfg.macd_slow}/{best_cfg.macd_signal}) — Lọc Histogram > 0",
        ),
    )
    fig_ind.add_trace(
        go.Scatter(x=px_series.index, y=px_series, name="Close", line=dict(color="#0f172a", width=1.8)),
        row=1,
        col=1,
    )
    fig_ind.add_trace(
        go.Scatter(x=rsi_series.index, y=rsi_series, name="RSI", line=dict(color="#2563eb", width=1.6)),
        row=2,
        col=1,
    )
    fig_ind.add_hrect(
        y0=best_cfg.rsi_min,
        y1=best_cfg.rsi_max,
        fillcolor="rgba(16, 185, 129, 0.14)",
        line_width=0,
        row=2,
        col=1,
    )
    fig_ind.add_hline(y=best_cfg.rsi_min, line_dash="dot", line_color="#059669", row=2, col=1)
    fig_ind.add_hline(y=best_cfg.rsi_max, line_dash="dot", line_color="#dc2626", row=2, col=1)

    hist_colors = ["#10b981" if (pd.notna(v) and v > 0) else "#ef4444" for v in hist_series]
    fig_ind.add_trace(
        go.Bar(x=hist_series.index, y=hist_series, name="Histogram", marker_color=hist_colors, opacity=0.7),
        row=3,
        col=1,
    )
    fig_ind.add_trace(
        go.Scatter(x=macd_series.index, y=macd_series, name="MACD", line=dict(color="#2563eb", width=1.4)),
        row=3,
        col=1,
    )
    fig_ind.add_trace(
        go.Scatter(x=sig_series.index, y=sig_series, name="Signal", line=dict(color="#f97316", width=1.3)),
        row=3,
        col=1,
    )
    fig_ind.update_layout(height=680, hovermode="x unified", margin=dict(l=40, r=20, t=55, b=30))
    st.plotly_chart(fig_ind, use_container_width=True)

    with st.expander("Xem 20 dòng dữ liệu đầu tiên"):
        st.dataframe(market["data"].head(20), use_container_width=True, hide_index=True)


# ------------------------------------------------------------------------------
# TAB 6: XUẤT BÁO CÁO & PHƯƠNG PHÁP
# ------------------------------------------------------------------------------
with tab_export:
    st.markdown("### Tải xuống báo cáo")
    st.write(
        "File Excel xuất ra chứa đầy đủ **12 sheet** giống hệt notebook: "
        "`Summary`, `Config`, `Training_Grid`, `Train_Equity`, `Test_Equity`, `Equal_Equity`, "
        "`Test_Weights`, `Test_Trades`, `Train_Weights`, `Train_Trades`, `Equal_Weights`, `Equal_Trades`."
    )
    st.download_button(
        label="📥 Tải báo cáo Excel (.xlsx)",
        data=st.session_state["opt_excel"],
        file_name=DEFAULT_OUTPUT_NAME,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "Tải Test Equity (CSV)",
            data=test_curve.to_csv().encode("utf-8-sig"),
            file_name="test_equity_min_variance.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Tải Test Weights (CSV)",
            data=test_rebals.to_csv(index=False).encode("utf-8-sig"),
            file_name="test_weights_min_variance.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            "Tải Grid Results (CSV)",
            data=grid_results.replace([np.inf, -np.inf], np.nan).to_csv(index=False).encode("utf-8-sig"),
            file_name="training_grid_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("---")
    st.markdown(
        """
        ### Phương pháp & Quy ước nghiên cứu
        1. **Luồng xử lý:** Dữ liệu giá → Tính RSI (Wilder EWM) & MACD → Lọc & chấm điểm percentile → Chọn tối đa **Top 5** → Tối ưu **Minimum Variance** (Ledoit–Wolf shrinkage, SLSQP có trần tỷ trọng) → Tái cân bằng tại **T+1 Open** → Đánh giá ngoài mẫu & đối chứng **Equal Weight**.
        2. **Bộ lọc & Xếp hạng:**
           - `RSI` nằm trong khoảng `[rsi_min, rsi_max]` (mặc định 50–80, theo động lượng).
           - `MACD Histogram > 0` và chuẩn hóa bằng `Histogram / Close` để so sánh giữa các cổ phiếu có thị giá khác nhau.
           - `Score = w_RSI × Rank_RSI + (1 − w_RSI) × Rank_MACD`.
        3. **Xử lý phí & thanh khoản:**
           - Phí giao dịch được giải chính xác bằng phương trình `E_net = E_before − cost_rate × ∑|target − old|` qua `scipy.optimize.brentq`.
           - Phiên có `volume = 0` không mô phỏng khớp lệnh: nếu mã đang nắm giữ có `volume = 0`, hoãn cả kỳ tái cân bằng sang tháng kế tiếp; nếu mã mới mua có `volume = 0` hoặc thiếu giá Open, giữ phần vốn bằng tiền mặt.
        4. **Giới hạn & Tuyên bố miễn trừ trách nhiệm:**
           - Mô phỏng số lượng cổ phiếu phân số và giá điều chỉnh; chưa mô phỏng đầy đủ lô 100 cp, thuế riêng, biên độ trần/sàn, chu kỳ thanh toán T+2.5.
           - Nếu không tải lịch sử thành viên Universe, kết quả có thể chứa *survivorship bias*.
           - **Ứng dụng chỉ phục vụ mục đích nghiên cứu học thuật, không phải khuyến nghị đầu tư.**
        """
    )

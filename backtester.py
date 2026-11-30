import numpy as np
import pandas as pd
from curl_cffi import requests as cffi_requests


def fetch_daily_history(ticker: str, range_str: str = "1y") -> pd.Series:
    """curl_cffi로 브라우저 위장하여 일별 수정종가(Adj Close) 시계열 조회"""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {"range": range_str, "interval": "1d", "events": "history"}
    try:
        res = cffi_requests.get(url, params=params, impersonate="chrome120", timeout=10)
        data = res.json()
        result = data["chart"]["result"][0]
        timestamps = result["timestamp"]
        adj_close = result["indicators"]["adjclose"][0]["adjclose"]

        dates = pd.to_datetime(timestamps, unit="s").tz_localize("UTC").tz_convert("America/New_York").normalize()
        s = pd.Series(adj_close, index=dates, name=ticker).dropna()
        s = s[~s.index.duplicated(keep="last")]
        return s
    except Exception as e:
        print(f"[히스토리 조회 실패: {ticker}] {e}")
        return pd.Series(dtype=float, name=ticker)


def run_portfolio_backtest(weights_dict: dict, benchmark_ticker: str = "VOO", period: str = "1y") -> dict:
    """
    weights_dict: {'GOOGL': 0.25, 'VOO': 0.50, ...} (합계 1.0 기준)
    반환값: 누적수익률 DataFrame, 연환산 수익률, 변동성, 샤프지수, MDD, 벤치마크 대비 초과수익
    """
    tickers = [t for t, w in weights_dict.items() if w > 0]
    all_tickers = list(set(tickers + [benchmark_ticker]))

    price_dict = {}
    for t in all_tickers:
        s = fetch_daily_history(t, range_str=period)
        if not s.empty:
            price_dict[t] = s

    if benchmark_ticker not in price_dict or len(price_dict) < 2:
        return {"error": "과거 주가 시계열 데이터를 충분히 불러오지 못했습니다."}

    prices_df = pd.DataFrame(price_dict).ffill().dropna()
    if len(prices_df) < 20:
        return {"error": "공통 거래일 데이터가 부족합니다."}

    # 일간 수익률 계산
    daily_ret = prices_df.pct_change().dropna()

    # 가중치 재정규화 (데이터 로드 성공한 종목 기준)
    valid_tickers = [t for t in tickers if t in daily_ret.columns]
    raw_weights = np.array([weights_dict[t] for t in valid_tickers])
    norm_weights = raw_weights / raw_weights.sum()

    port_daily_ret = (daily_ret[valid_tickers] * norm_weights).sum(axis=1)
    bench_daily_ret = daily_ret[benchmark_ticker]

    # 누적 수익률 곡선 (시작점 100 기준)
    port_cum = (1 + port_daily_ret).cumprod() * 100
    bench_cum = (1 + bench_daily_ret).cumprod() * 100

    # 리스크·성과 핵심 지표 (연 252거래일 기준)
    n_days = len(port_daily_ret)
    ann_return = ((port_cum.iloc[-1] / 100) ** (252 / n_days) - 1) * 100
    bench_ann_return = ((bench_cum.iloc[-1] / 100) ** (252 / n_days) - 1) * 100

    ann_vol = port_daily_ret.std() * np.sqrt(252) * 100
    risk_free_rate = 4.2  # 미국 무위험 수익률 근사치 (%)
    sharpe_ratio = (ann_return - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0

    # 최대낙폭 (MDD) 계산
    rolling_max = port_cum.cummax()
    drawdown = (port_cum - rolling_max) / rolling_max * 100
    max_drawdown = drawdown.min()

    bench_rolling_max = bench_cum.cummax()
    bench_mdd = ((bench_cum - bench_rolling_max) / bench_rolling_max * 100).min()

    curve_df = pd.DataFrame({
        "날짜": port_cum.index,
        "내 추천 포트폴리오": port_cum.values,
        f"벤치마크 ({benchmark_ticker})": bench_cum.values,
        "포트폴리오 낙폭(Drawdown %)": drawdown.values,
    })

    return {
        "curve_df": curve_df,
        "ann_return": round(ann_return, 2),
        "bench_ann_return": round(bench_ann_return, 2),
        "alpha": round(ann_return - bench_ann_return, 2),
        "ann_vol": round(ann_vol, 2),
        "sharpe_ratio": round(sharpe_ratio, 2),
        "max_drawdown": round(max_drawdown, 2),
        "bench_mdd": round(bench_mdd, 2),
    }
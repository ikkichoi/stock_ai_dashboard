import os
import json
import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.optimize import minimize

try:
    import psycopg2
except ImportError:
    psycopg2 = None

try:
    from curl_cffi import requests as cffi_requests
except ImportError:
    import requests as cffi_requests

DEFAULT_WEIGHTS = {
    "alpha": 1.5,
    "w_q": 0.6,
    "opm_w": 0.65,
    "oe_w": 1.2,
    "debt_pen": 0.8,
    "hit_rate_before": None,
    "hit_rate_after": None,
    "sample_size": 0,
    "updated_at": "기본값 (미학습)",
}


def _get_db_connection():
    db_url = os.getenv("DATABASE_URL", "")
    if not db_url:
        try:
            import streamlit as st
            db_url = st.secrets.get("DATABASE_URL", "")
        except Exception:
            pass

    if db_url and psycopg2 is not None:
        try:
            conn = psycopg2.connect(db_url)
            return conn, "postgres"
        except Exception:
            pass

    conn = sqlite3.connect("stock_research.db")
    return conn, "sqlite"


def init_optimizer_table():
    conn, db_type = _get_db_connection()
    cur = conn.cursor()
    if db_type == "postgres":
        cur.execute("""
            CREATE TABLE IF NOT EXISTS model_weights (
                id SERIAL PRIMARY KEY,
                weights_json TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
    else:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS model_weights (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                weights_json TEXT NOT NULL,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
    conn.commit()
    conn.close()


def load_learned_weights() -> dict:
    """DB에서 최신 학습된 공식 계수를 불러옵니다. 없으면 기본값을 반환합니다."""
    try:
        init_optimizer_table()
        conn, _ = _get_db_connection()
        df = pd.read_sql_query("SELECT weights_json, updated_at FROM model_weights ORDER BY id DESC LIMIT 1", conn)
        conn.close()
        if not df.empty:
            data = json.loads(df.iloc[0]["weights_json"])
            merged = {**DEFAULT_WEIGHTS, **data}
            merged["updated_at"] = str(df.iloc[0]["updated_at"])[:16]
            return merged
    except Exception:
        pass
    return DEFAULT_WEIGHTS.copy()


def save_learned_weights(weights: dict):
    init_optimizer_table()
    conn, db_type = _get_db_connection()
    cur = conn.cursor()
    payload = json.dumps(weights, ensure_ascii=False)
    if db_type == "postgres":
        cur.execute("INSERT INTO model_weights (weights_json) VALUES (%s)", (payload,))
    else:
        cur.execute("INSERT INTO model_weights (weights_json, updated_at) VALUES (?, ?)", (payload, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()


def _fetch_latest_price(ticker: str) -> float | None:
    """Yahoo Finance Chart API로 현재가를 조회합니다 (AWS 차단 우회)."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1d&range=5d"
    try:
        resp = cffi_requests.get(url, impersonate="chrome", timeout=8) if hasattr(cffi_requests, "get") else None
        if resp and resp.status_code == 200:
            data = resp.json()
            meta = data["chart"]["result"][0]["meta"]
            return float(meta.get("regularMarketPrice"))
    except Exception:
        pass
    return None


def _compute_weights_array(df: pd.DataFrame, params: list) -> np.ndarray:
    alpha, w_q, opm_w, oe_w, debt_pen = params
    opm_part = df["gaap_opm"].fillna(15.0).clip(0.0, 50.0) * opm_w
    oe_part = df["oe_yield"].fillna(4.0).clip(0.0, 15.0) * oe_w
    est_roe = (opm_part + oe_part).clip(upper=35.0)

    high_debt = df["net_debt_ebitda"].fillna(0.0) > 2.5
    est_roe = np.where(high_debt, est_roe * debt_pen, est_roe)

    val_score = df["upside_pct"].clip(lower=2.0)
    qual_score = est_roe * ((df["score"] / 100.0) ** 2) * 1.5

    raw_w = ((df["score"] / 100.0) ** alpha) * ((1.0 - w_q) * val_score + w_q * qual_score)
    raw_w = np.maximum(raw_w, 1e-6)
    return raw_w / raw_w.sum()


def run_self_learning_optimization(min_samples: int = 5) -> dict:
    """
    DB에 쌓인 과거 예측 기록과 현재 주가를 대조하여
    적중률(Hit Rate) 및 가중 수익률을 높이는 최적 계수를 학습·저장합니다.
    """
    conn, _ = _get_db_connection()
    hist_df = pd.read_sql_query("""
        SELECT ticker, sector, close_price, base_target, upside_pct, score,
               gaap_opm, oe_yield, net_debt_ebitda, updated_at
        FROM analysis_history
        WHERE close_price > 0 AND score IS NOT NULL AND upside_pct IS NOT NULL
    """, conn)
    conn.close()

    if hist_df.empty:
        return {"status": "error", "message": "학습할 분석 기록이 DB에 없습니다."}

    # ETF 제외하고 개별주만 학습
    hist_df = hist_df[hist_df["sector"] != "Index / ETF"].copy()
    if len(hist_df) < min_samples:
        return {"status": "error", "message": f"최소 {min_samples}개 이상의 개별주 분석 기록이 필요합니다. (현재 {len(hist_df)}개)"}

    # 현재 시장가 수집 (티커별 1회 호출 캐싱)
    unique_tickers = hist_df["ticker"].unique().tolist()
    price_map = {t: _fetch_latest_price(t) for t in unique_tickers}

    hist_df["current_price"] = hist_df["ticker"].map(price_map)
    eval_df = hist_df.dropna(subset=["current_price"]).copy()

    if len(eval_df) < min_samples:
        return {"status": "error", "message": "실시간 주가 조회에 성공한 유효 샘플이 부족합니다."}

    # 실제 수익률 및 방향/목표 적중(Hit) 판정
    eval_df["actual_return"] = (eval_df["current_price"] - eval_df["close_price"]) / eval_df["close_price"] * 100.0
    # 예측 방향(상승/하락)과 실제 움직임 일치 시 Hit=1
    eval_df["pred_dir"] = np.where(eval_df["upside_pct"] >= 0, 1, -1)
    eval_df["actual_dir"] = np.where(eval_df["actual_return"] >= 0, 1, -1)
    eval_df["hit"] = (eval_df["pred_dir"] == eval_df["actual_dir"]).astype(float)

    init_params = [1.5, 0.6, 0.65, 1.2, 0.8]
    w_before = _compute_weights_array(eval_df, init_params)
    hit_before = float(np.sum(w_before * eval_df["hit"]) * 100.0)
    ret_before = float(np.sum(w_before * eval_df["actual_return"]))

    def loss_fn(params):
        w = _compute_weights_array(eval_df, params)
        weighted_hit = np.sum(w * eval_df["hit"]) * 100.0
        weighted_ret = np.sum(w * eval_df["actual_return"])
        # 과적합 방지 L2 규제 (기본 계수에서 너무 극단적으로 벗어나지 않도록 제어)
        reg_penalty = 0.5 * np.sum((np.array(params) - np.array(init_params)) ** 2)
        return -(0.65 * weighted_hit + 0.35 * weighted_ret) + reg_penalty

    bounds = [
        (0.5, 3.0),   # alpha
        (0.0, 1.0),   # w_q
        (0.2, 1.2),   # opm_w
        (0.5, 2.5),   # oe_w
        (0.3, 1.0),   # debt_pen
    ]

    res = minimize(loss_fn, init_params, method="L-BFGS-B", bounds=bounds)
    best = res.x

    w_after = _compute_weights_array(eval_df, best)
    hit_after = float(np.sum(w_after * eval_df["hit"]) * 100.0)
    ret_after = float(np.sum(w_after * eval_df["actual_return"]))

    learned = {
        "alpha": round(float(best[0]), 3),
        "w_q": round(float(best[1]), 3),
        "opm_w": round(float(best[2]), 3),
        "oe_w": round(float(best[3]), 3),
        "debt_pen": round(float(best[4]), 3),
        "hit_rate_before": round(hit_before, 2),
        "hit_rate_after": round(hit_after, 2),
        "ret_before": round(ret_before, 2),
        "ret_after": round(ret_after, 2),
        "sample_size": int(len(eval_df)),
    }
    save_learned_weights(learned)
    return {"status": "success", "weights": learned}
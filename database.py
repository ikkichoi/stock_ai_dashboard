import os
import re
import json
import sqlite3
from datetime import datetime
import pandas as pd
import streamlit as st

DB_PATH = os.getenv("DB_PATH", "stock_analysis.db")

_PG_CHECKED = False
_PG_AVAILABLE = False
_PG_ERROR: str | None = None


def _sanitize_db_error(err: Exception) -> str:
    msg = str(err)
    # 자격 증명(user:pass@) 노출 방지
    msg = re.sub(r"(postgres(?:ql)?://)([^/@\s]+@)", r"\1***@", msg)
    return msg


def _normalize_pg_url(url: str) -> str:
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return url


def _get_database_url() -> str:
    try:
        if "DATABASE_URL" in st.secrets:
            return str(st.secrets["DATABASE_URL"]).strip().strip('"').strip("'")
    except Exception:
        pass
    return os.getenv("DATABASE_URL", "").strip().strip('"').strip("'")


def _connect_pg_raw(url: str):
    import psycopg2
    url = _normalize_pg_url(url)
    kwargs = {"connect_timeout": 5}
    if "sslmode=" not in url and "localhost" not in url and "127.0.0.1" not in url:
        kwargs["sslmode"] = "require"
    return psycopg2.connect(url, **kwargs)


def reset_pg_check():
    global _PG_CHECKED, _PG_AVAILABLE, _PG_ERROR
    _PG_CHECKED = False
    _PG_AVAILABLE = False
    _PG_ERROR = None


def is_postgres() -> bool:
    global _PG_CHECKED, _PG_AVAILABLE, _PG_ERROR
    url = _get_database_url()
    if not (url.startswith("postgres://") or url.startswith("postgresql://")):
        return False

    if not _PG_CHECKED:
        _PG_CHECKED = True
        try:
            conn = _connect_pg_raw(url)
            conn.close()
            _PG_AVAILABLE = True
            _PG_ERROR = None
        except Exception as e:
            _PG_AVAILABLE = False
            _PG_ERROR = _sanitize_db_error(e)
            print(f"[PostgreSQL 연결 실패 -> SQLite 폴백] {_PG_ERROR}", flush=True)

    return _PG_AVAILABLE


def get_db_status() -> tuple[str, str | None]:
    """('postgres'|'sqlite', pg_error_if_fallback) 반환."""
    if is_postgres():
        return "postgres", None
    return "sqlite", _PG_ERROR


def get_conn():
    if is_postgres():
        return _connect_pg_raw(_get_database_url())
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def _ph() -> str:
    """PostgreSQL(%s)과 SQLite(?)의 파라미터 플레이스홀더 자동 반환."""
    return "%s" if is_postgres() else "?"


def init_db():
    conn = get_conn()
    cur = conn.cursor()
    pg = is_postgres()

    pk_def = "SERIAL PRIMARY KEY" if pg else "INTEGER PRIMARY KEY AUTOINCREMENT"

    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS analysis_history (
            id {pk_def},
            company TEXT NOT NULL,
            ticker TEXT NOT NULL,
            sector TEXT DEFAULT 'Unknown',
            close_price REAL,
            score INTEGER,
            opinion TEXT,
            valuation_metric TEXT DEFAULT '',
            summary TEXT,
            reasoning TEXT DEFAULT '',
            market_cap TEXT DEFAULT 'N/A',
            per REAL,
            ev_ebitda REAL,
            fcf_yield REAL,
            oe_yield REAL,
            gaap_opm REAL,
            net_debt_ebitda REAL,
            dcf_assumptions TEXT DEFAULT '',
            normalization_note TEXT DEFAULT '',
            bear_target REAL,
            base_target REAL,
            bull_target REAL,
            upside_pct REAL,
            updated_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS stock_universe (
            ticker TEXT PRIMARY KEY,
            company TEXT NOT NULL,
            sector TEXT DEFAULT 'Unknown',
            updated_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS portfolio_holdings (
            profile_name TEXT NOT NULL DEFAULT 'default',
            ticker TEXT NOT NULL,
            shares REAL NOT NULL DEFAULT 0,
            avg_price REAL NOT NULL DEFAULT 0,
            updated_at TEXT,
            PRIMARY KEY (profile_name, ticker)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS portfolio_settings (
            profile_name TEXT PRIMARY KEY,
            watchlist_json TEXT DEFAULT '[]',
            extra_cash REAL DEFAULT 2000,
            etf_target_ratio INTEGER DEFAULT 50,
            quality_tilt INTEGER DEFAULT 60,
            use_learned_formula INTEGER DEFAULT 1,
            updated_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS learned_formula_params (
            ticker TEXT PRIMARY KEY,
            weights_json TEXT NOT NULL,
            baseline_corr REAL,
            learned_corr REAL,
            baseline_spearman REAL,
            learned_spearman REAL,
            oos_baseline_corr REAL,
            oos_learned_corr REAL,
            hit_rate REAL,
            horizon_days INTEGER DEFAULT 90,
            objective TEXT DEFAULT 'hybrid',
            sample_count INTEGER DEFAULT 0,
            updated_at TEXT
        )
    """)

    # 기존 테이블 호환 컬럼 보완 (SQLite 전용, PG는 CREATE TABLE IF NOT EXISTS로 최신 스키마 생성)
    if not pg:
        cur.execute("PRAGMA table_info(analysis_history)")
        existing_cols = {row[1] for row in cur.fetchall()}
        new_columns = [
            ("sector", "TEXT DEFAULT 'Unknown'"),
            ("reasoning", "TEXT DEFAULT ''"),
            ("valuation_metric", "TEXT DEFAULT ''"),
            ("market_cap", "TEXT DEFAULT 'N/A'"),
            ("per", "REAL"),
            ("ev_ebitda", "REAL"),
            ("fcf_yield", "REAL"),
            ("oe_yield", "REAL"),
            ("gaap_opm", "REAL"),
            ("net_debt_ebitda", "REAL"),
            ("dcf_assumptions", "TEXT DEFAULT ''"),
            ("normalization_note", "TEXT DEFAULT ''"),
            ("bear_target", "REAL"),
            ("base_target", "REAL"),
            ("bull_target", "REAL"),
            ("upside_pct", "REAL"),
        ]
        for col, col_type in new_columns:
            if col not in existing_cols:
                cur.execute(f"ALTER TABLE analysis_history ADD COLUMN {col} {col_type}")

    conn.commit()
    cur.close()
    conn.close()


def save_universe(df: pd.DataFrame):
    conn = get_conn()
    cur = conn.cursor()
    p = _ph()
    rows = [
        (r["ticker"], r["company"], r["sector"], r["updated_at"])
        for _, r in df.iterrows()
    ]
    cur.executemany(f"""
        INSERT INTO stock_universe (ticker, company, sector, updated_at)
        VALUES ({p}, {p}, {p}, {p})
        ON CONFLICT(ticker) DO UPDATE SET
            company=excluded.company,
            sector=excluded.sector,
            updated_at=excluded.updated_at
    """, rows)
    conn.commit()
    cur.close()
    conn.close()


def load_universe() -> pd.DataFrame:
    conn = get_conn()
    df = pd.read_sql_query(
        "SELECT ticker, company, sector, updated_at FROM stock_universe ORDER BY company ASC",
        conn,
    )
    conn.close()
    return df


def insert_analysis(row: dict):
    conn = get_conn()
    cur = conn.cursor()
    p = _ph()
    placeholders = ", ".join([p] * 23)
    cur.execute(f"""
        INSERT INTO analysis_history
        (company, ticker, sector, close_price, score, opinion, valuation_metric,
         summary, reasoning, market_cap, per, ev_ebitda, fcf_yield, oe_yield,
         gaap_opm, net_debt_ebitda, dcf_assumptions, normalization_note,
         bear_target, base_target, bull_target, upside_pct, updated_at)
        VALUES ({placeholders})
    """, (
        row["company"],
        row["ticker"],
        row.get("sector", "Unknown"),
        row["close_price"],
        row["score"],
        row["opinion"],
        row.get("valuation_metric", ""),
        row["summary"],
        row.get("reasoning", ""),
        row.get("market_cap", "N/A"),
        row.get("per"),
        row.get("ev_ebitda"),
        row.get("fcf_yield"),
        row.get("oe_yield"),
        row.get("gaap_opm"),
        row.get("net_debt_ebitda"),
        row.get("dcf_assumptions", ""),
        row.get("normalization_note", ""),
        row.get("bear_target"),
        row.get("base_target"),
        row.get("bull_target"),
        row.get("upside_pct"),
        row["updated_at"],
    ))
    conn.commit()
    cur.close()
    conn.close()


def load_history(company: str) -> pd.DataFrame:
    conn = get_conn()
    p = _ph()
    df = pd.read_sql_query(
        f"SELECT * FROM analysis_history WHERE company = {p} ORDER BY id DESC",
        conn,
        params=(company,),
    )
    conn.close()
    return df


def load_latest_snapshot() -> pd.DataFrame:
    conn = get_conn()
    df = pd.read_sql_query("""
        SELECT a.*
        FROM analysis_history a
        INNER JOIN (
            SELECT ticker, MAX(id) AS max_id
            FROM analysis_history
            GROUP BY ticker
        ) b ON a.id = b.max_id
        ORDER BY a.score DESC, a.upside_pct DESC
    """, conn)
    conn.close()
    return df


def load_portfolio_holdings(profile_name: str = "default") -> dict[str, dict]:
    """저장된 포트폴리오 보유수량 및 평단가를 {ticker: {'shares': float, 'avg_price': float}} 형태로 반환."""
    conn = get_conn()
    cur = conn.cursor()
    p = _ph()
    cur.execute(
        f"SELECT ticker, shares, avg_price FROM portfolio_holdings WHERE profile_name = {p}",
        (profile_name,),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return {
        str(r[0]): {"shares": float(r[1] or 0.0), "avg_price": float(r[2] or 0.0)}
        for r in rows
    }


def save_portfolio_holdings(holdings: dict[str, dict], profile_name: str = "default"):
    """포트폴리오 보유수량 및 평단가를 DB에 업서트 저장."""
    if not holdings:
        return
    conn = get_conn()
    cur = conn.cursor()
    p = _ph()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = [
        (
            profile_name,
            str(ticker),
            float(vals.get("shares", 0.0) or 0.0),
            float(vals.get("avg_price", 0.0) or 0.0),
            now_str,
        )
        for ticker, vals in holdings.items()
    ]
    cur.executemany(f"""
        INSERT INTO portfolio_holdings (profile_name, ticker, shares, avg_price, updated_at)
        VALUES ({p}, {p}, {p}, {p}, {p})
        ON CONFLICT(profile_name, ticker) DO UPDATE SET
            shares = excluded.shares,
            avg_price = excluded.avg_price,
            updated_at = excluded.updated_at
    """, rows)
    conn.commit()
    cur.close()
    conn.close()


def load_portfolio_settings(profile_name: str = "default") -> dict:
    """저장된 포트폴리오 설정(관심 티커, 추가현금, ETF비중, 퀄리티성향, 학습공식사용여부) 조회."""
    conn = get_conn()
    cur = conn.cursor()
    p = _ph()
    cur.execute(
        f"""
        SELECT watchlist_json, extra_cash, etf_target_ratio, quality_tilt, use_learned_formula, updated_at
        FROM portfolio_settings
        WHERE profile_name = {p}
        """,
        (profile_name,),
    )
    row = cur.fetchone()
    cur.close()
    conn.close()
    if not row:
        return {}
    try:
        watchlist = json.loads(row[0]) if row[0] else []
    except Exception:
        watchlist = []
    return {
        "watchlist": [str(t) for t in watchlist if t],
        "extra_cash": float(row[1]) if row[1] is not None else 2000.0,
        "etf_target_ratio": int(row[2]) if row[2] is not None else 50,
        "quality_tilt": int(row[3]) if row[3] is not None else 60,
        "use_learned_formula": bool(row[4]) if row[4] is not None else True,
        "updated_at": str(row[5] or ""),
    }


def save_portfolio_settings(settings: dict, profile_name: str = "default"):
    """포트폴리오 설정을 DB에 업서트 저장."""
    conn = get_conn()
    cur = conn.cursor()
    p = _ph()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    watchlist_json = json.dumps(list(settings.get("watchlist", [])), ensure_ascii=False)
    extra_cash = float(settings.get("extra_cash", 2000.0))
    etf_ratio = int(settings.get("etf_target_ratio", 50))
    quality_tilt = int(settings.get("quality_tilt", 60))
    use_learned = 1 if settings.get("use_learned_formula", True) else 0

    cur.execute(f"""
        INSERT INTO portfolio_settings
        (profile_name, watchlist_json, extra_cash, etf_target_ratio, quality_tilt, use_learned_formula, updated_at)
        VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p})
        ON CONFLICT(profile_name) DO UPDATE SET
            watchlist_json = excluded.watchlist_json,
            extra_cash = excluded.extra_cash,
            etf_target_ratio = excluded.etf_target_ratio,
            quality_tilt = excluded.quality_tilt,
            use_learned_formula = excluded.use_learned_formula,
            updated_at = excluded.updated_at
    """, (profile_name, watchlist_json, extra_cash, etf_ratio, quality_tilt, use_learned, now_str))
    conn.commit()
    cur.close()
    conn.close()


def save_learned_formula(ticker: str, meta: dict):
    """종목별 차트 상관관계 학습 공식 파라미터 저장."""
    conn = get_conn()
    cur = conn.cursor()
    p = _ph()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    weights_json = json.dumps(meta.get("weights", {}), ensure_ascii=False)

    cur.execute(f"""
        INSERT INTO learned_formula_params
        (ticker, weights_json, baseline_corr, learned_corr, baseline_spearman, learned_spearman,
         oos_baseline_corr, oos_learned_corr, hit_rate, horizon_days, objective, sample_count, updated_at)
        VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
        ON CONFLICT(ticker) DO UPDATE SET
            weights_json = excluded.weights_json,
            baseline_corr = excluded.baseline_corr,
            learned_corr = excluded.learned_corr,
            baseline_spearman = excluded.baseline_spearman,
            learned_spearman = excluded.learned_spearman,
            oos_baseline_corr = excluded.oos_baseline_corr,
            oos_learned_corr = excluded.oos_learned_corr,
            hit_rate = excluded.hit_rate,
            horizon_days = excluded.horizon_days,
            objective = excluded.objective,
            sample_count = excluded.sample_count,
            updated_at = excluded.updated_at
    """, (
        str(ticker),
        weights_json,
        meta.get("baseline_corr"),
        meta.get("learned_corr"),
        meta.get("baseline_spearman"),
        meta.get("learned_spearman"),
        meta.get("oos_baseline_corr"),
        meta.get("oos_learned_corr"),
        meta.get("hit_rate"),
        int(meta.get("horizon_days", 90)),
        str(meta.get("objective", "hybrid")),
        int(meta.get("sample_count", 0)),
        now_str,
    ))
    conn.commit()
    cur.close()
    conn.close()


def _row_to_formula_dict(row) -> dict:
    try:
        weights = json.loads(row[1]) if row[1] else {}
    except Exception:
        weights = {}
    return {
        "ticker": str(row[0]),
        "weights": weights,
        "baseline_corr": row[2],
        "learned_corr": row[3],
        "baseline_spearman": row[4],
        "learned_spearman": row[5],
        "oos_baseline_corr": row[6],
        "oos_learned_corr": row[7],
        "hit_rate": row[8],
        "horizon_days": row[9],
        "objective": row[10],
        "sample_count": row[11],
        "updated_at": str(row[12] or ""),
    }


def load_learned_formula(ticker: str) -> dict | None:
    conn = get_conn()
    cur = conn.cursor()
    p = _ph()
    cur.execute(f"""
        SELECT ticker, weights_json, baseline_corr, learned_corr, baseline_spearman, learned_spearman,
               oos_baseline_corr, oos_learned_corr, hit_rate, horizon_days, objective, sample_count, updated_at
        FROM learned_formula_params
        WHERE ticker = {p}
    """, (str(ticker),))
    row = cur.fetchone()
    cur.close()
    conn.close()
    return _row_to_formula_dict(row) if row else None


def load_all_learned_formulas() -> dict[str, dict]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT ticker, weights_json, baseline_corr, learned_corr, baseline_spearman, learned_spearman,
               oos_baseline_corr, oos_learned_corr, hit_rate, horizon_days, objective, sample_count, updated_at
        FROM learned_formula_params
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return {str(r[0]): _row_to_formula_dict(r) for r in rows}


def delete_learned_formula(ticker: str):
    conn = get_conn()
    cur = conn.cursor()
    p = _ph()
    cur.execute(f"DELETE FROM learned_formula_params WHERE ticker = {p}", (str(ticker),))
    conn.commit()
    cur.close()
    conn.close()
import json
import urllib.parse
import urllib.request
from datetime import datetime
import numpy as np
import pandas as pd

try:
    from curl_cffi import requests as cffi_requests
except ImportError:
    cffi_requests = None

SEC_HEADERS = {
    "User-Agent": "InstitutionalResearchApp/1.0 (contact@research-app.local)",
    "Accept": "application/json",
}
_CIK_CACHE: dict[str, str] = {}


def _get_sec_cik(ticker: str) -> str | None:
    clean_t = ticker.upper().replace("-", ".")
    if clean_t in _CIK_CACHE:
        return _CIK_CACHE[clean_t]
    try:
        req = urllib.request.Request("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            mapping = json.loads(resp.read().decode("utf-8"))
            for item in mapping.values():
                t_sym = str(item.get("ticker", "")).upper()
                cik_str = str(item.get("cik_str", "")).zfill(10)
                _CIK_CACHE[t_sym] = cik_str
        return _CIK_CACHE.get(clean_t)
    except Exception:
        return None

FEATURE_KEYS = [
    "gaap_opm",
    "oe_yield",
    "fcf_yield",
    "rev_growth",
    "opm_delta",
    "val_discount",
    "debt_risk",
]

FEATURE_LABELS = {
    "gaap_opm": "GAAP 영업이익률 (OPM %)",
    "oe_yield": "Owner's Earnings Yield (%)",
    "fcf_yield": "FCF Yield (%)",
    "rev_growth": "매출 YoY 성장률 (%)",
    "opm_delta": "OPM YoY 개선폭 (%p)",
    "val_discount": "과거평균 대비 저평가도 (%)",
    "debt_risk": "순부채/EBITDA 리스크 (페널티)",
}

# 기존 app.py의 임의 공식에 대응하는 기본 가중치 사전값
DEFAULT_WEIGHTS = {
    "gaap_opm": 0.585,
    "oe_yield": 1.080,
    "fcf_yield": 0.000,
    "rev_growth": 0.000,
    "opm_delta": 0.000,
    "val_discount": 0.400,
    "debt_risk": 3.000,
}


def fetch_historical_price_and_splits(
    ticker: str, period: str = "6y"
) -> tuple[pd.Series, pd.Series, list[tuple[pd.Timestamp, float]]]:
    """
    Yahoo v8 차트 API에서 수정종가(총수익률용 adjclose), 액면분할반영 종가(시총용 close),
    그리고 액면분할 이벤트 목록 [(split_date, ratio), ...] 을 반환한다.
    """
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {"range": period, "interval": "1d", "events": "history,split"}
    try:
        if cffi_requests is not None:
            res = cffi_requests.get(url, params=params, impersonate="chrome120", timeout=12)
            data = res.json()
        else:
            full_url = f"{url}?{urllib.parse.urlencode(params)}"
            req = urllib.request.Request(full_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        result = data["chart"]["result"][0]
        timestamps = result["timestamp"]
        closes = result["indicators"]["quote"][0]["close"]
        adj_closes = result["indicators"].get("adjclose", [{}])[0].get("adjclose", closes)

        dates = (
            pd.to_datetime(timestamps, unit="s")
            .tz_localize("UTC")
            .tz_convert("America/New_York")
            .tz_localize(None)
            .normalize()
        )

        s_adj = pd.Series(adj_closes, index=dates, name="adj_close", dtype=float).dropna()
        s_adj = s_adj[~s_adj.index.duplicated(keep="last")].sort_index()

        s_close = pd.Series(closes, index=dates, name="close", dtype=float).dropna()
        s_close = s_close[~s_close.index.duplicated(keep="last")].sort_index()

        splits: list[tuple[pd.Timestamp, float]] = []
        raw_splits = result.get("events", {}).get("splits", {})
        if isinstance(raw_splits, dict):
            for ev in raw_splits.values():
                ts = ev.get("date")
                num = ev.get("numerator")
                den = ev.get("denominator")
                if ts and num and den and float(den) > 0:
                    dt = (
                        pd.to_datetime(ts, unit="s")
                        .tz_localize("UTC")
                        .tz_convert("America/New_York")
                        .tz_localize(None)
                        .normalize()
                    )
                    splits.append((dt, float(num) / float(den)))
        splits.sort(key=lambda x: x[0])
        return s_adj, s_close, splits
    except Exception as e:
        print(f"[차트/분할 조회 실패: {ticker}] {e}", flush=True)
        return pd.Series(dtype=float), pd.Series(dtype=float), []


def _fetch_sec_companyfacts(ticker: str) -> dict | None:
    if "." in ticker:
        return None
    cik = _get_sec_cik(ticker)
    if not cik:
        return None
    try:
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        req = urllib.request.Request(url, headers=SEC_HEADERS)
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"[SEC companyfacts 조회 실패: {ticker}] {e}", flush=True)
        return None


def _extract_ttm_as_of(facts_node: dict, tags: list[str], as_of_str: str) -> float | None:
    """특정 공시 기준일(filed <= as_of_str) 시점의 최근 4분기(TTM) 수치를 미래참조 없이 추출."""
    best_candidate: tuple[str, float] | None = None

    for tag in tags:
        node = facts_node.get(tag)
        if not node:
            continue
        unit_list = node.get("units", {}).get("USD", [])
        if not unit_list:
            continue

        quarters: dict[str, tuple[str, float]] = {}
        annuals: list[tuple[str, str, float]] = []
        ytds: list[tuple[str, str, str, float]] = []

        for entry in unit_list:
            form = entry.get("form", "")
            val = entry.get("val")
            end = entry.get("end", "")
            start = entry.get("start", "")
            filed = entry.get("filed", "")
            if (
                form not in ("10-K", "10-Q")
                or not isinstance(val, (int, float))
                or not start
                or not end
                or not filed
                or filed > as_of_str
            ):
                continue
            try:
                days = (datetime.strptime(end, "%Y-%m-%d") - datetime.strptime(start, "%Y-%m-%d")).days
            except Exception:
                continue

            if 75 <= days <= 105:
                if end not in quarters or filed > quarters[end][0]:
                    quarters[end] = (filed, float(val))
            elif 340 <= days <= 380 and form == "10-K":
                annuals.append((end, filed, float(val)))
            elif 165 <= days <= 290 and form == "10-Q":
                ytds.append((start, end, filed, float(val)))

        tag_val: float | None = None
        tag_end = ""

        if len(quarters) >= 4:
            sorted_q = sorted(quarters.items(), key=lambda x: x[0], reverse=True)
            try:
                d_newest = datetime.strptime(sorted_q[0][0], "%Y-%m-%d")
                d_fourth = datetime.strptime(sorted_q[3][0], "%Y-%m-%d")
                if (d_newest - d_fourth).days <= 315:
                    tag_val = sum(q[1][1] for q in sorted_q[:4])
                    tag_end = sorted_q[0][0]
            except Exception:
                pass

        if tag_val is None and annuals and ytds:
            annuals.sort(key=lambda x: (x[0], x[1]), reverse=True)
            ytds.sort(key=lambda x: (x[1], x[2]), reverse=True)
            latest_ann_end, _, latest_ann_val = annuals[0]
            latest_ytd_start, latest_ytd_end, _, latest_ytd_val = ytds[0]
            if latest_ytd_end > latest_ann_end:
                try:
                    dt_ytd_end = datetime.strptime(latest_ytd_end, "%Y-%m-%d")
                    dt_ytd_start = datetime.strptime(latest_ytd_start, "%Y-%m-%d")
                    target_dur = (dt_ytd_end - dt_ytd_start).days
                    for s_old, e_old, _, v_old in ytds[1:]:
                        dt_e_old = datetime.strptime(e_old, "%Y-%m-%d")
                        dt_s_old = datetime.strptime(s_old, "%Y-%m-%d")
                        if (
                            350 <= (dt_ytd_end - dt_e_old).days <= 380
                            and abs((dt_e_old - dt_s_old).days - target_dur) <= 15
                        ):
                            tag_val = latest_ann_val + latest_ytd_val - v_old
                            tag_end = latest_ytd_end
                            break
                except Exception:
                    pass

        if tag_val is None and annuals:
            annuals.sort(key=lambda x: (x[0], x[1]), reverse=True)
            tag_val = annuals[0][2]
            tag_end = annuals[0][0]

        if tag_val is not None and (best_candidate is None or tag_end > best_candidate[0]):
            best_candidate = (tag_end, tag_val)

    return best_candidate[1] if best_candidate else None


def _extract_instant_as_of(
    facts_node: dict, tags: list[str], as_of_str: str, unit_key: str = "USD"
) -> tuple[float | None, str | None]:
    """특정 공시 기준일(filed <= as_of_str) 시점의 최신 재무상태표 수치와 공시일 반환."""
    best: tuple[str, str, float] | None = None
    for tag in tags:
        node = facts_node.get(tag)
        if not node:
            continue
        unit_list = node.get("units", {}).get(unit_key, [])
        for entry in unit_list:
            form = entry.get("form", "")
            val = entry.get("val")
            end = entry.get("end", "")
            filed = entry.get("filed", "")
            if (
                form in ("10-K", "10-Q")
                and isinstance(val, (int, float))
                and end
                and filed
                and filed <= as_of_str
            ):
                if best is None or (end, filed) > (best[0], best[1]):
                    best = (end, filed, float(val))
    return (best[2], best[1]) if best else (None, None)


def _adjust_shares_for_splits(
    raw_shares: float | None, shares_filed: str | None, splits: list[tuple[pd.Timestamp, float]]
) -> float | None:
    if raw_shares is None or raw_shares <= 0:
        return None
    if not splits or not shares_filed:
        return raw_shares
    filed_dt = pd.Timestamp(shares_filed)
    adj = raw_shares
    for sp_dt, ratio in splits:
        if sp_dt > filed_dt:
            adj *= ratio
    return adj


def build_historical_panel(
    ticker: str, lookback_years: int = 4, horizon_days: int = 90
) -> tuple[pd.DataFrame, str | None]:
    """
    개별 종목의 과거 월별(Point-in-Time SEC EDGAR TTM + Yahoo 수정주가) 데이터셋을 구축한다.
    반환값: (panel_df, error_message)
    """
    fetch_period = f"{max(lookback_years + 2, 5)}y"
    s_adj, s_close, splits = fetch_historical_price_and_splits(ticker, period=fetch_period)
    if s_adj.empty or len(s_adj) < 120:
        return pd.DataFrame(), f"{ticker}의 과거 주가 시계열을 충분히 불러오지 못했습니다."

    facts_data = _fetch_sec_companyfacts(ticker)
    if not facts_data:
        return (
            pd.DataFrame(),
            f"{ticker}는 미국 SEC EDGAR 10-Q/10-K 공시 데이터가 없어(ETF 또는 비미국 종목) 과거 재무 학습이 제한됩니다.",
        )

    gaap = facts_data.get("facts", {}).get("us-gaap", {})
    dei = facts_data.get("facts", {}).get("dei", {})

    end_dt = s_adj.index.max()
    start_dt = end_dt - pd.DateOffset(years=lookback_years)

    # 월말 거래일 샘플 생성
    monthly_dates = pd.date_range(start=start_dt, end=end_dt, freq="ME")
    sample_dates = []
    for dt in monthly_dates:
        idx_pos = s_adj.index.searchsorted(dt)
        if idx_pos >= len(s_adj):
            idx_pos = len(s_adj) - 1
        actual_dt = s_adj.index[idx_pos]
        if not sample_dates or actual_dt > sample_dates[-1]:
            sample_dates.append(actual_dt)
    if not sample_dates or (end_dt - sample_dates[-1]).days >= 10:
        sample_dates.append(end_dt)

    rev_tags = [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ]
    op_tags = ["OperatingIncomeLoss"]
    ocf_tags = ["NetCashProvidedByUsedInOperatingActivities"]
    capex_tags = ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"]
    sbc_tags = ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"]
    da_tags = ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization"]
    ni_tags = ["NetIncomeLoss"]
    cash_tags = ["CashCashEquivalentsAndShortTermInvestments", "CashAndCashEquivalentsAtCarryingValue"]
    st_inv_tags = ["MarketableSecuritiesCurrent", "ShortTermInvestments"]
    lt_debt_tags = ["LongTermDebtNoncurrent", "LongTermDebt"]
    st_debt_tags = ["LongTermDebtCurrent", "DebtCurrent", "ShortTermBorrowings"]

    rows = []
    for dt in sample_dates:
        as_of_str = dt.strftime("%Y-%m-%d")
        prev_yr_str = (dt - pd.DateOffset(years=1)).strftime("%Y-%m-%d")

        price_adj = float(s_adj.loc[dt])
        price_split = float(s_close.asof(dt)) if not s_close.empty else price_adj

        rev = _extract_ttm_as_of(gaap, rev_tags, as_of_str)
        op_inc = _extract_ttm_as_of(gaap, op_tags, as_of_str)
        ocf = _extract_ttm_as_of(gaap, ocf_tags, as_of_str)
        capex = _extract_ttm_as_of(gaap, capex_tags, as_of_str) or 0.0
        sbc = _extract_ttm_as_of(gaap, sbc_tags, as_of_str) or 0.0
        da = _extract_ttm_as_of(gaap, da_tags, as_of_str) or 0.0
        net_inc = _extract_ttm_as_of(gaap, ni_tags, as_of_str)

        rev_prev = _extract_ttm_as_of(gaap, rev_tags, prev_yr_str)
        op_inc_prev = _extract_ttm_as_of(gaap, op_tags, prev_yr_str)

        cash, _ = _extract_instant_as_of(gaap, cash_tags, as_of_str, "USD")
        st_inv, _ = _extract_instant_as_of(gaap, st_inv_tags, as_of_str, "USD")
        cash = cash or 0.0
        st_inv = st_inv or 0.0
        total_cash = cash if cash > st_inv * 1.1 else (cash + st_inv)

        lt_debt, _ = _extract_instant_as_of(gaap, lt_debt_tags, as_of_str, "USD")
        st_debt, _ = _extract_instant_as_of(gaap, st_debt_tags, as_of_str, "USD")
        net_debt = (lt_debt or 0.0) + (st_debt or 0.0) - total_cash

        raw_shares, shares_filed = _extract_instant_as_of(
            dei, ["EntityCommonStockSharesOutstanding"], as_of_str, "shares"
        )
        if not raw_shares:
            raw_shares, shares_filed = _extract_instant_as_of(
                gaap, ["CommonStockSharesOutstanding"], as_of_str, "shares"
            )
        shares = _adjust_shares_for_splits(raw_shares, shares_filed, splits)

        if not (shares and shares > 0 and price_split > 0):
            continue
        mcap = shares * price_split
        # 극단적 액면분할 표기 시차 방어
        if net_inc and net_inc > 0 and (mcap / net_inc) < 2.5 and (mcap / net_inc) > 0.1:
            mcap *= 10.0

        gaap_opm = float(np.clip((op_inc / rev) * 100.0, -50.0, 80.0)) if (rev and rev > 0 and op_inc is not None) else 15.0
        if ocf is not None:
            fcf = ocf - abs(capex)
            oe = fcf - sbc
            fcf_yield = float(np.clip((fcf / mcap) * 100.0, -25.0, 30.0))
            oe_yield = float(np.clip((oe / mcap) * 100.0, -25.0, 30.0))
        else:
            fcf_yield = 4.0
            oe_yield = 3.0

        ebitda = (op_inc or 0.0) + da
        net_debt_ebitda = float(np.clip(net_debt / ebitda, -10.0, 15.0)) if ebitda > 0 else 0.0
        debt_risk = float(np.clip(max(0.0, net_debt_ebitda - 2.0), 0.0, 10.0))

        rev_growth = (
            float(np.clip(((rev - rev_prev) / abs(rev_prev)) * 100.0, -50.0, 150.0))
            if (rev is not None and rev_prev and abs(rev_prev) > 0)
            else 0.0
        )
        if rev and rev > 0 and op_inc is not None and rev_prev and rev_prev > 0 and op_inc_prev is not None:
            prev_opm = (op_inc_prev / rev_prev) * 100.0
            opm_delta = float(np.clip(gaap_opm - prev_opm, -30.0, 30.0))
        else:
            opm_delta = 0.0

        # 향후 H일 수익률 및 과거 H일 추세 계산
        fwd_target_dt = dt + pd.Timedelta(days=horizon_days)
        fwd_pos = s_adj.index.searchsorted(fwd_target_dt)
        fwd_ret = np.nan
        if fwd_pos < len(s_adj):
            actual_fwd_dt = s_adj.index[fwd_pos]
            if (actual_fwd_dt - dt).days >= int(horizon_days * 0.7):
                fwd_ret = float(np.clip((float(s_adj.iloc[fwd_pos]) / price_adj - 1.0) * 100.0, -70.0, 200.0))

        trail_target_dt = dt - pd.Timedelta(days=horizon_days)
        trail_pos = s_adj.index.searchsorted(trail_target_dt)
        trail_ret = 0.0
        if trail_pos < len(s_adj):
            p_trail = float(s_adj.iloc[trail_pos])
            if p_trail > 0:
                trail_ret = float(np.clip((price_adj / p_trail - 1.0) * 100.0, -70.0, 200.0))

        rows.append({
            "date": dt,
            "price": round(price_adj, 2),
            "gaap_opm": round(gaap_opm, 2),
            "oe_yield": round(oe_yield, 2),
            "fcf_yield": round(fcf_yield, 2),
            "rev_growth": round(rev_growth, 2),
            "opm_delta": round(opm_delta, 2),
            "net_debt_ebitda": round(net_debt_ebitda, 2),
            "debt_risk": round(debt_risk, 2),
            "fwd_return": fwd_ret,
            "trail_return": trail_ret,
        })

    df = pd.DataFrame(rows)
    if df.empty or len(df) < 12:
        return pd.DataFrame(), f"{ticker}의 유효한 과거 재무-주가 매칭 샘플이 부족합니다 ({len(df)}개)."

    # 시점별 과거 확장 중앙값 대비 OE Yield 저평가도(val_discount) 계산 (미래참조 없음)
    expanding_med_oe = df["oe_yield"].expanding(min_periods=3).median().fillna(df["oe_yield"].iloc[0])
    df["val_discount"] = ((df["oe_yield"] - expanding_med_oe) * 5.0 + 10.0).clip(-40.0, 80.0).round(2)
    return df, None


def compute_baseline_merit_series(df: pd.DataFrame, quality_tilt: int = 60) -> pd.Series:
    """기존 app.py의 임의 공식을 과거 시계열에 그대로 적용한 Merit 점수 계산."""
    w_q = quality_tilt / 100.0
    opm_part = df["gaap_opm"].clip(lower=0.0, upper=50.0) * 0.65
    oe_part = df["oe_yield"].clip(lower=0.0, upper=15.0) * 1.2
    est_roe = (opm_part + oe_part).clip(upper=35.0)
    est_roe = est_roe.where(~(df["net_debt_ebitda"] > 2.5), est_roe * 0.8)

    val_score = df["val_discount"].clip(lower=2.0)
    qual_score = est_roe * 1.5
    return ((1.0 - w_q) * val_score + w_q * qual_score).round(3)


def compute_linear_merit(df: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """가중치 딕셔너리 기반 Merit 점수 산출 (부채 리스크는 차감)."""
    score = (
        weights.get("gaap_opm", 0.0) * df["gaap_opm"].clip(-30.0, 60.0)
        + weights.get("oe_yield", 0.0) * df["oe_yield"].clip(-15.0, 20.0)
        + weights.get("fcf_yield", 0.0) * df["fcf_yield"].clip(-15.0, 20.0)
        + weights.get("rev_growth", 0.0) * df["rev_growth"].clip(-40.0, 80.0)
        + weights.get("opm_delta", 0.0) * df["opm_delta"].clip(-25.0, 25.0)
        + weights.get("val_discount", 0.0) * df["val_discount"].clip(-30.0, 80.0)
        - weights.get("debt_risk", 0.0) * df["debt_risk"].clip(0.0, 10.0)
    )
    return score


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 4:
        return 0.0
    xv = x[mask]
    yv = y[mask]
    if np.std(xv) < 1e-9 or np.std(yv) < 1e-9:
        return 0.0
    return float(np.corrcoef(xv, yv)[0, 1])


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 4:
        return 0.0
    rx = pd.Series(x[mask]).rank().to_numpy()
    ry = pd.Series(y[mask]).rank().to_numpy()
    return _safe_pearson(rx, ry)


def _optimize_weights_corr(
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    w0_raw: np.ndarray,
    reg_strength: float = 0.15,
    enforce_non_negative: bool = True,
) -> np.ndarray:
    """
    표준화 공간에서 Pearson 상관계수를 직접 최대화하면서
    기존 임의 공식(w0) 주변으로 정규화(L2 shrinkage)하는 순수 NumPy 최적화.
    """
    stds = np.std(X_raw, axis=0)
    stds = np.where(stds < 1e-6, 1.0, stds)
    means = np.mean(X_raw, axis=0)
    Z = (X_raw - means) / stds
    # 마지막 피처(debt_risk)는 페널티 항이므로 부호를 반전시켜 양의 가중치 = 페널티 강화로 통일
    Z_signed = Z.copy()
    Z_signed[:, -1] = -Z_signed[:, -1]

    y_mean = float(np.mean(y_raw))
    y_centered = y_raw - y_mean
    y_norm = float(np.linalg.norm(y_centered))
    if y_norm < 1e-9:
        return w0_raw.copy()
    y_hat = y_centered / y_norm

    # 기준 사전 가중치를 표준화 공간으로 변환 후 단위 노름으로 정규화 (corr 스케일 [-1, 1]과 정합)
    w0_std = w0_raw * stds
    w0_std_norm = float(np.linalg.norm(w0_std)) or 1.0
    w0_unit = w0_std / w0_std_norm
    w0_pos_sum = float(np.sum(np.abs(w0_std[:-1]))) or 1.0
    w = w0_unit.copy()

    lr = 0.08
    best_obj = -1e9
    best_w = w.copy()

    for step in range(300):
        s = Z_signed @ w
        s_centered = s - np.mean(s)
        s_norm = float(np.linalg.norm(s_centered))
        if s_norm < 1e-8:
            corr = 0.0
            grad_corr = np.zeros_like(w)
        else:
            s_hat = s_centered / s_norm
            corr = float(np.dot(s_hat, y_hat))
            ds = (y_hat - corr * s_hat) / s_norm
            grad_corr = Z_signed.T @ ds

        # 정규화: 단위 노름 공간에서 기존 공식 방향(w0_unit) 주변으로 L2 shrinkage
        grad_reg = reg_strength * (w - w0_unit)
        obj = corr - 0.5 * reg_strength * float(np.sum((w - w0_unit) ** 2))
        if obj > best_obj:
            best_obj = obj
            best_w = w.copy()

        cur_lr = lr * (0.992 ** step)
        w = w + cur_lr * (grad_corr - grad_reg)

        if enforce_non_negative:
            w = np.clip(w, 0.0, 2.5)
        else:
            w = np.clip(w, -2.5, 2.5)

        # 영벡터 붕괴 방지
        w_norm = float(np.linalg.norm(w[:-1]))
        if w_norm < 0.2:
            if enforce_non_negative:
                w[:-1] = w[:-1] + 0.1 * np.maximum(w0_unit[:-1], 0.1)
            else:
                w[:-1] = w0_unit[:-1] * 0.5

    # 최종 원시 스케일로 복원 및 기존 공식과 동일한 가중치 스케일로 정규화
    w_raw_opt = best_w / stds
    pos_std_sum_opt = float(np.sum(np.abs(best_w[:-1])))
    if pos_std_sum_opt > 1e-6:
        scale_factor = w0_pos_sum / pos_std_sum_opt
        w_raw_opt = w_raw_opt * scale_factor

    return w_raw_opt


def learn_stock_formula(
    ticker: str,
    lookback_years: int = 4,
    horizon_days: int = 90,
    objective: str = "hybrid",
    reg_strength: float = 0.15,
    quality_tilt: int = 60,
    enforce_non_negative: bool = True,
) -> dict:
    """
    개별 종목의 과거 SEC 공시 + 주가 차트를 기반으로 Merit 공식을 학습하고
    학습 전(기존 임의 공식) vs 학습 후(개선 공식) 상관계수 및 시계열 비교 결과를 반환한다.
    """
    panel, err = build_historical_panel(
        ticker, lookback_years=lookback_years, horizon_days=horizon_days
    )
    if err or panel.empty:
        return {"error": err or "학습 데이터를 구축하지 못했습니다."}

    # 타겟 정의 (미래 차트 수익률과 차트 추세)
    panel["baseline_merit"] = compute_baseline_merit_series(panel, quality_tilt=quality_tilt)

    valid_mask = panel["fwd_return"].notna()
    train_able = panel.loc[valid_mask].copy()
    if len(train_able) < 10:
        return {"error": f"{ticker}의 향후 수익률 검증 샘플이 부족합니다 ({len(train_able)}개). 기간을 늘려보세요."}

    if objective == "forward_return":
        target = train_able["fwd_return"].to_numpy(dtype=float)
    elif objective == "chart_trend":
        # 주가 차트 자체의 스윙/모멘텀 추세 (과거 H일 + 향후 H일 중심 추세)
        target = (0.5 * train_able["fwd_return"] + 0.5 * train_able["trail_return"]).to_numpy(dtype=float)
    else:
        # hybrid: 선행 예측력(65%) + 차트 추세 동행성(35%)
        target = (0.65 * train_able["fwd_return"] + 0.35 * train_able["trail_return"]).to_numpy(dtype=float)

    X = train_able[FEATURE_KEYS].to_numpy(dtype=float)

    w_q = quality_tilt / 100.0
    w0 = np.array([
        0.65 * 1.5 * w_q,
        1.20 * 1.5 * w_q,
        0.0,
        0.0,
        0.0,
        (1.0 - w_q),
        3.0,
    ], dtype=float)

    # 시계열 분할 검증 (앞 65% Train -> 최근 35% Out-of-Sample 검증)
    split_idx = max(8, int(len(train_able) * 0.65))
    if len(train_able) - split_idx >= 4:
        w_oos_arr = _optimize_weights_corr(
            X[:split_idx],
            target[:split_idx],
            w0,
            reg_strength=reg_strength,
            enforce_non_negative=enforce_non_negative,
        )
        w_oos_dict = {k: float(w_oos_arr[i]) for i, k in enumerate(FEATURE_KEYS)}
        oos_df = train_able.iloc[split_idx:]
        oos_base = oos_df["baseline_merit"].to_numpy(dtype=float)
        oos_learned = compute_linear_merit(oos_df, w_oos_dict).to_numpy(dtype=float)
        oos_target = target[split_idx:]
        oos_base_corr = _safe_pearson(oos_base, oos_target)
        oos_learned_corr = _safe_pearson(oos_learned, oos_target)
    else:
        oos_base_corr = np.nan
        oos_learned_corr = np.nan

    # 전체 유효 샘플로 최종 가중치 학습 (DB 저장 및 실전 적용용)
    w_opt_arr = _optimize_weights_corr(
        X,
        target,
        w0,
        reg_strength=reg_strength,
        enforce_non_negative=enforce_non_negative,
    )
    learned_weights = {k: round(float(w_opt_arr[i]), 4) for i, k in enumerate(FEATURE_KEYS)}

    # 최신 시점 피처 스냅샷 저장 (Tab 3 포트폴리오 반영 시 활용)
    latest_row = panel.iloc[-1]
    learned_weights["_latest_rev_growth"] = float(latest_row["rev_growth"])
    learned_weights["_latest_opm_delta"] = float(latest_row["opm_delta"])
    learned_weights["_latest_val_discount"] = float(latest_row["val_discount"])

    panel["learned_merit"] = compute_linear_merit(panel, learned_weights).round(3)

    # 성과 지표 계산 (유효 구간 기준)
    base_vals = panel.loc[valid_mask, "baseline_merit"].to_numpy(dtype=float)
    learn_vals = panel.loc[valid_mask, "learned_merit"].to_numpy(dtype=float)
    fwd_vals = panel.loc[valid_mask, "fwd_return"].to_numpy(dtype=float)

    baseline_corr = _safe_pearson(base_vals, target)
    learned_corr = _safe_pearson(learn_vals, target)
    baseline_spearman = _safe_spearman(base_vals, target)
    learned_spearman = _safe_spearman(learn_vals, target)

    # 실제 향후 수익률(fwd_return) 기준 순수 예측 상관계수도 별도 산출
    fwd_base_corr = _safe_pearson(base_vals, fwd_vals)
    fwd_learn_corr = _safe_pearson(learn_vals, fwd_vals)

    # 방향 적중률 (Learned Merit 중앙값 이상일 때 향후 수익률이 플러스인 비율)
    med_merit = float(np.median(learn_vals))
    high_mask = learn_vals >= med_merit
    low_mask = learn_vals < med_merit
    hit_rate = float(np.mean(fwd_vals[high_mask] > 0) * 100.0) if high_mask.any() else 50.0
    high_avg_ret = float(np.mean(fwd_vals[high_mask])) if high_mask.any() else 0.0
    low_avg_ret = float(np.mean(fwd_vals[low_mask])) if low_mask.any() else 0.0

    # 각 개별 지표별 차트 타겟 상관계수 (해석력 제공)
    factor_corrs = {}
    for i, k in enumerate(FEATURE_KEYS):
        c = _safe_pearson(X[:, i], target)
        factor_corrs[k] = round(c, 3)

    return {
        "ticker": ticker,
        "panel": panel,
        "weights": learned_weights,
        "baseline_weights": {k: round(float(w0[i]), 4) for i, k in enumerate(FEATURE_KEYS)},
        "factor_corrs": factor_corrs,
        "baseline_corr": round(baseline_corr, 3),
        "learned_corr": round(learned_corr, 3),
        "baseline_spearman": round(baseline_spearman, 3),
        "learned_spearman": round(learned_spearman, 3),
        "fwd_base_corr": round(fwd_base_corr, 3),
        "fwd_learn_corr": round(fwd_learn_corr, 3),
        "oos_baseline_corr": round(float(oos_base_corr), 3) if pd.notna(oos_base_corr) else None,
        "oos_learned_corr": round(float(oos_learned_corr), 3) if pd.notna(oos_learned_corr) else None,
        "hit_rate": round(hit_rate, 1),
        "high_avg_ret": round(high_avg_ret, 2),
        "low_avg_ret": round(low_avg_ret, 2),
        "horizon_days": horizon_days,
        "objective": objective,
        "sample_count": int(len(train_able)),
    }


def score_stock_with_learned_formula(row: pd.Series, learned_meta: dict, quality_tilt: int = 60) -> float:
    """
    Tab 3 포트폴리오 시뮬레이터에서 개별 종목 행(row)과 저장된 학습 가중치(learned_meta)를 받아
    개선된 Merit 점수를 산출한다.
    """
    weights = learned_meta.get("weights", {})
    gaap_opm = float(row.get("gaap_opm") if pd.notna(row.get("gaap_opm")) else 15.0)
    oe_yield = float(row.get("oe_yield") if pd.notna(row.get("oe_yield")) else 4.0)
    fcf_yield = float(row.get("fcf_yield") if pd.notna(row.get("fcf_yield")) else oe_yield)
    upside = float(row.get("upside_pct") if pd.notna(row.get("upside_pct")) else 10.0)
    net_debt_eb = float(row.get("net_debt_ebitda") if pd.notna(row.get("net_debt_ebitda")) else 0.0)
    ai_score = float(row.get("score") if pd.notna(row.get("score")) else 70.0)

    rev_growth = float(weights.get("_latest_rev_growth", 0.0))
    opm_delta = float(weights.get("_latest_opm_delta", 0.0))
    val_discount = float(upside) if pd.notna(row.get("upside_pct")) else float(weights.get("_latest_val_discount", 10.0))
    debt_risk = float(np.clip(max(0.0, net_debt_eb - 2.0), 0.0, 10.0))

    raw_merit = (
        weights.get("gaap_opm", 0.0) * float(np.clip(gaap_opm, -30.0, 60.0))
        + weights.get("oe_yield", 0.0) * float(np.clip(oe_yield, -15.0, 20.0))
        + weights.get("fcf_yield", 0.0) * float(np.clip(fcf_yield, -15.0, 20.0))
        + weights.get("rev_growth", 0.0) * float(np.clip(rev_growth, -40.0, 80.0))
        + weights.get("opm_delta", 0.0) * float(np.clip(opm_delta, -25.0, 25.0))
        + weights.get("val_discount", 0.0) * float(np.clip(val_discount, -30.0, 80.0))
        - weights.get("debt_risk", 0.0) * debt_risk
    )

    # AI 펀더멘털 스코어(정성 해자/리스크 반영)와 결합해 포트폴리오 비중 산출용 양수 Merit 보장
    ai_factor = (ai_score / 100.0) ** 1.2
    return float(max(2.0, raw_merit * ai_factor))

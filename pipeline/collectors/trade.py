"""Collect trade data (UN Comtrade v1 API + CSV baseline), Google Trends, and festival calendar."""

import logging
import os
import time
from datetime import date
import pandas as pd
import requests
from pipeline.config import (
    COMTRADE_API_BASE,
    COMTRADE_CARDAMOM_CODES,
    COMTRADE_PREVIEW_BASE,
    COMTRADE_PREVIEW_MAX_CALLS,
    COMTRADE_PREVIEW_PAUSE_S,
    CSV_DIR,
    TRADE_STALE_AFTER_MONTHS,
)
from pipeline.db import get_conn

log = logging.getLogger(__name__)


def _period_to_date(period: int | str) -> str:
    """Convert YYYYMM period to last day of month."""
    s = str(int(period))
    year, month = int(s[:4]), int(s[4:6])
    dt = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return dt.strftime("%Y-%m-%d")


def _recent_periods(after_period: str | None) -> list[str]:
    """YYYYMM strings from the month after `after_period` up to LAST month.

    The current month is skipped: no reporter publishes a month before it ends.
    """
    today = date.today()
    end_y, end_m = (today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12)
    if after_period and len(str(after_period)) == 6:
        y = int(str(after_period)[:4])
        m = int(str(after_period)[4:6]) + 1
        if m > 12:
            y, m = y + 1, 1
    else:
        y, m = today.year - 1, 1

    periods = []
    while (y, m) <= (end_y, end_m):
        periods.append(f"{y:04d}{m:02d}")
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return periods


def _fetch_comtrade_monthly(
    reporter_code: str,
    flow_code: str,
    after_period: str | None,
) -> pd.DataFrame | None:
    """Fetch monthly cardamom trade flows published after `after_period`.

    Uses the authenticated v1 endpoint (12 periods per call) when
    `COMTRADE_API_KEY` is configured. Without a key it uses the public preview
    endpoint, which accepts a single period per request, so it asks for the
    oldest few missing months one at a time. Either way it returns whatever it
    managed to fetch: a rate limit part-way through must not discard the
    months already received, since the next run continues from the last one.

    Aggregates HS 090831 (neither crushed nor ground) + 090832 (crushed/ground)
    per YYYYMM period with world partner (partnerCode=0).
    """
    periods = _recent_periods(after_period)
    if not periods:
        return None

    api_key = os.environ.get("COMTRADE_API_KEY", "").strip()
    headers = {"User-Agent": "CardamomPulse/3.0"}
    if api_key:
        base_url = COMTRADE_API_BASE
        headers["Ocp-Apim-Subscription-Key"] = api_key
        chunks = [periods[i: i + 12] for i in range(0, len(periods), 12)]
        pause = 0.0
    else:
        base_url = COMTRADE_PREVIEW_BASE
        chunks = [[p] for p in periods[:COMTRADE_PREVIEW_MAX_CALLS]]
        pause = COMTRADE_PREVIEW_PAUSE_S

    rows = []
    for n, chunk in enumerate(chunks):
        if n and pause:
            time.sleep(pause)
        params = {
            "reporterCode": reporter_code,
            "period": ",".join(chunk),
            "partnerCode": "0",
            "partner2Code": "0",
            "cmdCode": COMTRADE_CARDAMOM_CODES,
            "flowCode": flow_code,
            "customsCode": "C00",
            "motCode": "0",
        }
        try:
            resp = requests.get(base_url, params=params, headers=headers, timeout=30)
            if resp.status_code == 429:
                # One patient retry, then stop and keep what we have.
                wait = min(float(resp.headers.get("Retry-After") or 15), 60.0)
                time.sleep(wait)
                resp = requests.get(base_url, params=params, headers=headers, timeout=30)
            if resp.status_code in (401, 403, 429):
                log.warning(
                    f"UN Comtrade returned HTTP {resp.status_code} for reporter="
                    f"{reporter_code} at period {chunk[0]}; keeping "
                    f"{len({r['period'] for r in rows})} period(s) fetched so far"
                )
                break
            resp.raise_for_status()
            payload = resp.json()
        except Exception as e:
            log.warning(
                f"UN Comtrade fetch failed (reporter={reporter_code}, period "
                f"{chunk[0]}): {e}; keeping what was fetched so far"
            )
            break
        for item in payload.get("data", []):
            period = str(item.get("period", "")).strip()
            if len(period) != 6 or not period.isdigit():
                continue
            rows.append({
                "period": period,
                "value_usd": float(item.get("primaryValue") or 0.0),
                "qty_kg": float(item.get("qty") or 0.0),
                "netWgt_kg": float(item.get("netWgt") or 0.0),
            })

    if not rows:
        return None

    fetched = pd.DataFrame(rows)
    fetched = (
        fetched.groupby("period", as_index=False)[["value_usd", "qty_kg", "netWgt_kg"]]
        .sum()
        .sort_values("period")
        .reset_index(drop=True)
    )
    log.info(
        f"Fetched {len(fetched)} new UN Comtrade periods for "
        f"reporter={reporter_code} ({fetched['period'].min()}..{fetched['period'].max()})"
    )
    return fetched


def _load_trade_baseline(csv_name: str, table: str) -> pd.DataFrame:
    """CSV baseline plus any later months already stored in the DB.

    Months fetched on earlier runs live only in the DB; starting from the CSV
    alone re-requested them every night and lost them if that request failed.
    """
    cols = ["period", "value_usd", "qty_kg", "netWgt_kg"]
    path = CSV_DIR / csv_name
    df = pd.read_csv(str(path)) if path.exists() else pd.DataFrame(columns=cols)
    if not df.empty:
        df["period"] = df["period"].astype(int).astype(str)
    try:
        conn = get_conn()
        db = pd.read_sql(
            f"SELECT period, value_usd, qty_kg, net_wgt_kg AS netWgt_kg FROM {table}", conn
        )
        conn.close()
    except Exception:
        db = pd.DataFrame(columns=cols)
    if not db.empty:
        db["period"] = db["period"].astype(str)
        latest_csv = df["period"].max() if not df.empty else ""
        df = pd.concat([df, db[db["period"] > latest_csv]], ignore_index=True)
    return df[cols].sort_values("period").reset_index(drop=True)


def _warn_if_stale(name: str, latest_period: str) -> None:
    """Make stale trade data loud: its features are carried forward, not observed."""
    today = date.today()
    age = (today.year - int(latest_period[:4])) * 12 + (today.month - int(latest_period[4:6]))
    if age > TRADE_STALE_AFTER_MONTHS.get(name, 6):
        log.error(
            f"{name} trade data is {age} months old (latest {latest_period}); "
            "trade features are stale. Check the UN Comtrade fetch above."
        )


def collect_guatemala_exports() -> pd.DataFrame:
    """Load Guatemala export CSV baseline, refresh via UN Comtrade v1 API, store in DB."""
    df = _load_trade_baseline("external_guatemala_monthly_exports.csv", "trade_guatemala")

    latest_period = df["period"].max() if not df.empty else None
    fresh = _fetch_comtrade_monthly(reporter_code="320", flow_code="X", after_period=latest_period)
    if fresh is not None and not fresh.empty:
        df = pd.concat([df, fresh], ignore_index=True)
        df = df.drop_duplicates(subset=["period"], keep="last").sort_values("period")

    if df.empty:
        log.warning("Guatemala exports data unavailable")
        return pd.DataFrame()

    df["date"] = df["period"].apply(_period_to_date)
    # Net weight is always in kg and present for every month; the qty field is
    # empty for 36 months and partial for others (202606: 41,568 vs 2,053,106).
    df["qty_best"] = df.apply(
        lambda r: r["netWgt_kg"] if (pd.notna(r["netWgt_kg"]) and r["netWgt_kg"] > 0) else r["qty_kg"],
        axis=1,
    )

    conn = get_conn()
    conn.executemany(
        """INSERT OR REPLACE INTO trade_guatemala
           (period, value_usd, qty_kg, net_wgt_kg)
           VALUES (?, ?, ?, ?)""",
        [
            (str(row["period"]), float(row["value_usd"]),
             float(row["qty_kg"]) if pd.notna(row.get("qty_kg")) else 0.0,
             float(row["netWgt_kg"]) if pd.notna(row.get("netWgt_kg")) else 0.0)
            for _, row in df.iterrows()
        ],
    )
    conn.commit()
    conn.close()

    result = df[["date", "qty_best", "value_usd"]].copy()
    result.columns = ["date", "gt_qty_kg", "gt_value_usd"]
    result = result.sort_values("date").reset_index(drop=True)
    log.info(f"Loaded {len(result)} Guatemala export rows (latest {df['period'].max()})")
    _warn_if_stale("Guatemala", str(df["period"].max()))
    return result


def collect_saudi_imports() -> pd.DataFrame:
    """Load Saudi import CSV baseline, refresh via UN Comtrade v1 API, store in DB."""
    df = _load_trade_baseline("external_saudi_monthly_imports.csv", "trade_saudi")

    latest_period = df["period"].max() if not df.empty else None
    fresh = _fetch_comtrade_monthly(reporter_code="682", flow_code="M", after_period=latest_period)
    if fresh is not None and not fresh.empty:
        df = pd.concat([df, fresh], ignore_index=True)
        df = df.drop_duplicates(subset=["period"], keep="last").sort_values("period")

    if df.empty:
        log.warning("Saudi imports data unavailable")
        return pd.DataFrame()

    df["date"] = df["period"].apply(_period_to_date)

    conn = get_conn()
    conn.executemany(
        """INSERT OR REPLACE INTO trade_saudi
           (period, value_usd, qty_kg, net_wgt_kg)
           VALUES (?, ?, ?, ?)""",
        [
            (str(row["period"]), float(row["value_usd"]),
             float(row["qty_kg"]) if pd.notna(row.get("qty_kg")) else 0.0,
             float(row["netWgt_kg"]) if pd.notna(row.get("netWgt_kg")) else 0.0)
            for _, row in df.iterrows()
        ],
    )
    conn.commit()
    conn.close()

    result = df[["date", "netWgt_kg", "value_usd"]].copy()
    result.columns = ["date", "sa_qty_kg", "sa_value_usd"]
    result = result.sort_values("date").reset_index(drop=True)
    log.info(f"Loaded {len(result)} Saudi import rows (latest {df['period'].max()})")
    _warn_if_stale("Saudi", str(df["period"].max()))
    return result


def collect_google_trends() -> pd.DataFrame:
    """Load Google Trends data from CSV, store in DB."""
    path = CSV_DIR / "external_google_trends_cardamom.csv"
    if not path.exists():
        log.warning("Google Trends CSV not found")
        return pd.DataFrame()

    df = pd.read_csv(str(path))
    df["date"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp("M")
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")

    conn = get_conn()
    conn.executemany(
        """INSERT OR REPLACE INTO google_trends
           (date, cardamom_price, cardamom_cultivation, cardamom_farming,
            elaichi_price, cardamom_plantation)
           VALUES (?, ?, ?, ?, ?, ?)""",
        [
            (row["date"], row.get("cardamom_price"), row.get("cardamom_cultivation"),
             row.get("cardamom_farming"), row.get("elaichi_price"), row.get("cardamom_plantation"))
            for _, row in df.iterrows()
        ],
    )
    conn.commit()
    conn.close()

    log.info(f"Loaded {len(df)} Google Trends rows")
    return df


def collect_festival_calendar() -> pd.DataFrame:
    """Load festival calendar from CSV, store in DB."""
    path = CSV_DIR / "external_festival_calendar.csv"
    if not path.exists():
        log.warning("Festival calendar CSV not found")
        return pd.DataFrame()

    df = pd.read_csv(str(path))
    if "Date" in df.columns:
        df = df.rename(columns={"Date": "date"})

    cols = ["date", "wedding_season", "harvest_season", "peak_harvest",
            "pre_eid_period", "pre_diwali_period", "pre_onam_period", "xmas_newyear"]
    conn = get_conn()
    conn.executemany(
        """INSERT OR REPLACE INTO festival_calendar
           (date, wedding_season, harvest_season, peak_harvest,
            pre_eid_period, pre_diwali_period, pre_onam_period, xmas_newyear)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        [tuple(row[c] for c in cols) for _, row in df.iterrows()],
    )
    conn.commit()
    conn.close()

    log.info(f"Loaded {len(df)} festival calendar rows (through {df['date'].max()})")
    return df

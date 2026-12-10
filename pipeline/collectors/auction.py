"""Collect daily cardamom auction prices from Spices Board / XLS fallback.

v3.0 additions:
- Outlier guard capping sold_kg at AUCTION_SOLD_TO_ARRIVED_MAX_RATIO * arrived_kg
  (protects volume features from data-entry errors like 2021-01-02).
- Strictly causal expanding-window house-mix-adjusted daily price index
  (`adj_price`, `house_effect_log`) that strips out weekday auctioneer rotation
  noise (~4% permanent spread across auction houses) without any lookahead.
- Persists latest causal house premium hierarchy into `auction_house_effects`.

Sources, merged per (date, auctioneer) with later ones winning:
  1. `Small Cardamom Auction Prices.xls`  — frozen history to 2026-02-06
  2. `external_auction_archive_2026.csv`  — Spices Board archive rows from
     2026-02-06, backfilled once (the XLS's last day lacked its second auction)
  3. `auction_scraped` table              — rows collected by earlier runs
  4. tonight's scrape: the archive's most recent pages, and the home-page
     ticker as a fallback

Until 2026-12 only the ticker was scraped. It shows the latest session's
auctions as they post, so a late or early run lost whole days (37 of 250
between February and December) or caught one of a day's two auctions (9
days). The archive lists every auction, so re-reading its recent pages each
night repairs both.
"""

import logging
import math
import re
import time
import numpy as np
import pandas as pd
import requests
from pipeline.config import (
    AUCTION_SOLD_TO_ARRIVED_MAX_RATIO,
    CSV_DIR,
    HOUSE_EFFECT_HALFLIFE_DAYS,
    HOUSE_EFFECT_SHRINKAGE_N,
)
from pipeline.db import get_conn

log = logging.getLogger(__name__)

SPICES_BOARD_URL = "https://www.indianspices.com/marketing/auction/small-cardamom.html"
# Paginated newest-first, 10 auctions (about 5 trading days) per page.
SPICES_BOARD_ARCHIVE_URL = (
    "https://www.indianspices.com/marketing/price/domestic/daily-price-small.html"
)
ARCHIVE_PAGES_PER_RUN = 3
ARCHIVE_SUPPLEMENT_CSV = "external_auction_archive_2026.csv"
_UA = {"User-Agent": "Mozilla/5.0 (compatible; CardamomPulse/3.0; price-research)"}

_TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.S | re.I)
_ARCHIVE_DATE_RE = re.compile(r"^\d{2}-[A-Za-z]{3}-\d{4}$")

_TICKER_RE = re.compile(
    r"Spice:\s*Small Cardamom[^,]*,\s*"
    r"Date of Auction:\s*([\w\d -]+?)\s*,\s*"
    r"Auctioneer:\s*(.+?)\s*,\s*"
    r"No\.of lots:\s*([\d.]+)\s*,\s*"
    r"Qty Arrived \(Kgs\):\s*([\d.]+)\s*,\s*"
    r"Qty Sold \(Kgs\):\s*([\d.]+)\s*,\s*"
    r"Max Price \(Rs\./Kg\):\s*([\d.]+)\s*,\s*"
    r"Avg\. Price \(Rs\./Kg\):\s*([\d.]+)",
    re.DOTALL,
)


def _normalize_auctioneer(name: str) -> str:
    """Normalize auctioneer name whitespace/punctuation for stable fixed effects."""
    s = re.sub(r"\s+", " ", str(name or "").strip())
    return s


def _sanitize_raw_auctions(df: pd.DataFrame) -> pd.DataFrame:
    """Apply data quality guards before aggregation."""
    clean = df.copy()
    clean = clean.dropna(subset=["Date", "AvgPrice"])
    clean = clean[clean["AvgPrice"] > 0].copy()

    if "Auctioneer" in clean.columns:
        clean["Auctioneer"] = clean["Auctioneer"].map(_normalize_auctioneer)

    # Guard against data-entry typos where sold >> arrived (e.g. 2021-01-02:
    # 511,177 kg sold vs 52,095 kg arrived).
    if "Qty_Arrived_Kg" in clean.columns and "Qty_Sold_Kg" in clean.columns:
        cap = clean["Qty_Arrived_Kg"] * AUCTION_SOLD_TO_ARRIVED_MAX_RATIO
        bad = (clean["Qty_Arrived_Kg"] > 0) & (clean["Qty_Sold_Kg"] > cap)
        n_bad = int(bad.sum())
        if n_bad > 0:
            log.warning(
                f"Capping {n_bad} auction row(s) with sold > "
                f"{AUCTION_SOLD_TO_ARRIVED_MAX_RATIO:.1f}x arrived"
            )
            clean.loc[bad, "Qty_Sold_Kg"] = cap.loc[bad]

    # Guard against negative/zero max price
    if "MaxPrice" in clean.columns:
        bad_max = clean["MaxPrice"].notna() & (clean["MaxPrice"] < clean["AvgPrice"])
        if bad_max.any():
            clean.loc[bad_max, "MaxPrice"] = clean.loc[bad_max, "AvgPrice"]

    return clean


def scrape_auction_page() -> pd.DataFrame | None:
    """Scrape today's auction data from indianspices.com ticker text."""
    try:
        resp = requests.get(SPICES_BOARD_URL, timeout=30, headers={
            "User-Agent": "CardamomPulse/1.0 (price-research)"
        })
        resp.raise_for_status()

        clean = re.sub(r"<[^>]+>", "", resp.text)
        clean = re.sub(r"\s+", " ", clean)

        matches = _TICKER_RE.findall(clean)
        if not matches:
            log.warning("No Small Cardamom entries found in page ticker")
            return None

        rows = []
        for m in matches:
            rows.append({
                "Date": pd.to_datetime(m[0].strip(), format="%d-%b-%Y", dayfirst=True),
                "Auctioneer": m[1].strip(),
                "Lots": float(m[2]),
                "Qty_Arrived_Kg": float(m[3]),
                "Qty_Sold_Kg": float(m[4]),
                "MaxPrice": float(m[5]),
                "AvgPrice": float(m[6]),
            })
        df = pd.DataFrame(rows)
        log.info(f"Scraped {len(df)} Small Cardamom entries from Spices Board ticker")
        return df
    except Exception as e:
        log.warning(f"Spices Board scrape failed: {e}")
        return None


def _archive_number(text: str) -> float:
    """Parse a numeric archive cell, repairing the typos the source contains
    ("3666..00", "3169.59.00", "4111 .00")."""
    v = re.sub(r"\s+", "", text)
    v = re.sub(r"\.{2,}", ".", v)
    parts = v.split(".")
    if len(parts) > 2:
        v = parts[0] + "." + parts[1]
    if not re.fullmatch(r"\d+(\.\d+)?", v):
        raise ValueError(f"unparseable number {text!r}")
    return float(v)


def parse_archive_html(html: str) -> pd.DataFrame:
    """Extract auction rows from one page of the Spices Board price archive.

    Rows are: Sno | Date | Auctioneer | Lots | Arrived | Sold | Max | Min | Avg.
    Parsed cell by cell, because a typo in one number must not swallow the
    neighbouring row; a row that still cannot be parsed is skipped with a warning.
    """
    rows = []
    for tr in _TR_RE.findall(html):
        cells = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip()
            for c in _TD_RE.findall(tr)
        ]
        if len(cells) != 9 or not cells[0].isdigit() or not _ARCHIVE_DATE_RE.match(cells[1]):
            continue
        try:
            rows.append({
                "Date": pd.to_datetime(cells[1], format="%d-%b-%Y"),
                "Auctioneer": cells[2],
                "Lots": _archive_number(cells[3]),
                "Qty_Arrived_Kg": _archive_number(cells[4]),
                "Qty_Sold_Kg": _archive_number(cells[5]),
                "MaxPrice": _archive_number(cells[6]),
                "AvgPrice": _archive_number(cells[8]),
            })
        except ValueError as e:
            log.warning(f"Skipping archive row {cells[1]} {cells[2]!r}: {e}")
    return pd.DataFrame(rows)


def scrape_auction_archive(pages: int = ARCHIVE_PAGES_PER_RUN) -> pd.DataFrame | None:
    """Fetch the most recent pages of the Spices Board auction archive.

    Returns the rows from the pages that loaded, or None if none did.
    """
    frames = []
    for page in range(1, pages + 1):
        df = None
        for attempt in (1, 2, 3):  # the site resets connections intermittently
            try:
                resp = requests.get(
                    SPICES_BOARD_ARCHIVE_URL, params={"page": page}, timeout=90, headers=_UA,
                )
                resp.raise_for_status()
                df = parse_archive_html(resp.text)
                break
            except Exception as e:
                log.warning(f"Spices Board archive page {page} attempt {attempt} failed: {e}")
                time.sleep(4 * attempt)
        if df is None:
            break
        if df.empty:
            log.warning(f"Spices Board archive page {page} had no auction rows")
            break
        frames.append(df)
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    log.info(
        f"Scraped {len(out)} auction rows from the Spices Board archive "
        f"({out['Date'].min():%Y-%m-%d}..{out['Date'].max():%Y-%m-%d})"
    )
    return out


def load_archive_supplement() -> pd.DataFrame:
    """Per-auctioneer archive rows backfilled for the period after the XLS."""
    path = CSV_DIR / ARCHIVE_SUPPLEMENT_CSV
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(str(path))
    df["Date"] = pd.to_datetime(df["Date"])
    return df[["Date", "Auctioneer", "Lots", "Qty_Arrived_Kg", "Qty_Sold_Kg", "MaxPrice", "AvgPrice"]]


def _load_scraped_rows() -> pd.DataFrame:
    """Rows collected by earlier runs (see `auction_scraped` in db.py)."""
    try:
        conn = get_conn()
        df = pd.read_sql(
            """SELECT date AS Date, auctioneer AS Auctioneer, lots AS Lots,
                      arrived_kg AS Qty_Arrived_Kg, sold_kg AS Qty_Sold_Kg,
                      max_price AS MaxPrice, avg_price AS AvgPrice
               FROM auction_scraped ORDER BY date""",
            conn,
        )
        conn.close()
    except Exception as e:
        log.warning(f"Could not read stored scraped auction rows ({e})")
        return pd.DataFrame()
    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"])
    return df


def load_xls_fallback() -> pd.DataFrame:
    """Load the static XLS file with historical auction data."""
    xls_path = CSV_DIR / "Small Cardamom Auction Prices.xls"
    if not xls_path.exists():
        raise FileNotFoundError(f"Auction XLS not found: {xls_path}")

    df = pd.read_html(str(xls_path), header=0)[0]
    df.columns = [
        "Date", "Auctioneer", "Lots", "Qty_Arrived_Kg",
        "Qty_Sold_Kg", "MaxPrice", "AvgPrice",
    ]
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", dayfirst=False)
    for col in ["Lots", "Qty_Arrived_Kg", "Qty_Sold_Kg", "MaxPrice", "AvgPrice"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date", "AvgPrice"])
    return df


def compute_causal_house_effects(
    df: pd.DataFrame,
    halflife_days: float = HOUSE_EFFECT_HALFLIFE_DAYS,
    shrinkage_n: float = HOUSE_EFFECT_SHRINKAGE_N,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly causal auctioneer fixed effects and house-adjusted prices.

    For each trading date `t` in chronological order:
      1. Look up each active house's *prior* exponentially-weighted paired
         log-deviation from same-day market average (strictly from dates < t),
         shrunk toward 0 via empirical Bayes: `alpha_h = w_sum / (w_cnt + shrinkage_n)`.
      2. Compute date `t`'s volume-weighted house composition effect:
         `E_t = sum(w_{h,t} * alpha_h)` and denoised index:
         `adj_price_t = avg_price_t * exp(-E_t)`.
      3. ONLY AFTER scoring date `t`, if date `t` has >= 2 auctions, update the
         exponentially-weighted paired log-deviation state for each house.

    Returns:
      - daily_effects DataFrame: [Date, house_effect_log, adj_price]
      - house_summary DataFrame: [auctioneer, premium_pct, n_obs]
    """
    if df.empty or "Auctioneer" not in df.columns:
        return pd.DataFrame(columns=["Date", "house_effect_log", "adj_price"]), pd.DataFrame(
            columns=["auctioneer", "premium_pct", "n_obs"]
        )

    decay_rate = math.log(2.0) / max(float(halflife_days), 1.0)
    # Per-house state: [ewm_sum_log_dev, ewm_weight_sum, last_date_ord, raw_count]
    state: dict[str, list] = {}

    records = []
    for dt, grp in df.sort_values("Date").groupby("Date", sort=True):
        ord_day = dt.toordinal()
        sold = grp["Qty_Sold_Kg"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
        prices = grp["AvgPrice"].to_numpy(dtype=float)
        houses = grp["Auctioneer"].to_numpy()

        total_sold = float(sold.sum())
        weights = sold / total_sold if total_sold > 0 else np.full(len(grp), 1.0 / len(grp))
        wavg = float(np.sum(prices * weights))

        # 1. Estimate today's house-mix effect strictly from prior days (< t)
        day_effect = 0.0
        for h, w in zip(houses, weights):
            st = state.get(h)
            if st is not None:
                ewm_sum, ewm_w, last_ord, _ = st
                dt_gap = max(0, ord_day - last_ord)
                decay = math.exp(-decay_rate * dt_gap)
                eff_sum = ewm_sum * decay
                eff_w = ewm_w * decay
                alpha_h = eff_sum / (eff_w + shrinkage_n)
                day_effect += float(w) * alpha_h

        # Bound single-day adjustment to a safe ±6% band
        day_effect = float(np.clip(day_effect, -0.06, 0.06))
        adj_price = wavg * math.exp(-day_effect)
        records.append({
            "Date": dt,
            "house_effect_log": day_effect,
            "adj_price": adj_price,
        })

        # 2. Update house fixed-effect state using paired same-day deviations
        if len(grp) >= 2 and wavg > 0:
            for h, p in zip(houses, prices):
                if p <= 0:
                    continue
                log_dev = float(np.clip(math.log(p / wavg), -0.15, 0.15))
                st = state.get(h)
                if st is None:
                    state[h] = [log_dev, 1.0, ord_day, 1]
                else:
                    ewm_sum, ewm_w, last_ord, raw_n = st
                    decay = math.exp(-decay_rate * max(0, ord_day - last_ord))
                    state[h] = [
                        ewm_sum * decay + log_dev,
                        ewm_w * decay + 1.0,
                        ord_day,
                        raw_n + 1,
                    ]

    # Build final house premium summary table (at latest date)
    latest_ord = df["Date"].max().toordinal()
    summary_rows = []
    for h, (ewm_sum, ewm_w, last_ord, raw_n) in state.items():
        if raw_n < 15:
            continue
        decay = math.exp(-decay_rate * max(0, latest_ord - last_ord))
        alpha_h = (ewm_sum * decay) / (ewm_w * decay + shrinkage_n)
        summary_rows.append({
            "auctioneer": h,
            "premium_pct": round((math.exp(alpha_h) - 1.0) * 100.0, 2),
            "n_obs": int(raw_n),
        })
    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values("premium_pct", ascending=False).reset_index(drop=True)

    return pd.DataFrame(records), summary_df


def aggregate_daily(df: pd.DataFrame, return_house_effects: bool = False):
    """Aggregate per-auctioneer rows to daily totals, microstructure signals,
    and the strictly causal house-mix-adjusted daily price index."""
    clean = _sanitize_raw_auctions(df)

    def _wavg(group):
        sold = group["Qty_Sold_Kg"].fillna(0.0).clip(lower=0.0)
        weights = sold / sold.sum() if sold.sum() > 0 else 1 / len(sold)
        wavg = float((group["AvgPrice"] * weights).sum())
        arrived = float(group["Qty_Arrived_Kg"].sum())
        lots = float(group["Lots"].sum())
        max_p = float(group["MaxPrice"].max())
        n = len(group)
        if n > 1 and wavg > 0:
            disp_cv = float(group["AvgPrice"].std(ddof=0) / wavg)
            range_pct = float((group["AvgPrice"].max() - group["AvgPrice"].min()) / wavg)
        else:
            disp_cv, range_pct = 0.0, 0.0
        grade_spread = (max_p / wavg - 1.0) if (wavg > 0 and pd.notna(max_p)) else np.nan
        return pd.Series({
            "Lots": lots,
            "Qty_Arrived_Kg": arrived,
            "Qty_Sold_Kg": float(sold.sum()),
            "AvgPrice": wavg,
            "MaxPrice": max_p,
            "NAuctions": float(n),
            "PriceDispCV": disp_cv,
            "PriceRangePct": range_pct,
            "UnsoldPct": max(0.0, 1.0 - float(sold.sum()) / arrived) if arrived > 0 else np.nan,
            "AvgLotKg": arrived / lots if lots > 0 else np.nan,
            "GradeSpreadPct": grade_spread,
        })

    daily = clean.groupby("Date").apply(_wavg, include_groups=False).reset_index()

    # Attach strictly causal house-mix-adjusted daily index
    effects_df, house_summary = compute_causal_house_effects(clean)
    if not effects_df.empty:
        daily = daily.merge(effects_df, on="Date", how="left")
    else:
        daily["house_effect_log"] = 0.0
        daily["adj_price"] = daily["AvgPrice"]

    daily = daily.rename(columns={
        "Date": "date",
        "Lots": "lots",
        "Qty_Arrived_Kg": "arrived_kg",
        "Qty_Sold_Kg": "sold_kg",
        "AvgPrice": "avg_price",
        "MaxPrice": "max_price",
        "NAuctions": "n_auctions",
        "PriceDispCV": "price_disp_cv",
        "PriceRangePct": "price_range_pct",
        "UnsoldPct": "unsold_pct",
        "AvgLotKg": "avg_lot_kg",
        "GradeSpreadPct": "grade_spread_pct",
    })
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
    daily = daily.sort_values("date").reset_index(drop=True)

    if return_house_effects:
        return daily, house_summary
    return daily


def _store_scraped_rows(scraped: pd.DataFrame) -> None:
    """Keep the per-auctioneer rows as scraped (the ticker cannot be replayed)."""
    try:
        rows = [
            (
                pd.Timestamp(r["Date"]).strftime("%Y-%m-%d"), str(r["Auctioneer"]),
                float(r["Lots"]), float(r["Qty_Arrived_Kg"]), float(r["Qty_Sold_Kg"]),
                float(r["MaxPrice"]), float(r["AvgPrice"]),
            )
            for _, r in scraped.iterrows()
        ]
        conn = get_conn()
        conn.executemany(
            """INSERT OR REPLACE INTO auction_scraped
               (date, auctioneer, lots, arrived_kg, sold_kg, max_price, avg_price)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        conn.commit()
        conn.close()
    except Exception as e:  # archiving raw rows must never block the daily run
        log.warning(f"Could not store raw scraped auction rows ({e})")


def collect_auction() -> pd.DataFrame:
    """Merge every auction source, aggregate to daily, upsert."""
    raw = load_xls_fallback()
    log.info(f"Loaded XLS fallback: {len(raw)} rows")

    supplement = load_archive_supplement()
    if not supplement.empty:
        log.info(f"Loaded archive supplement: {len(supplement)} rows")

    # Tonight's rows: the archive's recent pages cover the last ~15 trading
    # days in full; the ticker is kept as a fallback for the newest session.
    fresh = [
        df for df in (scrape_auction_page(), scrape_auction_archive())
        if df is not None and len(df) > 0
    ]
    if fresh:
        _store_scraped_rows(pd.concat(fresh, ignore_index=True))
    else:
        log.error(
            "No auction rows scraped tonight (ticker and archive both failed); "
            "the newest auction day may be missing until a later run"
        )

    # Later sources win on the same (date, auctioneer).
    parts = [raw, supplement, _load_scraped_rows()] + fresh
    raw = pd.concat([p for p in parts if len(p) > 0], ignore_index=True)
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw["_key"] = raw["Auctioneer"].map(_normalize_auctioneer)
    raw = raw.drop_duplicates(subset=["Date", "_key"], keep="last").drop(columns="_key")
    log.info(f"Auction rows after merging sources: {len(raw)} (latest {raw['Date'].max():%Y-%m-%d})")

    daily, house_summary = aggregate_daily(raw, return_house_effects=True)

    conn = get_conn()
    cols = list(daily.columns)
    sql = (f"INSERT OR REPLACE INTO auction_daily ({', '.join(cols)}) "
           f"VALUES ({', '.join(['?'] * len(cols))})")
    conn.executemany(sql, daily.values.tolist())

    if not house_summary.empty:
        conn.executemany(
            """INSERT OR REPLACE INTO auction_house_effects
               (auctioneer, premium_pct, n_obs, updated_at)
               VALUES (?, ?, ?, datetime('now'))""",
            house_summary[["auctioneer", "premium_pct", "n_obs"]].values.tolist(),
        )
        log.info(f"Updated causal house premium hierarchy ({len(house_summary)} houses)")

    conn.commit()
    conn.close()

    return daily

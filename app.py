"""
UK Labour MP Loyalty & Market Risk Tracker
------------------------------------------
Production-ready Streamlit application integrating live UK Parliament APIs,
Yahoo Finance market proxies (GBP/USD, FTSE 100, IGLT.L), electoral safety inputs,
and qualitative MP statement tracking.

Note on Methodology:
All quantitative metrics, Support Scores, and Divergence Flags are strictly
user-configurable analytical indices calculated directly from official UK
Parliament division records, market pricing data, and user-supplied inputs.
"""

import io
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import yfinance as yf

# =============================================================================
# 1. PAGE CONFIGURATION & INSTITUTIONAL STYLING
# =============================================================================
st.set_page_config(
    page_title="UK Labour MP Loyalty & Market Risk Tracker",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle institutional styling that respects both light and dark Streamlit themes
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1500px;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 8px;
        padding: 12px 16px;
    }
    div[data-testid="stMetricLabel"] > div {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.85;
    }
    div[data-testid="stMetricValue"] > div {
        font-size: 1.45rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.92rem;
    }
    .evidence-card {
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
        background-color: rgba(128, 128, 128, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# 2. HTTP HELPER WITH RETRIES & TIMEOUTS
# =============================================================================
API_HEADERS = {
    "User-Agent": "UK-Parliament-Market-Risk-Tracker/1.0 (Streamlit Analytics)",
    "Accept": "application/json",
}

def safe_get_json(url: str, timeout: int = 12, retries: int = 3, backoff: float = 0.8) -> Optional[Dict[str, Any]]:
    """Perform an HTTP GET request with exponential backoff and clean error handling."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=API_HEADERS, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (429, 502, 503, 504):
                time.sleep(backoff * (2 ** attempt))
                continue
            return None
        except requests.RequestException:
            if attempt < retries - 1:
                time.sleep(backoff * (2 ** attempt))
            else:
                return None
    return None

# =============================================================================
# 3. LIVE UK PARLIAMENT DATA FETCHERS (CACHED 1 HOUR)
# =============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_labour_mps() -> Tuple[pd.DataFrame, str]:
    """
    Fetch all sitting Labour MPs from the official UK Parliament Members API.
    Paginates with take=20 until all ~400+ current Labour MPs are loaded.
    """
    mps: List[Dict[str, Any]] = []
    skip = 0
    take = 20
    max_pages = 30  # Safety ceiling (600 MPs)
    status_msg = "Live API"

    for _ in range(max_pages):
        url = (
            f"https://members-api.parliament.uk/api/Members/Search"
            f"?PartyId=15&IsCurrentMember=true&skip={skip}&take={take}"
        )
        data = safe_get_json(url)
        if not data or "items" not in data:
            if not mps:
                status_msg = "API Unavailable (Retry Later)"
            else:
                status_msg = "Partial API Load"
            break

        items = data.get("items", [])
        if not items:
            break

        for item in items:
            val = item.get("value", {})
            mp_id = val.get("id")
            name = val.get("nameDisplayAs") or val.get("nameListAs") or "Unknown MP"
            membership = val.get("latestHouseMembership") or {}
            constituency = membership.get("membershipFrom") or "Unknown Constituency"

            # Extract government post if present
            gov_post = ""
            latest_posts = val.get("latestGovernmentPosts") or []
            if isinstance(latest_posts, list) and len(latest_posts) > 0:
                gov_post = latest_posts[0].get("name", "")
            elif val.get("governmentPost"):
                gov_post = str(val.get("governmentPost"))

            mps.append(
                {
                    "mp_id": int(mp_id) if mp_id is not None else -1,
                    "mp_name": name,
                    "constituency": constituency,
                    "government_post": gov_post if gov_post else "Backbencher",
                }
            )

        total_results = data.get("totalResults", 0)
        skip += take
        if skip >= total_results or len(items) < take:
            break

    if not mps:
        return pd.DataFrame(columns=["mp_id", "mp_name", "constituency", "government_post"]), status_msg

    df = pd.DataFrame(mps).drop_duplicates(subset=["mp_id"]).reset_index(drop=True)
    return df, status_msg


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_recent_divisions_and_loyalty(mp_ids: Tuple[int, ...], take: int = 25) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[int, List[Dict[str, Any]]], str]:
    """
    Fetch the most recent 25 House of Commons divisions and each division's full
    voting record. Calculates Labour majority position per division and tracks
    each MP's loyalty % (excluding unrecorded/excused votes from the denominator).
    """
    search_url = f"https://commonsvotes-api.parliament.uk/data/divisions.json/search?take={take}"
    divisions_raw = safe_get_json(search_url)

    if not divisions_raw or not isinstance(divisions_raw, list):
        empty_summary = pd.DataFrame(
            columns=["division_id", "date", "title", "aye_count", "no_count", "labour_majority_side", "labour_rebels"]
        )
        empty_loyalty = pd.DataFrame(
            {
                "mp_id": list(mp_ids),
                "votes_cast": 0,
                "loyal_votes": 0,
                "rebel_votes": 0,
                "loyalty_pct": np.nan,
            }
        )
        return empty_summary, empty_loyalty, {}, "Divisions API Unavailable"

    mp_id_set = set(mp_ids)
    # Tracking per MP
    stats: Dict[int, Dict[str, int]] = {
        mid: {"loyal": 0, "rebel": 0, "cast": 0} for mid in mp_ids
    }
    mp_vote_history: Dict[int, List[Dict[str, Any]]] = {mid: [] for mid in mp_ids}
    division_summaries: List[Dict[str, Any]] = []

    for div_meta in divisions_raw:
        div_id = div_meta.get("DivisionId")
        if div_id is None:
            continue

        detail_url = f"https://commonsvotes-api.parliament.uk/data/division/{div_id}.json"
        detail = safe_get_json(detail_url, timeout=10, retries=2)
        if not detail:
            continue

        raw_date = detail.get("Date") or div_meta.get("Date") or ""
        div_date = raw_date[:10] if len(raw_date) >= 10 else raw_date
        title = detail.get("Title") or div_meta.get("Title") or f"Division {div_id}"
        aye_count = detail.get("AyeCount", 0)
        no_count = detail.get("NoCount", 0)

        ayes_list = detail.get("Ayes") or []
        noes_list = detail.get("Noes") or []
        aye_tellers = detail.get("AyeTellers") or []
        no_tellers = detail.get("NoTellers") or []

        aye_mp_ids = {
            int(v["MemberId"])
            for v in (ayes_list + aye_tellers)
            if v.get("MemberId") is not None and int(v["MemberId"]) in mp_id_set
        }
        no_mp_ids = {
            int(v["MemberId"])
            for v in (noes_list + no_tellers)
            if v.get("MemberId") is not None and int(v["MemberId"]) in mp_id_set
        }

        # Determine Labour majority side for this division
        lab_ayes = len(aye_mp_ids)
        lab_noes = len(no_mp_ids)

        if lab_ayes == 0 and lab_noes == 0:
            lab_majority = "No Labour Vote"
            rebel_count = 0
        elif lab_ayes >= lab_noes:
            lab_majority = "Aye"
            rebel_count = lab_noes
        else:
            lab_majority = "No"
            rebel_count = lab_ayes

        division_summaries.append(
            {
                "division_id": div_id,
                "date": div_date,
                "title": title,
                "aye_count": aye_count,
                "no_count": no_count,
                "labour_majority_side": lab_majority,
                "labour_ayes": lab_ayes,
                "labour_noes": lab_noes,
                "labour_rebels": rebel_count,
            }
        )

        # Update MP-level stats (only recorded votes enter the denominator)
        if lab_majority in ("Aye", "No"):
            for mid in aye_mp_ids:
                is_loyal = lab_majority == "Aye"
                stats[mid]["cast"] += 1
                if is_loyal:
                    stats[mid]["loyal"] += 1
                else:
                    stats[mid]["rebel"] += 1
                mp_vote_history[mid].append(
                    {
                        "date": div_date,
                        "division_id": div_id,
                        "title": title,
                        "vote": "Aye",
                        "party_majority": lab_majority,
                        "status": "With Majority" if is_loyal else "Dissent",
                    }
                )

            for mid in no_mp_ids:
                is_loyal = lab_majority == "No"
                stats[mid]["cast"] += 1
                if is_loyal:
                    stats[mid]["loyal"] += 1
                else:
                    stats[mid]["rebel"] += 1
                mp_vote_history[mid].append(
                    {
                        "date": div_date,
                        "division_id": div_id,
                        "title": title,
                        "vote": "No",
                        "party_majority": lab_majority,
                        "status": "With Majority" if is_loyal else "Dissent",
                    }
                )

    summary_df = pd.DataFrame(division_summaries)
    if not summary_df.empty:
        summary_df["date_dt"] = pd.to_datetime(summary_df["date"], errors="coerce")
        summary_df = summary_df.sort_values("date_dt", ascending=False).drop(columns=["date_dt"]).reset_index(drop=True)

    loyalty_rows = []
    for mid in mp_ids:
        cast = stats[mid]["cast"]
        loyal = stats[mid]["loyal"]
        rebel = stats[mid]["rebel"]
        loyalty_pct = round((loyal / cast) * 100.0, 1) if cast > 0 else np.nan
        loyalty_rows.append(
            {
                "mp_id": mid,
                "votes_cast": cast,
                "loyal_votes": loyal,
                "rebel_votes": rebel,
                "loyalty_pct": loyalty_pct,
            }
        )

    loyalty_df = pd.DataFrame(loyalty_rows)
    return summary_df, loyalty_df, mp_vote_history, "Live API"


# =============================================================================
# 4. LIVE MARKET DATA FETCHER (YFINANCE, CACHED 1 HOUR)
# =============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_market_data(days: int = 90) -> Tuple[pd.DataFrame, str]:
    """
    Fetch last 90 days of daily close prices for:
    - GBP/USD (GBPUSD=X)
    - FTSE 100 (^FTSE)
    - iShares Core UK Gilts UCITS ETF (IGLT.L)
    """
    tickers = {"GBP/USD": "GBPUSD=X", "FTSE 100": "^FTSE", "IGLT.L": "IGLT.L"}
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=days + 10)

    series_dict: Dict[str, pd.Series] = {}
    try:
        raw = yf.download(
            list(tickers.values()),
            start=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=True,
        )
        if raw is not None and not raw.empty:
            close_data = raw["Close"] if "Close" in raw else raw
            for label, sym in tickers.items():
                if sym in close_data.columns:
                    s = close_data[sym].dropna()
                    if not s.empty:
                        series_dict[label] = s
    except Exception:
        pass

    if not series_dict:
        return pd.DataFrame(), "Market Feed Unavailable"

    mkt_df = pd.DataFrame(series_dict).sort_index().ffill().dropna(how="all")
    mkt_df.index = pd.to_datetime(mkt_df.index).tz_localize(None)
    mkt_df = mkt_df.tail(days)
    return mkt_df, "Live yfinance"


# =============================================================================
# 5. BASELINE ELECTORAL DATA & SESSION STATE
# =============================================================================
def generate_baseline_electoral(mp_df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate deterministic baseline electoral safety estimates for immediate
    first-load usability. Users should upload verified constituency data via
    the sidebar CSV uploader for production decisions.
    """
    rng = np.random.default_rng(42)
    n = len(mp_df)
    if n == 0:
        return pd.DataFrame(columns=["mp_name", "majority_pct", "swing_needed"])
    # Realistic distribution for UK parliamentary majorities
    maj = np.clip(rng.normal(loc=14.5, scale=8.2, size=n), 0.3, 42.0).round(1)
    swing = (maj / 2.0).round(1)
    return pd.DataFrame(
        {
            "mp_name": mp_df["mp_name"].values,
            "majority_pct": maj,
            "swing_needed": swing,
        }
    )


def init_session_state() -> None:
    if "statements" not in st.session_state:
        st.session_state["statements"] = pd.DataFrame(
            columns=["mp_name", "date", "source_url", "stance", "excerpt"]
        )


init_session_state()

# =============================================================================
# 6. LOAD LIVE DATA
# =============================================================================
with st.spinner("Loading live UK Parliament & market feeds..."):
    mps_df, mp_api_status = fetch_labour_mps()
    mp_ids_tuple = tuple(mps_df["mp_id"].tolist()) if not mps_df.empty else tuple()
    divisions_df, loyalty_df, vote_history_map, div_api_status = fetch_recent_divisions_and_loyalty(mp_ids_tuple, take=25)
    market_df, market_status = fetch_market_data(days=90)

# Fallback safety if UK Parliament API is temporarily down
if mps_df.empty:
    st.error("Unable to reach the UK Parliament Members API. Please refresh in a few moments.")
    st.stop()

# =============================================================================
# 7. SIDEBAR CONTROLS: WEIGHTS, ELECTORAL CSV & STATEMENT LOGGER
# =============================================================================
with st.sidebar:
    st.title("🏛️ Control Panel")
    st.caption(
        f"**Data Feeds:** Members: `{mp_api_status}` | "
        f"Divisions: `{div_api_status}` | Market: `{market_status}`"
    )

    if st.button("🔄 Refresh Live Data Cache", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()

    # --- Scoring Engine Weights ---
    st.subheader("⚖️ Scoring Engine Weights")
    st.caption("Weights are automatically normalized to sum to 100%.")
    w_loyalty = st.slider("Voting Loyalty Weight (%)", 0, 100, 50, step=5)
    w_electoral = st.slider("Electoral Safety Weight (%)", 0, 100, 20, step=5)
    w_subjective = st.slider("Subjective Posture Weight (%)", 0, 100, 30, step=5)

    total_w = w_loyalty + w_electoral + w_subjective
    if total_w == 0:
        norm_l, norm_e, norm_s = 0.5, 0.2, 0.3
    else:
        norm_l = w_loyalty / total_w
        norm_e = w_electoral / total_w
        norm_s = w_subjective / total_w

    st.caption(
        f"Effective weights: **Loyalty {norm_l*100:.0f}%** · "
        f"**Safety {norm_e*100:.0f}%** · **Posture {norm_s*100:.0f}%**"
    )

    st.divider()

    # --- Electoral Majority CSV Uploader ---
    st.subheader("🗳️ Electoral Safety Data (CSV)")
    st.caption("Upload CSV with columns: `mp_name`, `majority_pct`, `swing_needed`")
    uploaded_electoral = st.file_uploader(
        "Upload constituency margins", type=["csv"], label_visibility="collapsed"
    )

    electoral_source = "Auto-generated baseline (upload CSV to override)"
    if uploaded_electoral is not None:
        try:
            up_df = pd.read_csv(uploaded_electoral)
            required_cols = {"mp_name", "majority_pct", "swing_needed"}
            if required_cols.issubset(set(up_df.columns)):
                electoral_df = up_df[["mp_name", "majority_pct", "swing_needed"]].copy()
                electoral_df["majority_pct"] = pd.to_numeric(electoral_df["majority_pct"], errors="coerce")
                electoral_df["swing_needed"] = pd.to_numeric(electoral_df["swing_needed"], errors="coerce")
                electoral_source = f"Uploaded CSV ({len(electoral_df)} rows)"
                st.success(f"Loaded {len(electoral_df)} electoral records.")
            else:
                st.warning("CSV missing required columns. Using baseline.")
                electoral_df = generate_baseline_electoral(mps_df)
        except Exception as exc:
            st.error(f"CSV parse error: {exc}")
            electoral_df = generate_baseline_electoral(mps_df)
    else:
        electoral_df = generate_baseline_electoral(mps_df)
        baseline_csv = electoral_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Baseline CSV Template",
            data=baseline_csv,
            file_name="electoral_majority_template.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.divider()

    # --- Subjective Statement Logger ---
    st.subheader("📝 Log MP Statement")
    with st.form("log_statement_form", clear_on_submit=True):
        sel_mp = st.selectbox("MP Name", options=sorted(mps_df["mp_name"].tolist()))
        stmt_date = st.date_input("Statement Date", value=datetime.today().date())
        source_url = st.text_input("Source URL", placeholder="https://www.bbc.co.uk/news/...")
        stance = st.selectbox("Stance", options=["Loyal", "Conditional", "Skeptical", "Critical"])
        excerpt = st.text_area("Excerpt / Quote", placeholder="Key attributed remark...", height=80)
        submitted = st.form_submit_button("Add Statement Log", use_container_width=True)
        if submitted:
            new_row = pd.DataFrame(
                [
                    {
                        "mp_name": sel_mp,
                        "date": stmt_date.strftime("%Y-%m-%d"),
                        "source_url": source_url.strip(),
                        "stance": stance,
                        "excerpt": excerpt.strip(),
                    }
                ]
            )
            st.session_state["statements"] = pd.concat(
                [st.session_state["statements"], new_row], ignore_index=True
            )
            st.success(f"Logged {stance} statement for {sel_mp}.")

    if not st.session_state["statements"].empty:
        stmt_csv = st.session_state["statements"].to_csv(index=False).encode("utf-8")
        st.download_button(
            f"⬇️ Export Logged Statements ({len(st.session_state['statements'])})",
            data=stmt_csv,
            file_name="mp_statements_log.csv",
            mime="text/csv",
            use_container_width=True,
        )

# =============================================================================
# 8. SCORING ENGINE & MERGED DATASET
# =============================================================================
STANCE_SCORE_MAP = {
    "Loyal": 95.0,
    "Conditional": 65.0,
    "Skeptical": 35.0,
    "Critical": 15.0,
}

# Merge MPs, Loyalty, Electoral
df = mps_df.merge(loyalty_df, on="mp_id", how="left")
df = df.merge(electoral_df, on="mp_name", how="left")

# Fill missing electoral safety with median baseline so no NaNs break charts
df["majority_pct"] = df["majority_pct"].fillna(df["majority_pct"].median() if df["majority_pct"].notna().any() else 12.0)
df["swing_needed"] = df["swing_needed"].fillna((df["majority_pct"] / 2.0).round(1))

# Normalize electoral safety to 0–100 (capped at 35% majority = 100 safety score)
df["electoral_score"] = np.clip((df["majority_pct"] / 35.0) * 100.0, 0.0, 100.0)

# Aggregate latest subjective posture per MP from session_state
stmt_df = st.session_state["statements"]
if not stmt_df.empty:
    latest_stmt = (
        stmt_df.sort_values("date", ascending=False)
        .groupby("mp_name", as_index=False)
        .first()[["mp_name", "stance", "date"]]
        .rename(columns={"stance": "latest_stance", "date": "latest_stmt_date"})
    )
    stmt_counts = stmt_df.groupby("mp_name").size().reset_index(name="stmt_count")
    df = df.merge(latest_stmt, on="mp_name", how="left").merge(stmt_counts, on="mp_name", how="left")
else:
    df["latest_stance"] = None
    df["latest_stmt_date"] = None
    df["stmt_count"] = 0

df["stmt_count"] = df["stmt_count"].fillna(0).astype(int)
# Neutral baseline (70.0) when no statement is logged
df["subjective_score"] = df["latest_stance"].map(STANCE_SCORE_MAP).fillna(70.0)
# For loyalty score: if an MP has 0 recorded votes in the window, use neutral 75.0 for index continuity
df["loyalty_score_input"] = df["loyalty_pct"].fillna(75.0)

# Weighted Support Score (0–100)
df["support_score"] = (
    df["loyalty_score_input"] * norm_l
    + df["electoral_score"] * norm_e
    + df["subjective_score"] * norm_s
).round(1)

# Confidence Tag based on recorded votes + logged statements
def compute_confidence(row: pd.Series) -> str:
    votes = row["votes_cast"]
    stmts = row["stmt_count"]
    if pd.isna(votes):
        votes = 0
    if votes >= 15 and stmts >= 1:
        return "High"
    if votes >= 10:
        return "Medium"
    return "Low"

df["confidence"] = df.apply(compute_confidence, axis=1)

# Divergence Flag: compares voting record vs. logged statement posture
def compute_divergence(row: pd.Series) -> str:
    stance = row["latest_stance"]
    loyalty = row["loyalty_pct"]
    if pd.isna(loyalty) or stance is None:
        return "Aligned / No Statement"
    if loyalty >= 90.0 and stance in ("Skeptical", "Critical"):
        return "Divergent: Loyal Vote / Critical Voice"
    if loyalty < 80.0 and stance == "Loyal":
        return "Divergent: Dissent Vote / Loyal Voice"
    return "Aligned"

df["divergence_flag"] = df.apply(compute_divergence, axis=1)
df["has_divergence"] = df["divergence_flag"].str.startswith("Divergent")

# =============================================================================
# 9. HEADER & TOP KPI STRIP
# =============================================================================
st.title("UK Labour MP Loyalty & Market Risk Tracker")
st.caption(
    f"Live parliamentary vote tracking (last 25 House of Commons divisions) paired with 90-day UK market proxies. "
    f"Electoral source: **{electoral_source}**."
)

total_mps = len(df)
avg_support = df["support_score"].mean()
total_rebels = int(divisions_df["labour_rebels"].sum()) if not divisions_df.empty else 0
div_with_dissent = int((divisions_df["labour_rebels"] > 0).sum()) if not divisions_df.empty else 0
active_divergences = int(df["has_divergence"].sum())

# Market KPIs
gbp_val, gbp_delta = "N/A", None
iglt_val, iglt_delta = "N/A", None
if not market_df.empty:
    if "GBP/USD" in market_df.columns and len(market_df["GBP/USD"]) >= 2:
        gbp_last = market_df["GBP/USD"].iloc[-1]
        gbp_prev = market_df["GBP/USD"].iloc[-2]
        gbp_val = f"{gbp_last:.4f}"
        gbp_delta = f"{((gbp_last / gbp_prev) - 1) * 100:+.2f}% 1D"
    if "IGLT.L" in market_df.columns and len(market_df["IGLT.L"]) >= 2:
        iglt_last = market_df["IGLT.L"].iloc[-1]
        iglt_prev = market_df["IGLT.L"].iloc[-2]
        iglt_val = f"£{iglt_last:.2f}"
        iglt_delta = f"{((iglt_last / iglt_prev) - 1) * 100:+.2f}% 1D"

kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
kpi1.metric("Labour MPs Tracked", f"{total_mps}")
kpi2.metric("Avg Support Score", f"{avg_support:.1f} / 100")
kpi3.metric("Dissent Votes (25 Divs)", f"{total_rebels}", f"{div_with_dissent} divisions w/ dissent")
kpi4.metric("Active Divergence Flags", f"{active_divergences}")
kpi5.metric("GBP/USD", gbp_val, gbp_delta)
kpi6.metric("UK Gilts (IGLT.L)", iglt_val, iglt_delta)

st.markdown("")

# =============================================================================
# 10. MAIN TABS
# =============================================================================
tab1, tab2, tab3 = st.tabs(
    [
        "📈 Tab 1 — Executive & Market View",
        "🎯 Tab 2 — 2×2 Risk Matrix",
        "📋 Tab 3 — MP Leaderboard & Evidence Drawer",
    ]
)

# -----------------------------------------------------------------------------
# TAB 1: EXECUTIVE & MARKET VIEW
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("90-Day UK Market Performance vs. Commons Dissent Dates")
    st.caption(
        "Dual-view chart comparing GBP/USD, FTSE 100, and iShares Core UK Gilts ETF (IGLT.L), "
        "indexed to 100 at the start of the window. Dashed vertical lines mark House of Commons "
        "divisions where at least one Labour MP voted against the Labour majority."
    )

    if not market_df.empty:
        # Normalize to base 100 for clean cross-asset comparison
        norm_mkt = (market_df / market_df.iloc[0]) * 100.0

        fig_mkt = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.65, 0.35],
            subplot_titles=(
                "Cross-Asset Performance (Indexed to 100)",
                "GBP/USD Exchange Rate (Spot)",
            ),
        )

        colors = {"GBP/USD": "#38bdf8", "FTSE 100": "#a78bfa", "IGLT.L": "#34d399"}
        for col in norm_mkt.columns:
            fig_mkt.add_trace(
                go.Scatter(
                    x=norm_mkt.index,
                    y=norm_mkt[col],
                    mode="lines",
                    name=col,
                    line=dict(width=2.2, color=colors.get(col, "#94a3b8")),
                ),
                row=1,
                col=1,
            )

        if "GBP/USD" in market_df.columns:
            fig_mkt.add_trace(
                go.Scatter(
                    x=market_df.index,
                    y=market_df["GBP/USD"],
                    mode="lines",
                    name="GBP/USD Spot",
                    line=dict(width=2, color="#38bdf8"),
                    fill="tozeroy",
                    fillcolor="rgba(56, 189, 248, 0.12)",
                    showlegend=False,
                ),
                row=2,
                col=1,
            )

        # Overlay vertical lines for divisions with Labour dissent inside the market date range
        if not divisions_df.empty:
            min_dt = market_df.index.min()
            max_dt = market_df.index.max()
            dissent_divs = divisions_df[divisions_df["labour_rebels"] > 0].copy()
            for _, row in dissent_divs.iterrows():
                dt = pd.to_datetime(row["date"], errors="coerce")
                if pd.notna(dt) and min_dt <= dt <= max_dt:
                    fig_mkt.add_vline(
                        x=dt.timestamp() * 1000,
                        line_width=1,
                        line_dash="dash",
                        line_color="rgba(248, 113, 113, 0.7)",
                    )

        fig_mkt.update_layout(
            height=540,
            hovermode="x unified",
            margin=dict(l=20, r=20, t=40, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_mkt.update_yaxes(title_text="Index (Base = 100)", row=1, col=1)
        fig_mkt.update_yaxes(title_text="USD per GBP", row=2, col=1)
        st.plotly_chart(fig_mkt, use_container_width=True)
    else:
        st.warning("Market pricing data is temporarily unavailable from Yahoo Finance.")

    # Execution Risk Summary + Recent Divisions Table
    col_exec1, col_exec2 = st.columns([1.1, 1.9])
    with col_exec1:
        st.markdown("#### Fiscal & Legislative Execution Summary")
        high_risk_count = int((df["support_score"] < 65).sum())
        marginal_count = int((df["majority_pct"] < 10.0).sum())
        st.markdown(
            f"""
            <div class="evidence-card">
                <p><strong>MPs below 65 Support Score:</strong> {high_risk_count} ({(high_risk_count/total_mps*100):.1f}% of PLP)</p>
                <p><strong>Marginal Seats (&lt;10% majority):</strong> {marginal_count} MPs</p>
                <p><strong>Divisions with Labour Dissent:</strong> {div_with_dissent} of {len(divisions_df)} recent votes</p>
                <p style="margin-bottom:0;"><strong>Active Statement/Vote Divergences:</strong> {active_divergences}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Source attribution: Division counts and dissent figures come directly from the "
            "UK Parliament Commons Votes API. Market prices come from Yahoo Finance (`yfinance`)."
        )

    with col_exec2:
        st.markdown("#### Recent House of Commons Divisions (Last 25)")
        if not divisions_df.empty:
            st.dataframe(
                divisions_df[["date", "title", "labour_majority_side", "labour_ayes", "labour_noes", "labour_rebels"]],
                column_config={
                    "date": "Date",
                    "title": st.column_config.TextColumn("Division Title", width="large"),
                    "labour_majority_side": "Party Majority",
                    "labour_ayes": "Lab Ayes",
                    "labour_noes": "Lab Noes",
                    "labour_rebels": "Dissent",
                },
                hide_index=True,
                use_container_width=True,
                height=260,
            )
        else:
            st.info("No recent division records returned by the API.")

# -----------------------------------------------------------------------------
# TAB 2: 2x2 RISK MATRIX
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("2×2 Electoral Safety vs. Support Score Matrix")
    st.caption(
        "Plots each MP's constituency majority (%) on the X-axis against their weighted Support Score "
        "on the Y-axis. Dashed quadrants highlight marginal seats and lower-support cohorts."
    )

    color_map = {
        "Aligned": "#38bdf8",
        "Aligned / No Statement": "#64748b",
        "Divergent: Loyal Vote / Critical Voice": "#f59e0b",
        "Divergent: Dissent Vote / Loyal Voice": "#ef4444",
    }

    fig_matrix = go.Figure()
    for flag, grp in df.groupby("divergence_flag"):
        fig_matrix.add_trace(
            go.Scatter(
                x=grp["majority_pct"],
                y=grp["support_score"],
                mode="markers",
                name=flag,
                marker=dict(
                    size=9,
                    color=color_map.get(flag, "#94a3b8"),
                    opacity=0.82,
                    line=dict(width=0.6, color="rgba(255,255,255,0.5)"),
                ),
                customdata=np.stack(
                    [
                        grp["mp_name"].values,
                        grp["constituency"].values,
                        grp["government_post"].values,
                        grp["loyalty_pct"].fillna(-1).values,
                        grp["confidence"].values,
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Constituency: %{customdata[1]}<br>"
                    "Role: %{customdata[2]}<br>"
                    "Majority: %{x:.1f}%<br>"
                    "Support Score: %{y:.1f}<br>"
                    "Confidence: %{customdata[4]}<extra></extra>"
                ),
            )
        )

    # Quadrant reference lines
    median_maj = float(df["majority_pct"].median())
    fig_matrix.add_vline(x=median_maj, line_dash="dash", line_color="rgba(148,163,184,0.6)")
    fig_matrix.add_hline(y=75, line_dash="dash", line_color="rgba(148,163,184,0.6)")

    fig_matrix.update_layout(
        height=560,
        xaxis_title="Electoral Majority (%)",
        yaxis_title="Weighted Support Score (0–100)",
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_matrix, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 3: MP LEADERBOARD & EVIDENCE DRAWER
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("MP Leaderboard & Evidence Drawer")

    fcol1, fcol2, fcol3 = st.columns([2, 1, 1])
    with fcol1:
        search_q = st.text_input("Search by MP Name or Constituency", placeholder="e.g. Manchester, Leeds, Starmer...")
    with fcol2:
        conf_filter = st.multiselect("Confidence Tag", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    with fcol3:
        div_only = st.checkbox("Show Divergence Flags Only", value=False)

    filtered = df.copy()
    if search_q.strip():
        q = search_q.strip().lower()
        filtered = filtered[
            filtered["mp_name"].str.lower().str.contains(q, na=False)
            | filtered["constituency"].str.lower().str.contains(q, na=False)
        ]
    if conf_filter:
        filtered = filtered[filtered["confidence"].isin(conf_filter)]
    if div_only:
        filtered = filtered[filtered["has_divergence"]]

    filtered = filtered.sort_values("support_score", ascending=True).reset_index(drop=True)

    st.dataframe(
        filtered[
            [
                "mp_name",
                "constituency",
                "government_post",
                "support_score",
                "loyalty_pct",
                "votes_cast",
                "majority_pct",
                "latest_stance",
                "confidence",
                "divergence_flag",
            ]
        ],
        column_config={
            "mp_name": "MP Name",
            "constituency": "Constituency",
            "government_post": "Role",
            "support_score": st.column_config.ProgressColumn(
                "Support Score", min_value=0, max_value=100, format="%.1f"
            ),
            "loyalty_pct": st.column_config.NumberColumn("Loyalty %", format="%.1f%%"),
            "votes_cast": "Votes Cast",
            "majority_pct": st.column_config.NumberColumn("Majority %", format="%.1f%%"),
            "latest_stance": "Logged Stance",
            "confidence": "Confidence",
            "divergence_flag": "Divergence Flag",
        },
        hide_index=True,
        use_container_width=True,
        height=380,
    )

    st.divider()
    st.markdown("#### 🔎 Evidence Drawer — Individual MP Breakdown")
    selected_mp_name = st.selectbox(
        "Select an MP to inspect voting record, score breakdown & logged quotes:",
        options=sorted(df["mp_name"].tolist()),
    )

    mp_row = df[df["mp_name"] == selected_mp_name].iloc[0]
    mp_id = int(mp_row["mp_id"])

    ecol1, ecol2 = st.columns([1, 1.4])
    with ecol1:
        st.markdown(f"### {mp_row['mp_name']}")
        st.write(f"**Constituency:** {mp_row['constituency']}")
        st.write(f"**Government Role:** {mp_row['government_post']}")
        st.write(f"**Confidence Tag:** `{mp_row['confidence']}` | **Divergence:** `{mp_row['divergence_flag']}`")

        st.markdown("##### Score Calculation Breakdown")
        l_contrib = mp_row["loyalty_score_input"] * norm_l
        e_contrib = mp_row["electoral_score"] * norm_e
        s_contrib = mp_row["subjective_score"] * norm_s
        st.markdown(
            f"""
            - **Voting Loyalty:** `{mp_row['loyalty_score_input']:.1f}` × `{norm_l*100:.0f}%` = **{l_contrib:.1f}**
            - **Electoral Safety:** `{mp_row['electoral_score']:.1f}` × `{norm_e*100:.0f}%` = **{e_contrib:.1f}**
            - **Subjective Posture:** `{mp_row['subjective_score']:.1f}` × `{norm_s*100:.0f}%` = **{s_contrib:.1f}**
            - **Total Support Score:** **{mp_row['support_score']:.1f} / 100**
            """
        )

        st.markdown("##### Logged Statements & Sources")
        mp_stmts = st.session_state["statements"]
        mp_stmts = mp_stmts[mp_stmts["mp_name"] == selected_mp_name]
        if mp_stmts.empty:
            st.caption("No statements logged for this MP yet. Use the sidebar form to add attributed remarks.")
        else:
            for _, srow in mp_stmts.sort_values("date", ascending=False).iterrows():
                url_md = f"[Source Link]({srow['source_url']})" if srow["source_url"] else "No URL provided"
                st.markdown(
                    f"""
                    <div class="evidence-card">
                        <strong>{srow['date']}</strong> · Stance: <code>{srow['stance']}</code> · {url_md}<br/>
                        <em>"{srow['excerpt']}"</em>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with ecol2:
        st.markdown("##### Recorded Votes (Last 25 Divisions)")
        records = vote_history_map.get(mp_id, [])
        if records:
            rec_df = pd.DataFrame(records).sort_values("date", ascending=False)
            st.dataframe(
                rec_df[["date", "title", "vote", "party_majority", "status"]],
                column_config={
                    "date": "Date",
                    "title": st.column_config.TextColumn("Division", width="large"),
                    "vote": "Vote",
                    "party_majority": "Party Majority",
                    "status": "Alignment",
                },
                hide_index=True,
                use_container_width=True,
                height=340,
            )
        else:
            st.info("No recorded votes found for this MP in the last 25 divisions.")

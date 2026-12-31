import gzip
import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
GEO_DIR = os.path.join(DATA_DIR, "geo")

st.set_page_config(
    page_title="SAFE – Food Security",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.title("SAFE: Food Security Dashboard")

CINCINNATI_PLACE = "3915000"          # City of Cincinnati (place geoid)
COVERAGE_RANGE = [0.5, 1.0]           # colour scale for pre-charity coverage (same as the original map)


def _coverage_scale(lo=COVERAGE_RANGE[0], hi=COVERAGE_RANGE[1]):
    """Banded colour scale: below 90% reds, 90-95% yellows, 95-100% greens (deeper green nearer 100%)."""
    pos = lambda v: round((v - lo) / (hi - lo), 4)
    eps = 0.0005   # hard band edges: stops may not share a position (the colour bar would blend across the band)
    return [
        [0.0, "#7F0000"], [pos(0.90) - eps, "#F4978E"],        # reds: darkest at the low end
        [pos(0.90), "#E6A800"], [pos(0.95) - eps, "#FFF59D"],  # yellows: golden at 90% to pale yellow at 95%
        [pos(0.95), "#C8E6A0"], [1.0, "#00662E"],              # greens: light at 95% to deep green at 100%
    ]


COVERAGE_SCALE = _coverage_scale()
# Charitable contributions are shown only as the combined total of all organizations. Any column naming a provider or
# agency is refused, so individual organizations can never be exposed by a data file or by the export button.
FORBIDDEN_WORDS = ("freestore", "lasoupe", "la_soupe", "lastmile", "last_mile", "provider", "agency", "organization")


def _blocked_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if any(w in str(c).lower() for w in FORBIDDEN_WORDS)]


def tract_charity_ready(df) -> bool:
    """True when the tract file carries the aggregate charitable columns (re-run notebook 91 to add them)."""
    return df is not None and {"charity_pct", "charity_meals", "charity_data_available"} <= set(df.columns)


def with_post_charity(td: pd.DataFrame) -> pd.DataFrame:
    """Adds post-charity coverage and gap. Tract gap nets charity inside the tract and is floored at 0 (same rule as the pipeline).
    Tracts without complete charitable data are left blank, never treated as zero."""
    d = td.copy()
    avail = d["charity_data_available"].astype(str).str.lower().eq("true")
    d["post_cov"] = (d["pre_charity_coverage"] + d["charity_pct"]).where(avail)
    d["post_gap"] = (d["gap_meals"] - d["charity_meals"]).clip(lower=0).where(avail)
    return d


# ─── Data loading ──────────────────────────────────────────────────────────────

def _read_csv(name: str, **kw):
    path = os.path.join(DATA_DIR, name)
    return pd.read_csv(path, **kw) if os.path.exists(path) else None


@st.cache_data
def load_neighborhoods():
    df = _read_csv("neighborhoods_monthly.csv")
    if df is None:
        return None
    bad = _blocked_columns(df)
    if bad:
        raise ValueError(f"neighborhoods_monthly.csv contains provider-level columns {bad}; refusing to load.")
    df["date"] = pd.to_datetime({"year": df["year"], "month": df["month"], "day": 1})
    df = df.sort_values(["date", "SNA_NAME"]).reset_index(drop=True)
    df["month_year"] = df["date"].dt.strftime("%b %Y")
    df["meal_gap"] = 1 - df["pre_charity_coverage"]
    df["charity_data_available"] = df["charity_data_available"].astype(bool)
    return df


@st.cache_data
def load_geojson():
    with open(os.path.join(DATA_DIR, "shapefile", "cincinnati_sna.geojson")) as f:
        gj = json.load(f)
    for i, feat in enumerate(gj["features"]):
        feat["id"] = i
    return gj


def _add_date(df):
    if df is None:
        return None
    df["date"] = pd.to_datetime({"year": df["year"], "month": df["month"], "day": 1})
    return df


@st.cache_data
def load_national():
    """All national data files, or None for any that is missing."""
    cities = _read_csv("cities_monthly.csv", dtype={"place_geoid": str, "state_fips": str})
    msas = _read_csv("msas_monthly.csv", dtype={"cbsa_code": str})
    states = _read_csv("states_monthly.csv", dtype={"state_fips": str})
    tracts = _read_csv("tracts_latest.csv.gz", dtype={"tract_geoid": str, "state_fips": str, "cbsa_code": str})
    city_tracts = _read_csv("city_tracts.csv", dtype={"place_geoid": str, "tract_geoid": str})
    msa_states = _read_csv("msa_states.csv", dtype={"cbsa_code": str, "state_fips": str})
    sv = _read_csv(os.path.join("geo", "states_view.csv"), dtype={"state_fips": str})
    cxy = _read_csv(os.path.join("geo", "cities_xy.csv"), dtype={"place_geoid": str})
    mxy = _read_csv(os.path.join("geo", "msas_xy.csv"), dtype={"cbsa_code": str})
    meta = None
    mp = os.path.join(DATA_DIR, "export_meta.json")
    if os.path.exists(mp):
        with open(mp) as f:
            meta = json.load(f)
    for d in (cities, msas, states):
        _add_date(d)
    for d in (cities, msas, states, tracts):
        if d is not None and _blocked_columns(d):
            raise ValueError(f"a national data file contains provider-level columns {_blocked_columns(d)}; refusing to load.")
    return dict(cities=cities, msas=msas, states=states, tracts=tracts, city_tracts=city_tracts, msa_states=msa_states,
                states_view=sv, cities_xy=cxy, msas_xy=mxy, meta=meta)


@st.cache_data
def load_tract_geometry(state_fips: str):
    path = os.path.join(GEO_DIR, "tracts", f"{state_fips}.geojson.gz")
    if not os.path.exists(path):
        return None
    with gzip.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def tract_geojson_for(tract_ids, state_fips_list):
    """GeoJSON containing only the wanted tracts (from one or more state files)."""
    wanted = set(tract_ids)
    feats = []
    for ss in state_fips_list:
        gj = load_tract_geometry(ss)
        if gj:
            feats += [f for f in gj["features"] if f["properties"]["GEOID"] in wanted]
    return {"type": "FeatureCollection", "features": feats}


def view_for_geojson(gj):
    """Centre and zoom that fit a GeoJSON's bounding box."""
    xs, ys = [], []

    def walk(c):
        if c and isinstance(c[0], (int, float)):
            xs.append(c[0]); ys.append(c[1])
        else:
            for k in c:
                walk(k)
    for f in gj["features"]:
        walk(f["geometry"]["coordinates"])
    if not xs:
        return {"lat": 39.5, "lon": -98.35}, 3.2
    dx, dy = max(max(xs) - min(xs), 0.02), max(max(ys) - min(ys), 0.02)
    zoom = float(np.clip(min(np.log2(630 / dx), np.log2(380 / dy)) - 0.3, 4.0, 13.0))
    return {"lat": (min(ys) + max(ys)) / 2, "lon": (min(xs) + max(xs)) / 2}, zoom


nb = load_neighborhoods()
geojson = load_geojson()

if nb is None:
    st.error("data/neighborhoods_monthly.csv is missing. Run notebook 91_dashboard_export and copy its files into the data/ folder.")
    st.stop()

month_year_order = nb.drop_duplicates("date").sort_values("date")["month_year"].tolist()

# ─── Tabs ─────────────────────────────────────────────────────────────────────

tab1, tab2, tab_nat, tab3, tab4, tab5 = st.tabs(
    ["📊 Trends", "🗺️ Coverage Map", "🌎 National View", "🥗 Food Resources", "📋 Provider Data Support", "🔭 Future Enhancements"]
)

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 – Trends
# ══════════════════════════════════════════════════════════════════════════════

with tab1:

    # ── Stacked bar: one chart per neighborhood, chosen via dropdown ───────────

    st.subheader("Meal Coverage by Source")

    sna_list = sorted(nb["SNA_NAME"].unique())

    COVERAGE_COLS = ["income_pct", "snap_pct", "school_pct", "charity_pct"]
    LABEL_MAP = {
        "income_pct": "Income",
        "snap_pct": "SNAP",
        "school_pct": "CPS",
        "charity_pct": "Charitable (all organizations)",
    }
    COLOR_MAP = {"Income": "#4C9BE8", "SNAP": "#F4A442", "CPS": "#5CB85C", "Charitable (all organizations)": "#9B59B6"}

    charity_months = (
        nb[nb["charity_data_available"]].drop_duplicates("date").sort_values("date")["month_year"].tolist()
    )

    col_filter, col_btn = st.columns([3, 1])
    with col_filter:
        default_sel = ["Avondale", "East Price Hill", "Lower Price Hill", "West Price Hill", "Villages at Roll Hill"]
        selected = st.multiselect(
            "Select Neighborhood(s)",
            sna_list,
            default=[s for s in default_sel if s in sna_list],
        )
    with col_btn:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        # Export: charitable contributions appear only as the combined total of all organizations
        # The provider-name guard runs on the underlying columns BEFORE the aggregate columns are renamed
        # (the friendly names contain the word "organizations", which the guard would otherwise remove).
        export_df = nb.drop(columns=["date", "month_year", "meal_gap", "gap_meals"], errors="ignore")
        export_df = export_df.drop(columns=_blocked_columns(export_df), errors="ignore").rename(
            columns={
                "charity_meals": "charitable_meals_all_organizations",
                "charity_pct": "charitable_pct_all_organizations",
                "charity_data_available": "charitable_data_available",
            }
        )
        st.download_button(
            label="⬇️ Export Full Dataset",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="safe_full_data.csv",
            mime="text/csv",
            width="stretch",
            type="primary",
        )
        st.caption("Charitable contributions are exported only as the combined total of all organizations.")

    cutoff = nb["date"].max() - pd.DateOffset(months=23)

    if not selected:
        st.info("Select at least one neighborhood above to view charts.")
    else:
        n_cols = min(len(selected), 3)
        for row_start in range(0, len(selected), n_cols):
            row_snas = selected[row_start: row_start + n_cols]
            cols = st.columns(len(row_snas))
            for col, sna in zip(cols, row_snas):
                with col:
                    df_sna = nb[(nb["SNA_NAME"] == sna) & (nb["date"] >= cutoff)].copy()
                    df_bar = df_sna.melt(
                        id_vars=["month_year", "date"],
                        value_vars=COVERAGE_COLS,
                        var_name="Source",
                        value_name="Coverage",
                    ).assign(Source=lambda x: x["Source"].map(LABEL_MAP))
                    # no charitable data for a month is "not reported", not zero: leave that bar out
                    df_bar = df_bar.dropna(subset=["Coverage"])
                    top = df_bar.groupby("month_year")["Coverage"].sum().max() if len(df_bar) else 1.0
                    fig_bar = px.bar(
                        df_bar,
                        x="month_year",
                        y="Coverage",
                        color="Source",
                        barmode="stack",
                        title=f"Meal Coverage – {sna}",
                        labels={"month_year": "Month / Year", "Coverage": "% of Meals Covered"},
                        color_discrete_map=COLOR_MAP,
                        category_orders={
                            "month_year": month_year_order,
                            "Source": list(LABEL_MAP.values()),
                        },
                    )
                    fig_bar.add_hline(y=1, line_dash="dot", line_color="gray", opacity=0.6)
                    fig_bar.update_xaxes(tickangle=45)
                    fig_bar.update_layout(
                        yaxis_tickformat=".0%",
                        yaxis_range=[0, max(1.0, float(top)) * 1.03],
                        height=450,
                        legend=dict(orientation="h", yanchor="top", y=-0.35, xanchor="left", x=0),
                    )
                    st.plotly_chart(fig_bar, width="stretch")

        if charity_months:
            st.caption(
                "Charitable contributions combine all participating organizations and are shown only for months in which "
                f"all providers reported ({charity_months[0]}" + (f" – {charity_months[-1]}" if len(charity_months) > 1 else "") +
                "). Months without a charitable bar have no charitable data; that does not mean zero. "
                "Coverage can exceed 100% where charitable meals are made available in a neighborhood."
            )

    # ── Line chart: meal gap across all neighborhoods ─────────────────────────

    st.subheader("Meal Gap by Neighborhood")
    st.caption(
        "Meal gap = 1 − pre-charity coverage.  "
        "Values above 0 indicate meals not yet covered by income, SNAP, or CPS."
    )

    df_line = nb[nb["date"] >= cutoff]
    fig_line = px.line(
        df_line[df_line["SNA_NAME"].isin(selected)] if selected else df_line,
        x="date",
        y="meal_gap",
        color="SNA_NAME",
        title="Meal Gap Over Time",
        labels={
            "date": "Month / Year",
            "meal_gap": "Meal Gap (1 − Pre-Charity Coverage)",
            "SNA_NAME": "Neighborhood",
        },
    )
    fig_line.update_xaxes(tickangle=45, tickformat="%b %Y")
    fig_line.update_traces(line=dict(width=1.5), opacity=0.85)
    fig_line.update_layout(
        legend_title_text="Neighborhood",
        yaxis_tickformat=".0%",
        height=520,
    )
    st.plotly_chart(fig_line, width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 – Coverage Heat Map (neighborhoods or census tracts)
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    latest_date = nb["date"].max()
    c_lvl, c_basis = st.columns(2)
    with c_lvl:
        view = st.radio("Map level", ["Neighborhoods", "Census tracts"], horizontal=True, key="cov_view")
    with c_basis:
        basis = st.radio("Coverage shown", ["Pre-charity", "Post-charity"], horizontal=True, key="cov_basis",
                         help="Post-charity adds the meals made available by charitable organizations (all organizations combined) to the pre-charity coverage.")
    post = basis == "Post-charity"
    cov_label = "Post-Charity Coverage" if post else "Pre-Charity Coverage"
    if post:
        st.caption("Post-charity coverage = (income + SNAP + school meals + charitable meals from all organizations) ÷ meals needed. "
                   "It can exceed 100% where charitable meals are made available in a neighborhood; the colour scale tops out at 100%.")

    if view == "Neighborhoods":
        st.subheader(f"{cov_label} by Neighborhood – {latest_date.strftime('%B %Y')}")

        df_latest = nb[nb["date"] == latest_date][["SNA_NAME", "pre_charity_coverage", "charity_pct", "charity_data_available"]].copy()
        if post:
            # months without complete charitable data are left blank rather than treated as zero
            df_latest["cov"] = (df_latest["pre_charity_coverage"] + df_latest["charity_pct"]).where(df_latest["charity_data_available"])
            if df_latest["cov"].isna().all():
                st.info("Charitable-meal data is not available for this month, so post-charity coverage cannot be shown.")
        else:
            df_latest["cov"] = df_latest["pre_charity_coverage"]

        # Detect the neighborhood name field from the GeoJSON properties
        sample_props = geojson["features"][0]["properties"] if geojson["features"] else {}
        sna_col_candidates = ["SNA_NAME", "SNA_Name", "NHOOD", "NAME", "SNA"]
        sna_col = next((c for c in sna_col_candidates if c in sample_props), None)

        if sna_col is None:
            st.error(
                f"Could not find a neighborhood name field in the GeoJSON. "
                f"Available fields: {list(sample_props.keys())}"
            )
        else:
            props_df = pd.DataFrame(
                [{"_id": feat["id"], sna_col: feat["properties"][sna_col]} for feat in geojson["features"]]
            )
            merged = props_df.merge(df_latest, left_on=sna_col, right_on="SNA_NAME", how="left")

            fig_map = px.choropleth_map(
                merged,
                geojson=geojson,
                locations="_id",
                featureidkey="id",
                color="cov",
                hover_name=sna_col,
                hover_data={"cov": ":.1%", "pre_charity_coverage": ":.1%", "_id": False},
                color_continuous_scale=COVERAGE_SCALE,
                range_color=COVERAGE_RANGE,
                map_style="carto-positron",
                zoom=10.5,
                center={"lat": 39.1031, "lon": -84.512},
                opacity=0.75,
                labels={"cov": cov_label, "pre_charity_coverage": "Pre-Charity Coverage"},
            )
            fig_map.update_layout(margin={"r": 0, "t": 10, "l": 0, "b": 0}, height=650)
            st.plotly_chart(fig_map, width="stretch")

    else:
        nat = load_national()
        tracts = nat["tracts"]
        ctr = nat["city_tracts"]
        gj_oh = load_tract_geometry("39")
        if tracts is None or ctr is None or gj_oh is None:
            st.info("Census-tract data is not loaded yet (needs data/tracts_latest.csv.gz, data/city_tracts.csv and data/geo/tracts/39.geojson.gz).")
        elif post and not tract_charity_ready(tracts):
            st.info("Charitable meals are not in the loaded census-tract file yet. Re-run notebook 91_dashboard_export, copy its files into data/, and redeploy.")
        else:
            ids = ctr[(ctr["place_geoid"] == CINCINNATI_PLACE) & (ctr["share"] >= 0.5)]["tract_geoid"]
            td = tracts[tracts["tract_geoid"].isin(ids)].dropna(subset=["pre_charity_coverage"]).copy()
            if post:
                td = with_post_charity(td)
                td["cov"] = td["post_cov"]
            else:
                td["cov"] = td["pre_charity_coverage"]
            meta = nat["meta"] or {}
            tmonth = pd.Timestamp(year=meta.get("latest_year", latest_date.year), month=meta.get("latest_month", latest_date.month), day=1)
            st.subheader(f"{cov_label} by Census Tract – {tmonth.strftime('%B %Y')}")
            st.caption("Tracts with at least half of their residents inside the City of Cincinnati.")
            gj = tract_geojson_for(td["tract_geoid"], ["39"])
            fig_t = px.choropleth_map(
                td,
                geojson=gj,
                locations="tract_geoid",
                featureidkey="properties.GEOID",
                color="cov",
                hover_name="tract_geoid",
                hover_data={"cov": ":.1%", "pre_charity_coverage": ":.1%", "population": ":,.0f", "tract_geoid": False},
                color_continuous_scale=COVERAGE_SCALE,
                range_color=COVERAGE_RANGE,
                map_style="carto-positron",
                zoom=10.5,
                center={"lat": 39.1031, "lon": -84.512},
                opacity=0.75,
                labels={"cov": cov_label, "pre_charity_coverage": "Pre-Charity Coverage", "population": "Population"},
            )
            fig_t.update_layout(margin={"r": 0, "t": 10, "l": 0, "b": 0}, height=650)
            st.plotly_chart(fig_t, width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
#  TAB – National View (nation → state → city / metro area → census tracts)
# ══════════════════════════════════════════════════════════════════════════════

def fmt_month(ts):
    return pd.Timestamp(ts).strftime("%b %Y")


def rank_table(df, rank_by, label_col, extra_cols=None):
    """Ranking panel: worst-covered first (or largest meal gap first)."""
    d = df.copy()
    if rank_by == "Largest meal gap (meals)":
        d = d.sort_values("gap_meals", ascending=False)
    else:
        d = d.sort_values("pre_charity_coverage", ascending=True)
    d.insert(0, "Rank", range(1, len(d) + 1))
    cols = ["Rank", label_col] + (extra_cols or []) + ["population", "pre_charity_coverage", "gap_meals"]
    return d[cols].rename(columns={"population": "Population", "pre_charity_coverage": "Pre-charity coverage", "gap_meals": "Meals short"})


RANK_CFG = {
    "Pre-charity coverage": st.column_config.NumberColumn(format="%.1f%%", help="(income + SNAP + school meals) ÷ meals needed"),
    "Post-charity coverage": st.column_config.NumberColumn(format="%.1f%%", help="(income + SNAP + school meals + charitable meals from all organizations) ÷ meals needed"),
    "Population": st.column_config.NumberColumn(format="%d"),
    "Meals short": st.column_config.NumberColumn(format="%d", help="Meals needed that income, SNAP and school meals do not cover (before charitable meals)"),
}


def to_pct(d):
    d = d.copy()
    d["Pre-charity coverage"] = d["Pre-charity coverage"] * 100
    return d


def month_note(sel_month, rank_by):
    m = fmt_month(sel_month)
    sort = "largest meal gap first" if rank_by.startswith("Largest") else "lowest coverage first"
    st.caption(f"📅 Table values are for **{m}** (the month selected above), ranked {sort}. Change the month to update the map and table.")


def export_pair(frame_month, frame_all, drop_cols, ids, label, fname, month_ts, key):
    """Two CSV downloads: the selected month, and the full monthly history, for the areas currently shown."""
    def clean(df):
        d = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
        d = d.drop(columns=_blocked_columns(d), errors="ignore")
        return d
    m = clean(frame_month)
    a = clean(frame_all[frame_all[ids[0]].isin(ids[1])])
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(f"⬇️ Export {fmt_month(month_ts)}", data=m.to_csv(index=False).encode("utf-8"), file_name=f"{fname}_{pd.Timestamp(month_ts).strftime('%Y_%m')}.csv",
                           mime="text/csv", width="stretch", key=f"{key}_m", type="primary", help=f"{label} for {fmt_month(month_ts)} only")
    with c2:
        st.download_button("⬇️ Export all months", data=a.to_csv(index=False).encode("utf-8"), file_name=f"{fname}_all_months.csv",
                           mime="text/csv", width="stretch", key=f"{key}_a", help=f"{label}, every month in the dashboard")


def go_state(fips):
    st.session_state["nat_state"] = fips
    st.session_state["nat_area"] = None


def go_area(kind, key, fips=None):
    if fips:
        st.session_state["nat_state"] = fips
    st.session_state["nat_area"] = (kind, key)


def go_up():
    if st.session_state.get("nat_area"):
        st.session_state["nat_area"] = None
    else:
        st.session_state["nat_state"] = None


def _points(ev):
    try:
        return list(ev.selection.points)
    except Exception:
        return []


with tab_nat:
    nat = load_national()
    need = ["cities", "msas", "states", "tracts", "city_tracts", "msa_states", "states_view", "cities_xy", "msas_xy"]
    missing = [k for k in need if nat.get(k) is None]
    st.subheader("National View")
    if missing:
        st.info(
            "The national data is not loaded yet. Run notebook 91_dashboard_export, copy its files into data/, then run build_geo.py. "
            f"Missing: {', '.join(missing)}."
        )
    else:
        cities, msas, states, tracts = nat["cities"], nat["msas"], nat["states"], nat["tracts"]
        sv = nat["states_view"].set_index("state_fips")
        meta = nat["meta"] or {}
        st.session_state.setdefault("nat_state", None)
        st.session_state.setdefault("nat_area", None)

        months = sorted(cities["date"].unique(), reverse=True)
        mcol, rcol = st.columns([1, 2])
        with mcol:
            sel_month = st.selectbox("Month", months, format_func=fmt_month, key="nat_month")
        with rcol:
            rank_by = st.radio("Rank by", ["Pre-charity coverage", "Largest meal gap (meals)"], horizontal=True, key="nat_rank_by")
        st.caption(
            "Pre-charity coverage = (income + SNAP + school meals) ÷ meals needed, for the modelled metropolitan areas. "
            "Charitable contributions are not included in the national view."
        )

        cm = cities[cities["date"] == sel_month].merge(nat["cities_xy"], on="place_geoid", how="left")
        mm = msas[msas["date"] == sel_month].merge(nat["msas_xy"], on="cbsa_code", how="left")
        sm = states[states["date"] == sel_month]

        state_fips, area = st.session_state["nat_state"], st.session_state["nat_area"]

        # ── breadcrumb / navigation ───────────────────────────────────────────
        crumbs = ["United States"]
        if state_fips:
            crumbs.append(sv.loc[state_fips, "name"])
        if area:
            crumbs.append(
                cm[cm["place_geoid"] == area[1]]["city"].iloc[0] if area[0] == "city" and (cm["place_geoid"] == area[1]).any()
                else (mm[mm["cbsa_code"] == area[1]]["msa_name"].iloc[0] if (mm["cbsa_code"] == area[1]).any() else str(area[1]))
            )
        nav1, nav2 = st.columns([1, 5])
        with nav1:
            st.button("← Back", on_click=go_up, disabled=state_fips is None, key="nat_back")
        with nav2:
            st.markdown("**" + "  ›  ".join(crumbs) + "**")

        # ── LEVEL 1: nation ──────────────────────────────────────────────────
        if state_fips is None:
            show_nat = st.radio("Show", ["Cities (top 100)", "Metro areas"], horizontal=True, key="nat_show")
            by_city = show_nat.startswith("Cities")
            if by_city:
                pts, label_col, key_col = cm, "city", "place_geoid"
            else:
                pts, label_col, key_col = mm, "msa_name", "cbsa_code"
                # a metro area can span several states: open it under the state holding most of its population
                lead = nat["msa_states"].sort_values("population", ascending=False).drop_duplicates("cbsa_code").set_index("cbsa_code")["state_fips"]
            left, right = st.columns([2, 1])
            with left:
                cmap = pts.dropna(subset=["lat", "lon", "pre_charity_coverage"]).reset_index(drop=True)
                smap = sm.dropna(subset=["pre_charity_coverage"]).reset_index(drop=True)
                fig = go.Figure()
                # states are a neutral backdrop (still clickable); the colour is on each city / metro bubble
                fig.add_trace(go.Choropleth(
                    locations=smap["state_abbr"], z=[0] * len(smap), locationmode="USA-states",
                    colorscale=[[0, "#E9ECEF"], [1, "#E9ECEF"]], showscale=False, marker_line_color="white",
                    customdata=np.stack([smap["state_name"]], axis=-1),
                    hovertemplate="<b>%{customdata[0]}</b><br>Click to open this state<extra></extra>",
                ))
                fig.add_trace(go.Scattergeo(
                    lon=cmap["lon"], lat=cmap["lat"], mode="markers",
                    marker=dict(size=np.clip(np.sqrt(cmap["population"]) / 60, 6, 28), color=cmap["pre_charity_coverage"],
                                colorscale=COVERAGE_SCALE, cmin=COVERAGE_RANGE[0], cmax=COVERAGE_RANGE[1], opacity=0.9,
                                line=dict(width=1, color="white"), colorbar=dict(title="Coverage", tickformat=".0%")),
                    customdata=np.stack([cmap[label_col], cmap["pre_charity_coverage"], cmap["population"]], axis=-1),
                    hovertemplate="<b>%{customdata[0]}</b><br>Pre-charity coverage: %{customdata[1]:.1%}<br>Population: %{customdata[2]:,.0f}<extra></extra>",
                    name="Cities" if by_city else "Metro areas",
                ))
                fig.update_layout(geo=dict(scope="usa", projection_type="albers usa", showlakes=False), height=560,
                                  margin=dict(l=0, r=0, t=10, b=0), showlegend=False, clickmode="event+select")
                ev = st.plotly_chart(fig, width="stretch", key=f"nat_map_nation_{'city' if by_city else 'msa'}", on_select="rerun", selection_mode="points")
                for p in _points(ev):
                    cn, pi = p.get("curve_number"), p.get("point_index")
                    if cn == 0 and pi is not None:
                        go_state(sv.index[sv["abbr"] == smap.loc[pi, "state_abbr"]][0]); st.rerun()
                    if cn == 1 and pi is not None:
                        c = cmap.loc[pi]
                        if by_city:
                            go_area("city", c["place_geoid"], c["state_fips"]); st.rerun()
                        else:
                            go_area("msa", c["cbsa_code"], lead.get(c["cbsa_code"])); st.rerun()
                names = ["— choose —"] + sorted(sv["name"])
                pick = st.selectbox("…or choose a state", names, key="nat_state_pick")
                if pick != "— choose —":
                    go_state(sv.index[sv["name"] == pick][0]); st.rerun()
            with right:
                st.markdown(f"**{'Major cities (top 100 by population)' if by_city else 'Metro areas'} — {fmt_month(sel_month)}**")
                month_note(sel_month, rank_by)
                if by_city:
                    t = to_pct(rank_table(cm.dropna(subset=["pre_charity_coverage"]), rank_by, "city", ["state_abbr"]))
                    t = t.rename(columns={"city": "City", "state_abbr": "State"})
                else:
                    t = to_pct(rank_table(mm.dropna(subset=["pre_charity_coverage"]), rank_by, "msa_name")).rename(columns={"msa_name": "Metro area"})
                st.dataframe(t, hide_index=True, width="stretch", height=480, column_config=RANK_CFG)
                if by_city:
                    export_pair(cities[cities["date"] == sel_month], cities, ["date", "month_year"], ["place_geoid", set(cities["place_geoid"])],
                                "Top-100 cities", "national_cities", sel_month, "nat_exp_city")
                else:
                    export_pair(msas[msas["date"] == sel_month], msas, ["date", "month_year"], ["cbsa_code", set(msas["cbsa_code"])],
                                "Metro areas", "national_metros", sel_month, "nat_exp_msa")

        # ── LEVEL 2: state ───────────────────────────────────────────────────
        elif area is None:
            row = sv.loc[state_fips]
            has_cities = bool((cm["state_fips"] == state_fips).any())      # states with no top-100 city open on metro areas
            show = st.radio("Show", ["Cities (top 100)", "Metro areas"], index=0 if has_cities else 1, horizontal=True,
                            key=f"nat_state_show_{state_fips}")
            if show.startswith("Cities"):
                items = cm[cm["state_fips"] == state_fips].dropna(subset=["lat", "lon", "pre_charity_coverage"]).reset_index(drop=True)
                label_col, key_col = "city", "place_geoid"
            else:
                ms = nat["msa_states"]
                in_state = ms[ms["state_fips"] == state_fips]["cbsa_code"]
                items = mm[mm["cbsa_code"].isin(in_state)].dropna(subset=["lat", "lon", "pre_charity_coverage"]).reset_index(drop=True)
                label_col, key_col = "msa_name", "cbsa_code"
            left, right = st.columns([2, 1])
            with left:
                if items.empty:
                    st.info("No areas to show for this selection in this state.")
                else:
                    fig = go.Figure(go.Scattermap(
                        lon=items["lon"], lat=items["lat"], mode="markers",
                        marker=dict(size=np.clip(np.sqrt(items["population"]) / 40, 9, 40), color=items["pre_charity_coverage"],
                                    colorscale=COVERAGE_SCALE, cmin=COVERAGE_RANGE[0], cmax=COVERAGE_RANGE[1], opacity=0.85,
                                    colorbar=dict(title="Coverage", tickformat=".0%")),
                        customdata=np.stack([items[label_col], items["pre_charity_coverage"], items["population"]], axis=-1),
                        hovertemplate="<b>%{customdata[0]}</b><br>Pre-charity coverage: %{customdata[1]:.1%}<br>Population: %{customdata[2]:,.0f}<extra></extra>",
                    ))
                    fig.update_layout(map=dict(style="carto-positron", center=dict(lat=row["lat"], lon=row["lon"]), zoom=float(row["zoom"])),
                                      height=560, margin=dict(l=0, r=0, t=10, b=0), clickmode="event+select")
                    ev = st.plotly_chart(fig, width="stretch", key=f"nat_map_state_{state_fips}_{show}", on_select="rerun", selection_mode="points")
                    for p in _points(ev):
                        if p.get("point_index") is not None:
                            go_area("city" if key_col == "place_geoid" else "msa", items.loc[p["point_index"], key_col]); st.rerun()
                    pick = st.selectbox("…or choose an area to see its census tracts", ["— choose —"] + items[label_col].tolist(), key=f"nat_area_pick_{state_fips}_{show}")
                    if pick != "— choose —":
                        go_area("city" if key_col == "place_geoid" else "msa", items.loc[items[label_col] == pick, key_col].iloc[0]); st.rerun()
            with right:
                st.markdown(f"**{row['name']} – {'cities' if label_col == 'city' else 'metro areas'} — {fmt_month(sel_month)}**")
                month_note(sel_month, rank_by)
                if not items.empty:
                    t = to_pct(rank_table(items, rank_by, label_col)).rename(columns={label_col: "Area"})
                    st.dataframe(t, hide_index=True, width="stretch", height=480, column_config=RANK_CFG)
                    src_all, idc = (cities, "place_geoid") if key_col == "place_geoid" else (msas, "cbsa_code")
                    export_pair(src_all[(src_all["date"] == sel_month) & src_all[idc].isin(items[key_col])], src_all, ["date", "month_year"],
                                [idc, set(items[key_col])], f"{row['name']} {'cities' if idc == 'place_geoid' else 'metro areas'}",
                                f"{row['abbr']}_{'cities' if idc == 'place_geoid' else 'metros'}", sel_month, f"nat_exp_state_{state_fips}_{idc}")

        # ── LEVEL 3: city / metro area → census tracts ───────────────────────
        else:
            kind, key = area
            if kind == "city":
                ids = nat["city_tracts"][(nat["city_tracts"]["place_geoid"] == key) & (nat["city_tracts"]["share"] >= 0.5)]["tract_geoid"]
                td = tracts[tracts["tract_geoid"].isin(ids)]
                note = "Tracts with at least half of their residents inside the city."
            else:
                td = tracts[tracts["cbsa_code"] == key]
                note = "All census tracts in the metropolitan area."
            td = td.dropna(subset=["pre_charity_coverage"]).copy()
            tmonth = pd.Timestamp(year=meta.get("latest_year", 2026), month=meta.get("latest_month", 1), day=1)
            has_ch = tract_charity_ready(td)
            t_basis = (
                st.radio("Coverage shown", ["Pre-charity", "Post-charity"], horizontal=True, key="nat_tract_basis",
                         help="Post-charity adds the meals made available by charitable organizations (all organizations combined) located in each tract.")
                if has_ch else "Pre-charity"
            )
            t_post = t_basis == "Post-charity"
            t_label = "Post-charity coverage" if t_post else "Pre-charity coverage"
            if t_post:
                td = with_post_charity(td)
                td["cov"] = td["post_cov"]
                td["gap_shown"] = td["post_gap"]
            else:
                td["cov"] = td["pre_charity_coverage"]
                td["gap_shown"] = td["gap_meals"]
            st.caption(f"{note}  Tract values are for the most recent month ({fmt_month(tmonth)}).")
            if t_post:
                st.caption("Post-charity coverage = (income + SNAP + school meals + charitable meals from all organizations) ÷ meals needed; it can exceed 100% "
                           "(the colour scale tops out at 100%). Tracts without charitable data are left blank.")
            elif not has_ch:
                st.caption("Charitable meals are not in the loaded tract file yet (re-run notebook 91_dashboard_export), so only pre-charity coverage is shown.")
            left, right = st.columns([2, 1])
            with left:
                gj = tract_geojson_for(td["tract_geoid"], sorted(td["state_fips"].unique()))
                if not gj["features"] or td.empty:
                    st.info("Tract boundaries are not available for this area yet.")
                else:
                    ctr, zoom = view_for_geojson(gj)
                    fig = px.choropleth_map(
                        td, geojson=gj, locations="tract_geoid", featureidkey="properties.GEOID", color="cov",
                        hover_name="tract_geoid", hover_data={"cov": ":.1%", "population": ":,.0f", "tract_geoid": False},
                        color_continuous_scale=COVERAGE_SCALE, range_color=COVERAGE_RANGE, map_style="carto-positron",
                        zoom=zoom, center=ctr, opacity=0.75, labels={"cov": t_label, "population": "Population"},
                    )
                    fig.update_layout(margin={"r": 0, "t": 10, "l": 0, "b": 0}, height=600)
                    st.plotly_chart(fig, width="stretch", key=f"nat_tracts_{kind}_{key}")
            with right:
                st.markdown(f"**Census tracts ({len(td):,}) — {fmt_month(tmonth)}**")
                st.caption(f"📅 Tract values are for **{fmt_month(tmonth)}**, the most recent month in the data (the month selector above does not apply at tract level).")
                rk = td.copy()
                rk["pre_charity_coverage"], rk["gap_meals"] = rk["cov"], rk["gap_shown"]
                if t_post:
                    rk = rk.dropna(subset=["pre_charity_coverage"])
                t = to_pct(rank_table(rk, rank_by, "tract_geoid")).rename(columns={"tract_geoid": "Tract"})
                if t_post:
                    t = t.rename(columns={"Pre-charity coverage": "Post-charity coverage"})
                st.dataframe(t, hide_index=True, width="stretch", height=520, column_config=RANK_CFG)

                # ── export: tract-level output for the selected city / metro area (charity = all organizations combined) ──
                if kind == "city":
                    names_ = cm.loc[cm["place_geoid"] == key, "city"]
                else:
                    names_ = mm.loc[mm["cbsa_code"] == key, "msa_name"]
                area_name = str(names_.iloc[0]) if len(names_) else str(key)
                exp = td.copy()
                exp["month"] = tmonth.strftime("%Y-%m")
                exp["area"] = area_name
                keep = ["area", "month", "tract_geoid", "state_fips", "cbsa_code", "population", "meals_needed", "income_pct", "snap_pct", "school_pct",
                        "pre_charity_coverage", "gap_meals"]
                if has_ch:
                    keep += ["charity_data_available", "charity_meals", "charity_pct"]
                exp = exp[[c for c in keep if c in exp.columns]]
                exp = exp.drop(columns=_blocked_columns(exp), errors="ignore")      # guard runs BEFORE the friendly renames
                exp = exp.rename(columns={"charity_data_available": "charitable_data_available",
                                          "charity_meals": "charitable_meals_all_organizations",
                                          "charity_pct": "charitable_pct_all_organizations"})
                if has_ch:
                    full = with_post_charity(td)
                    exp["post_charity_coverage"] = full["post_cov"].round(4).values
                    exp["post_charity_meal_gap"] = full["post_gap"].round(0).values
                safe_name = "".join(ch if ch.isalnum() else "_" for ch in area_name)[:60]
                st.download_button("⬇️ Export tract-level data (CSV)", data=exp.to_csv(index=False).encode("utf-8"),
                                   file_name=f"tracts_{safe_name}_{tmonth.strftime('%Y_%m')}.csv", mime="text/csv", width="stretch",
                                   key=f"nat_tract_export_{kind}_{key}", type="primary")
                st.caption("Charitable meals are included only as the combined total of all organizations.")

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 – Food Resources Map
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.subheader("Food Resources in Greater Cincinnati")
    _food_map = "https://uwgc211.org/embed/map?keyword=food-and-groceries&keyword=meals"
    if hasattr(st, "iframe"):                       # newer Streamlit (st.components.v1.iframe is being removed)
        st.iframe(_food_map, height=720)
    else:
        st.components.v1.iframe(src=_food_map, height=720, scrolling=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 – Provider Data Support
# ══════════════════════════════════════════════════════════════════════════════

with tab4:
    st.subheader("Provider Data Support")
    st.write(
        "The SAFE Team is willing to provide data support for yearly/quarterly reviews, "
        "by aggregating organization data to estimate meal gap effect by zip code, City, "
        "neighborhood or other geographies. Please email "
        "[Charles.Hoffman@8451.com](mailto:Charles.Hoffman@8451.com) "
        "if you are interested in piloting this capability."
    )

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 5 – Future Enhancements
# ══════════════════════════════════════════════════════════════════════════════

with tab5:
    st.subheader("Future Enhancements")
    st.write(
        "The SAFE Team is planning the following enhancements by the end of calendar year 2026."
    )
    st.markdown(
        """
1. **National Meal Gap Data** – Monthly Pre-Charity Meal Gap data for all major cities in the United States is now available in the **National View** tab.
2. **Provider Data Support** – We are piloting a process for organizations to submit their data in the app and kick off an automated process for yearly review of their data.

Have ideas? Reach out to the SAFE team to get on the roadmap.
"""
    )

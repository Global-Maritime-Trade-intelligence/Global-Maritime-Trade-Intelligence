import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from models import anomalies, clustering, data, forecasting, regression

st.set_page_config(page_title="Global Maritime Trade Intelligence", page_icon="🚢", layout="wide")


# ---------------------------------------------------------------- cached loaders
@st.cache_data(show_spinner=False)
def seaborne():
    return data.load_seaborne()


@st.cache_data(show_spinner=False)
def chokepoints():
    return data.load_chokepoints()


@st.cache_data(show_spinner=False)
def cppi():
    return data.load_cppi()


@st.cache_data(show_spinner=False)
def cppi_long():
    return data.load_cppi_long()


@st.cache_data(show_spinner=False)
def world_teu():
    t = pd.read_csv(data.PROCESSED / "TEU_clean.csv")
    return t[t.level == "world"][["Year", "TEU"]].dropna()


@st.cache_data(show_spinner="Fitting forecasts...")
def forecast_result():
    return forecasting.run_forecast()


@st.cache_data(show_spinner="Clustering ports...")
def cluster_result(k):
    return clustering.run_clustering(k)


@st.cache_resource(show_spinner="Training regression models...")
def regression_result():
    return regression.run_regression()


@st.cache_data(show_spinner="Scanning chokepoints for anomalies...")
def anomaly_table(threshold):
    return anomalies.detect(threshold=threshold)


# ---------------------------------------------------------------- pages
def page_overview():
    st.header("Overview")
    sb = seaborne()
    w = sb[(sb.Economy == "World") & (sb.cargo == "Total goods") & (sb.flow == "loaded")].sort_values("Year")
    teu = world_teu().sort_values("Year")
    ck = chokepoints()
    last = w.iloc[-1]
    prev = w.iloc[-2]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"World seaborne trade {int(last.Year)}", f"{last.Mt / 1000:,.2f} bn t",
              f"{(last.Mt / prev.Mt - 1) * 100:+.1f}% vs {int(prev.Year)}")
    c2.metric(f"World container throughput {int(teu.Year.iloc[-1])}", f"{teu.TEU.iloc[-1] / 1e6:,.0f} m TEU",
              f"{(teu.TEU.iloc[-1] / teu.TEU.iloc[-2] - 1) * 100:+.1f}%")
    c3.metric("Ports scored (CPPI)", f"{len(cppi()):,}")
    c4.metric("Chokepoints tracked", ck.chokepoint.nunique())

    left, right = st.columns(2)
    by_cargo = sb[(sb.Economy == "World") & (sb.flow == "loaded") & (sb.cargo != "Total goods")]
    fig = px.area(by_cargo, x="Year", y="Mt", color="cargo", title="World seaborne trade by cargo (million tonnes loaded)")
    left.plotly_chart(fig, use_container_width=True)
    fig = px.line(teu, x="Year", y="TEU", title="World container port throughput (TEU)", markers=True)
    right.plotly_chart(fig, use_container_width=True)

    st.subheader("Busiest chokepoints, last 12 months")
    recent = ck[ck.date > ck.date.max() - pd.Timedelta(days=365)]
    top = recent.groupby("chokepoint").n_total.mean().sort_values(ascending=False).head(10).reset_index()
    fig = px.bar(top, x="n_total", y="chokepoint", orientation="h", labels={"n_total": "average ships per day"})
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)


def page_trade():
    st.header("Trade flows")
    sb = seaborne()
    cargos = forecasting.CARGOS
    with st.sidebar:
        regions = st.multiselect("Regions / groups", sorted(sb.Economy.unique()), default=["World", "Asia", "Europe", "Americas", "Africa"])
        cargo = st.selectbox("Cargo type", cargos)
        flow = st.radio("Flow", ["loaded", "discharged"], horizontal=True)
        years = st.slider("Years", int(sb.Year.min()), int(sb.Year.max()), (2005, int(sb.Year.max())))

    d = sb[sb.Economy.isin(regions) & (sb.cargo == cargo) & (sb.flow == flow) & sb.Year.between(*years)]
    if d.empty:
        st.warning("No data for that selection.")
        return
    st.plotly_chart(px.line(d, x="Year", y="Mt", color="Economy", markers=True,
                            title=f"{cargo}, {flow} (million tonnes)"), use_container_width=True)

    st.subheader("Forecast to 2030 (loaded goods)")
    st.caption("Naive, drift and damped-drift methods are compared on past years, and the most accurate one is used for each "
               "series. The band is an 80% interval based on past errors.")
    fr = forecast_result()
    options = sorted(fr.history.region.unique())
    fc_region = st.selectbox("Forecast region", options, index=options.index("World") if "World" in options else 0)
    fc_cargo = st.selectbox("Forecast cargo", cargos, key="fc_cargo")
    h = fr.history[(fr.history.region == fc_region) & (fr.history.cargo == fc_cargo)]
    f = fr.forecast[(fr.forecast.region == fc_region) & (fr.forecast.cargo == fc_cargo)]
    if f.empty:
        st.info("Not enough history to forecast this series.")
        return
    fig = go.Figure()
    fig.add_scatter(x=h.Year, y=h.Mt, name="actual", mode="lines")
    fig.add_scatter(x=f.year, y=f.forecast_Mt, name=f"forecast ({f.method.iloc[0]})", mode="lines", line=dict(dash="dash"))
    fig.add_scatter(x=pd.concat([f.year, f.year[::-1]]), y=pd.concat([f.hi80, f.lo80[::-1]]), fill="toself",
                    line=dict(width=0), opacity=0.2, name="80% interval", hoverinfo="skip")
    fig.update_layout(yaxis_title="million tonnes", xaxis_title="Year")
    st.plotly_chart(fig, use_container_width=True)
    last_actual = h.sort_values("Year").Mt.iloc[-1]
    st.metric(f"{int(f.year.max())} forecast", f"{f.forecast_Mt.iloc[-1]:,.0f} Mt",
              f"{(f.forecast_Mt.iloc[-1] / last_actual - 1) * 100:+.1f}% vs {int(h.Year.max())}")
    with st.expander("How accurate are the methods?"):
        st.dataframe(fr.errors.round(1), use_container_width=True)
        st.caption("Error in million tonnes, 1 to 3 years ahead, rolling test over all series (lower is better).")


def page_ports():
    st.header("Port performance and route analysis")
    df = cppi()
    with st.sidebar:
        region = st.multiselect("Maritime region", sorted(df.Maritime_region.dropna().unique()))
        income = st.multiselect("Income group", sorted(df.Income_group.dropna().unique()))
        n = st.slider("Ports to show", 5, 30, 15)
    d = df[df.Maritime_region.isin(region)] if region else df
    d = d[d.Income_group.isin(income)] if income else d
    d = d.dropna(subset=["CPPI 2025"])
    if d.empty:
        st.warning("No ports match those filters.")
        return

    tab1, tab2, tab3 = st.tabs(["Rankings", "Port history", "Port types (clusters)"])
    with tab1:
        a, b = st.columns(2)
        top = d.nlargest(n, "CPPI 2025")
        bot = d.nsmallest(n, "CPPI 2025")
        a.plotly_chart(px.bar(top, x="CPPI 2025", y="Port", orientation="h", color="Maritime_region",
                              title=f"Top {n} by CPPI 2025").update_yaxes(autorange="reversed"), use_container_width=True)
        b.plotly_chart(px.bar(bot, x="CPPI 2025", y="Port", orientation="h", color="Maritime_region",
                              title=f"Bottom {n} by CPPI 2025").update_yaxes(autorange="reversed"), use_container_width=True)
        avg = d.groupby("Maritime_region")["CPPI 2025"].mean().sort_values().reset_index()
        st.plotly_chart(px.bar(avg, x="CPPI 2025", y="Maritime_region", orientation="h",
                               title="Average CPPI 2025 by maritime region"), use_container_width=True)
    with tab2:
        long = cppi_long()
        ports = st.multiselect("Ports", sorted(d.Port.unique()), default=list(top.Port.head(3)))
        if ports:
            sel = long[long.Port.isin(ports)]
            st.plotly_chart(px.line(sel, x="Year", y="CPPI", color="Port", markers=True), use_container_width=True)
        else:
            st.info("Pick one or more ports.")
    with tab3:
        k = st.slider("Number of port types", 2, 6, 4)
        cr = cluster_result(k)
        st.plotly_chart(px.scatter(cr.ports, x="pc1", y="pc2", color="label", hover_name="Port",
                                   hover_data=["Country", "CPPI 2025"], title="Ports by performance profile (2-D projection)",
                                   category_orders={"label": sorted(cr.ports.label.unique())}), use_container_width=True)
        st.dataframe(cr.profile.round(2), use_container_width=True)
        st.caption("Tier 1 is the best-performing group on average CPPI. Clusters are built from CPPI level, trend, "
                   "volatility, berth share, the statistical and administrative indices, and number of calls.")


RED_SEA = ["Suez Canal", "Bab el-Mandeb Strait", "Cape of Good Hope"]


def page_chokepoints():
    st.header("Chokepoints")
    ck = chokepoints()
    names = sorted(ck.chokepoint.unique())
    with st.sidebar:
        sel = st.multiselect("Chokepoints", names, default=["Suez Canal", "Panama Canal", "Strait of Hormuz", "Malacca Strait"])
        metric = st.selectbox("Measure", ["n_total", "n_container", "n_tanker", "n_dry_bulk", "capacity"],
                              format_func=lambda m: {"n_total": "All ships", "n_container": "Container ships", "n_tanker": "Tankers",
                                                     "n_dry_bulk": "Dry bulk", "capacity": "Capacity (DWT)"}[m])
        dr = st.date_input("Date range", (ck.date.min().date(), ck.date.max().date()),
                           min_value=ck.date.min().date(), max_value=ck.date.max().date())
        smooth = st.slider("Smoothing (days)", 1, 60, 7)
    if len(dr) != 2:
        st.info("Pick an end date.")
        return
    d = ck[ck.chokepoint.isin(sel) & ck.date.between(pd.Timestamp(dr[0]), pd.Timestamp(dr[1]))].sort_values("date").copy()
    d["value"] = d.groupby("chokepoint")[metric].transform(lambda s: s.rolling(smooth, min_periods=1).mean())
    tab1, tab2, tab3 = st.tabs(["Traffic", "Red Sea disruption", "Anomalies"])
    with tab1:
        if d.empty:
            st.warning("Select at least one chokepoint.")
        else:
            st.plotly_chart(px.line(d, x="date", y="value", color="chokepoint", labels={"value": metric}),
                            use_container_width=True)
    with tab2:
        r = ck[ck.chokepoint.isin(RED_SEA)].copy()
        r["month"] = r.date.dt.to_period("M").dt.to_timestamp()
        m = r.groupby(["month", "chokepoint"]).n_total.mean().reset_index()
        fig = px.line(m, x="month", y="n_total", color="chokepoint", labels={"n_total": "average ships per day"},
                      title="Red Sea routes vs Cape of Good Hope")
        fig.add_vline(x=pd.Timestamp("2023-12-01"), line_dash="dot")
        st.plotly_chart(fig, use_container_width=True)
        before = r[(r.date >= "2023-01-01") & (r.date < "2023-12-01")].groupby("chokepoint").n_total.mean()
        after = r[r.date >= "2023-12-01"].groupby("chokepoint").n_total.mean()
        cmp = pd.DataFrame({"before (2023)": before, "since Dec 2023": after})
        cmp["change %"] = (cmp["since Dec 2023"] / cmp["before (2023)"] - 1) * 100
        st.dataframe(cmp.round(1), use_container_width=True)
        st.caption("Average ships per day. The dotted line marks the start of the Red Sea disruption (December 2023).")
    with tab3:
        thr = st.slider("Sensitivity (robust z threshold, lower flags more days)", 2.5, 8.0, 3.5, 0.5)
        res = anomaly_table(thr)
        st.dataframe(anomalies.summarise(res).round(1), use_container_width=True)
        pick = st.selectbox("Inspect chokepoint", names, index=names.index("Bab el-Mandeb Strait") if "Bab el-Mandeb Strait" in names else 0)
        g = res[res.chokepoint == pick]
        fig = go.Figure()
        fig.add_scatter(x=g.date, y=g.smoothed, name="7-day average", mode="lines")
        fig.add_scatter(x=g.date, y=g.expected, name="expected (trailing 90-day median)", mode="lines", line=dict(dash="dot"))
        a = g[g.anomaly]
        fig.add_scatter(x=a.date, y=a.smoothed, name="anomaly", mode="markers", marker=dict(color="crimson", size=6))
        fig.update_layout(yaxis_title="ships per day")
        st.plotly_chart(fig, use_container_width=True)


def page_models():
    st.header("Container throughput model")
    st.write("Can a country's container throughput (TEU) be predicted from its shipping connectivity (LSCI) and fleet?")
    res = regression_result()
    st.caption(f"Trained on {res.train_years[0]}-{res.train_years[1]}, tested on {res.test_years[0]}-{res.test_years[1]}. "
               f"{res.data.ISO3.nunique()} countries.")

    m = res.metrics.pivot(index="model", columns="set", values=["R2", "MAE", "RMSE"]).round(3)
    m.columns = [f"{a} ({b})" for a, b in m.columns]
    st.dataframe(m.loc[list(res.fitted)], use_container_width=True)
    st.caption("R2 closer to 1 is better; MAE and RMSE are on the log scale (lower is better). The dummy model always predicts the training average.")

    model = st.selectbox("Model", [n for n in res.fitted if not n.startswith("Dummy")], index=1)
    p = res.predictions
    fig = px.scatter(p, x="TEU", y=model, color="Year", hover_data=["Economy"], log_x=True, log_y=True,
                     labels={model: "predicted TEU", "TEU": "actual TEU"}, title="Test years: actual vs predicted")
    lo, hi = p.TEU.min(), p.TEU.max()
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="gray"), name="perfect")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Try it: predict throughput for a country")
    c1, c2, c3, c4 = st.columns(4)
    lsci = c1.slider("LSCI (connectivity)", 1.0, 160.0, 30.0)
    fleet = c2.number_input("Fleet capacity (thousand DWT)", 10.0, 500000.0, 5000.0, step=500.0)
    share = c3.slider("Container share of fleet", 0.0, 1.0, 0.1, 0.01)
    year = c4.slider("Year", 2010, 2030, 2024)
    est = regression.predict_teu(res, lsci, fleet, share, year, model)
    st.metric("Predicted throughput", f"{est:,.0f} TEU")
    st.caption("Typical error is about a factor of 1.7, so treat this as a rough estimate. It shows association, not cause.")


# ---------------------------------------------------------------- navigation
PAGES = {
    "Overview": page_overview,
    "Trade flows": page_trade,
    "Ports & routes": page_ports,
    "Chokepoints": page_chokepoints,
    "Models": page_models,
}

st.title("Global Maritime Trade Intelligence")
page = st.sidebar.radio("Section", list(PAGES))
st.sidebar.divider()
PAGES[page]()

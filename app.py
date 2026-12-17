import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from engine import OUT, find_products, predict, read

st.set_page_config(page_title="Shopper Spectrum", page_icon="◩", layout="wide")
st.html("""<style>
.block-container{max-width:1350px;padding:3rem 4% 4rem}
[data-testid=stHeader]{background:transparent;height:2rem}
[data-testid=stVerticalBlockBorderWrapper],[data-testid=stMetric]{background:white;border:1px solid #dfe6e1;border-radius:17px}
[data-testid=stMetric]{padding:15px 20px}
[data-testid=stMetricValue]{font-weight:600;letter-spacing:-1px}
h1,h2,h3{letter-spacing:-.04em}
.brand{font-size:23px;font-weight:750;letter-spacing:-1px}
.mark{display:inline-block;background:#155f52;color:#ccf491;border-radius:11px;padding:4px 10px;margin-right:10px;letter-spacing:1px}
.tag{font-size:11px;font-weight:700;letter-spacing:1.5px;color:#467368;text-transform:uppercase}
[data-testid=stTabs] button p{font-weight:600;font-size:15px}
[data-testid=stTabs] [role=tablist]{gap:26px;overflow-x:auto}
[data-testid=stTabs] [role=tabpanel]{padding-top:18px}
</style>""")


@st.cache_data
def load():
    return (
        read("model"),
        read("best_model"),
        read("neighbors"),
        *(
            pd.read_csv(OUT / f"{f}.csv")
            for f in ["segments", "daily", "products", "scores"]
        ),
    )


m, best, graph, r, d, p, scores = load()
d.Day = pd.to_datetime(d.Day)
colors = {
    "High-Value": "#12675b",
    "Regular": "#72b7a3",
    "Occasional": "#e9b157",
    "At-Risk": "#8d86c8",
}
r = r.set_index("Segment").loc[list(colors)]
profiles = r[["Recency", "Frequency", "Monetary"]]
sales = r.Sales
counts = r.Customers
test = m["test"]


def show(fig, height=280):
    fig.update_layout(
        height=height,
        margin={"l": 0, "r": 8, "t": 10, "b": 0}
        if fig.data[0].type == "pie"
        else {"l": 110 if fig.data[0].type == "bar" else 65, "r": 20, "t": 12, "b": 55},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": "#46605b", "family": "Arial"},
        hoverlabel_bgcolor="white",
        legend={"orientation": "h", "y": -0.2},
        colorway=list(colors.values()),
    )
    fig.update_yaxes(
        automargin=True,
        gridcolor="#edf1ef",
        tickfont_color="#46605b",
        title_font_color="#46605b",
    )
    fig.update_xaxes(
        automargin=True, tickfont_color="#46605b", title_font_color="#46605b"
    )
    fig.update_traces(selector={"type": "bar"}, marker_color="#167965")
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def metrics(pairs):
    for col, (name, value) in zip(st.columns(len(pairs)), pairs):
        col.metric(name, value)


a, b = st.columns([3, 1])
a.html('<div class="brand"><span class="mark">▂▅▇</span>Shopper Spectrum</div>')
b.caption("01 Dec 2022   —   09 Dec 2023")
overview, segments, recs, validation = st.tabs(
    ["Overview", "Customer segments", "Product finder", "Model evaluation"]
)
with overview:
    a, b = st.columns([3, 1], vertical_alignment="center")
    a.title("Retail overview")
    market = b.selectbox(
        "Market",
        ["All countries"] + sorted(d.Country.unique()),
        label_visibility="collapsed",
    )
    sub = d if market == "All countries" else d[d.Country == market]
    total = sub.Sales.sum()
    orders = sub.Orders.sum()
    metrics(
        [
            ("Gross sales", f"{total:,.2f}"),
            ("Orders", f"{orders:,}"),
            ("Units sold", f"{sub.Units.sum():,}"),
            ("Average order", f"{total / orders:,.2f}"),
        ]
    )
    a, b = st.columns([1.65, 1])
    with a.container(border=True):
        x, y = st.columns([2, 1])
        x.subheader("Purchase trends")
        measure = y.selectbox(
            "Measure", ["Sales", "Orders", "Units"], label_visibility="collapsed"
        )
        trend = (
            sub.set_index("Day")[measure]
            .resample("W-SUN")
            .sum()
            .reindex(
                pd.date_range(
                    d.Day.min(), d.Day.max() + pd.Timedelta(days=1), freq="W-SUN"
                ),
                fill_value=0,
            )
        )
        fig = go.Figure(
            go.Scatter(
                x=trend.index,
                y=trend.values,
                mode="lines",
                line={"color": "#167965", "width": 3},
                fill="tozeroy",
                fillcolor="rgba(63,169,135,.14)",
                hovertemplate="Week ending %{x|%d %b}<br>%{y:,.2f}<extra></extra>",
            )
        )
        fig.update_xaxes(tickformat="%b %y", showgrid=False)
        show(fig, 255)
        st.caption(f"{market} · Weekly totals · First and last weeks are partial")
    with b.container(border=True):
        st.subheader("Sales by segment")
        fig = go.Figure(
            go.Pie(
                labels=sales.index,
                values=sales,
                hole=0.73,
                sort=False,
                marker_colors=list(colors.values()),
                textinfo="none",
                hovertemplate="%{label}<br>%{value:,.2f} · %{percent}<extra></extra>",
            )
        )
        fig.add_annotation(
            text=f"<b>{sales.iloc[0] / sales.sum():.1%}</b><br>High-Value",
            showarrow=False,
            font_size=16,
            x=0.5,
            y=0.5,
        )
        show(fig, 288)
        st.caption(f"All countries · {counts.sum():,} customers")
    a, b = st.columns(2)
    with a.container(border=True):
        st.subheader("Top markets by orders")
        countries = d.groupby("Country").Orders.sum().nlargest(7).sort_values()
        show(
            px.bar(
                x=countries.values, y=countries.index, orientation="h", text_auto=","
            ).update_layout(xaxis_title=None, yaxis_title=None)
        )
    with b.container(border=True):
        st.subheader("Top products")
        rank = st.radio(
            "Rank by",
            ["Buyers", "Units"],
            horizontal=True,
            label_visibility="collapsed",
        )
        top = p.nlargest(7, rank)[["Description", "Units", "Buyers"]].copy()
        top.Description = top.Description.str.title()
        st.dataframe(top, hide_index=True)
        st.caption(
            "All countries · Both largest orders were reversed. Gross units include them."
        )
    st.caption(
        "Amounts use the source file’s price units. Gross purchases exclude cancellations and service entries. Returns are not deducted."
    )
    st.download_button(
        "Download market totals", sub.to_csv(index=False), "daily_market.csv"
    )

with segments:
    st.title("Customer segments")
    st.write(
        f"{counts.iloc[0]:,} high-value customers account for {sales.iloc[0] / sales.sum():.1%} of gross purchases."
    )
    a, b = st.columns([1, 1.6])
    with a.container(border=True):
        st.subheader("Classify a customer")
        with st.form("classify"):
            days = st.number_input("Recency (days since last purchase)", 0, 36500, 17)
            orders = st.number_input("Frequency (distinct orders)", 1, 1000000, 2)
            spend = st.number_input("Monetary (total spend)", 0.01, 1e10, 467.28)
            submit = st.form_submit_button("Predict Cluster", type="primary")
        if submit:
            label = predict(m, days, orders, spend)
            group = predict(best, days, orders, spend)
            st.success(f"Customer segment · {label}")
            st.write(f"Best-scoring cluster · **{group}**")
            st.caption(
                "The four-group model names the segment. The highest-silhouette model assigns one of two groups using the same RFM inputs."
            )

            med = profiles.loc[label]
            st.write(
                f"Typical shopper in the {label} segment · {med.Recency:.0f} days since purchase, {med.Frequency:.0f} orders and {med.Monetary:,.2f} spent."
            )
            if any(
                v > r["Max" + key].max()
                for v, key in zip([days, orders, spend], profiles.columns)
            ):
                st.warning(
                    "At least one input exceeds the observed range. Interpret this result cautiously."
                )
    with b.container(border=True):
        st.subheader("Median purchases by segment")
        show(
            px.scatter(
                r.reset_index(),
                size="Customers",
                size_max=48,
                x="Recency",
                y="Monetary",
                log_y=True,
                color="Segment",
                color_discrete_map=colors,
                hover_data=["Frequency"],
                opacity=0.62,
                labels={
                    "Recency": "Median days since last purchase",
                    "Monetary": "Median spend (log scale)",
                },
            ),
            375,
        )
    st.subheader("Segment medians")
    st.dataframe(profiles.assign(Customers=counts, Sales=sales).round(2))
    st.caption(
        "At-Risk describes long inactivity in this sample. It does not estimate the probability of churn."
    )

with recs:
    st.title("Product finder")
    st.write(
        f"Search {len(graph):,} products to find items bought by similar groups of customers."
    )

    def use_suggestion(item):
        st.session_state.product = item.title()
        st.session_state.lookup = item.title()

    with st.form("recommend"):
        query = st.text_input(
            "Product Name", key="product", placeholder="Try Party Bunting"
        )
        if st.form_submit_button("Get Recommendations", type="primary"):
            st.session_state.lookup = query

    if "lookup" in st.session_state:
        name, suggestions = find_products(graph, st.session_state.lookup)
    else:
        name, suggestions = None, []
    if name:
        with st.container(border=True):
            st.subheader(f"Top five matches for {name.title()}")
            for i, (item, score, shared) in enumerate(graph[name], 1):
                a, b, c = st.columns([3, 2, 1])
                a.write(f"{i:02}　{item.title()}")
                b.progress(score, text=f"{score:.3f} cosine similarity")
                c.caption(f"{shared:,} shared buyers")
        st.caption(
            "Similarity measures buyer overlap across all orders. Each shopper counts once per item. A score is not a purchase probability."
        )
    elif suggestions:
        st.info("Choose a matching product to see its five recommendations.")
        for item in suggestions:
            st.button(
                item.title(),
                key="suggest_" + item,
                on_click=use_suggestion,
                args=(item,),
            )
    elif "lookup" in st.session_state:
        st.warning(
            "Enter a product name."
            if not query.strip()
            else "No supported match. Try Party Bunting or Jumbo Bag Red Retrospot."
        )
    else:
        st.caption("Enter a full product name or part of a name to see suggestions.")

with validation:
    st.title("Model evaluation")
    st.subheader("Basket test · final 30 days")
    metrics(
        [
            ("Hit rate at 5", f"{test['hits'] / test['eligible']:.1%}"),
            ("Popularity baseline", f"{test['baseline'] / test['eligible']:.1%}"),
            ("Seed coverage", f"{test['eligible'] / test['baskets']:.1%}"),
        ]
    )
    st.write(
        "The model used orders before 10 November 2023. Given one random product per multi-item test basket, it matched another item in 1,265 of 2,420 eligible baskets. Popularity matched 570. The app uses a final model fitted on all dates."
    )
    st.subheader("Choosing a customer model")
    a, b = st.columns(2)
    with a.container(border=True):
        show(px.line(scores, x="K", y="Silhouette", color="Method", markers=True))
    with b.container(border=True):
        show(px.line(scores.dropna(), x="K", y="Inertia", markers=True))
    st.write(
        "Two clusters scored highest on silhouette (0.434). Four K-Means groups (0.337) separate recent light buyers from inactive customers and regular shoppers from the highest spenders. Ward scored 0.249 at four groups."
    )
    st.subheader("Best model by silhouette")
    st.caption(
        f"{best['method']} · {best['k']} clusters · silhouette {best['silhouette']:.3f} · median RFM values"
    )
    st.dataframe(pd.DataFrame(best["profiles"]).T.round(2))
    with st.expander("Cleaning audit and model scores"):
        st.json(m["audit"])
        st.write(f"{m['rows']:,} purchase lines retained")
        st.dataframe(scores, hide_index=True)

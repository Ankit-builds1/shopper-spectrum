import pandas as pd
from streamlit.testing.v1 import AppTest

from engine import OUT, find_products, predict, read
from pipeline import clean, features


def test_model_round_trip():
    m = read("model")
    r = pd.read_csv(OUT / "segments.csv")
    assert r.Customers.sum() == 4334
    for row in r.itertuples():
        assert predict(m, row.Recency, row.Frequency, row.Monetary) == row.Segment
    if not (OUT / "customers.csv").exists():
        return
    r = pd.read_csv(OUT / "customers.csv")
    assert len(r) == 4334
    assert all(
        predict(m, a, b, c) == label
        for a, b, c, label in r.itertuples(index=False, name=None)
    )


def test_graph():
    graph = read("neighbors")
    assert len(graph) == 3229
    for name, rows in graph.items():
        assert len(rows) == len({n for n, _, _ in rows}) == 5
        assert all(n != name and 0 < s <= 1 and count >= 3 for n, s, count in rows)
        assert rows == sorted(rows, key=lambda row: -row[1])


def test_clean_and_rfm():
    d = pd.DataFrame(
        {
            "InvoiceNo": ["1", "1", "1", "C2", "3", "4", "5", "6"],
            "Quantity": [1, 1, 2, 1, -1, 1, 1, 1],
            "StockCode": ["A", "A", "B", "A", "A", "POST", "A", "A"],
            "UnitPrice": [1, 1, 3, 1, 2, 1, 0, 1],
            "CustomerID": [1] * 7 + [None],
            "Description": ["Item"] * 8,
            "InvoiceDate": pd.Timestamp("2023-11-01"),
        }
    )
    cleaned, _ = clean(d)
    assert features(cleaned).iloc[0].tolist() == [0, 1, 7]


def test_app():
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    app.selectbox[0].select("France").run()
    assert app.metric[1].value == "379"
    app.number_input[0].set_value(173)
    app.number_input[1].set_value(1)
    app.number_input[2].set_value(296.67)
    assert app.button[0].label == "Predict Cluster"
    app.button[0].click().run()
    assert "At-Risk" in app.success[0].value
    assert any("Lower frequency" in x.value for x in app.markdown)
    assert app.text_input[0].label == "Product Name"
    assert app.button[1].label == "Get Recommendations"
    app.text_input[0].set_value("  Party   bunting ")
    app.button[1].click().run()
    assert not app.exception
    expected = read("neighbors")["PARTY BUNTING"]
    for product, _, _ in expected:
        assert any(product.title() in x.value for x in app.markdown)


def test_silhouette_winner():
    best = read("best_model")
    scores = pd.read_csv(OUT / "scores.csv")
    top = scores.loc[scores.Silhouette.idxmax()]
    assert best["method"] == top.Method
    assert best["k"] == top.K == len(best["centers"])
    assert abs(best["silhouette"] - top.Silhouette) < 1e-12
    assert sum(g["Customers"] for g in best["profiles"].values()) == 4334
    for label, group in best["profiles"].items():
        assert (
            predict(best, group["Recency"], group["Frequency"], group["Monetary"])
            == label
        )
    if (OUT / "customers.csv").exists():
        from collections import Counter

        customers = pd.read_csv(OUT / "customers.csv")
        assert Counter(
            predict(best, a, b, c) for a, b, c in customers.iloc[:, :3].values
        ) == {label: g["Customers"] for label, g in best["profiles"].items()}


def test_search_recovery():
    graph = read("neighbors")
    assert find_products(graph, "  ") == (None, [])
    assert "PARTY BUNTING" in find_products(graph, "Party Buntin")[1]
    app = AppTest.from_file("app.py", default_timeout=30).run()
    app.text_input[0].set_value("bunting")
    app.button[1].click().run()
    next(b for b in app.button if b.label == "Party Bunting").click().run()
    assert any("Spotty Bunting" in x.value for x in app.markdown)
    for invalid in ["", "zzzzzzzzzzzzzz"]:
        app.text_input[0].set_value(invalid)
        app.button[1].click().run()
        assert app.warning and not app.exception
        assert not any("Spotty Bunting" in x.value for x in app.markdown)

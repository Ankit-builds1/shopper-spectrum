"""Rebuild portable dashboard data and evaluate both models."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/online_retail.csv"
OUT = ROOT / "artifacts"
SHA = "04f59d79e0263f7a5102d64b3a72edd22836355826cda66a162214cb2f35d2f5"


def clean(d):
    audit = {"Source rows": len(d)}
    for reason, mask in [
        ("Missing customer", d.CustomerID.isna()),
        ("Cancellation", d.InvoiceNo.str.startswith("C")),
        ("Invalid quantity or price", ~(d.Quantity.gt(0) & d.UnitPrice.gt(0))),
        ("Duplicate line", d.duplicated()),
        (
            "Service or manual entry",
            d.StockCode.isin(["BANK CHARGES", "C2", "DOT", "M", "POST"]),
        ),
    ]:
        audit[reason] = int(mask.loc[d.index].sum())
        d = d.loc[~mask.loc[d.index]]
    d = d.copy()
    d["Amount"] = d.Quantity * d.UnitPrice
    d["Description"] = d.Description.str.strip().str.upper()
    d["Day"] = d.InvoiceDate.dt.normalize()
    return d, audit


def features(d):
    r = d.groupby("CustomerID").agg(
        Recency=("Day", "max"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Amount", "sum"),
    )
    r.Recency = (d.Day.max() - r.Recency).dt.days
    return r


def fit(r):
    scaler = StandardScaler()
    x = scaler.fit_transform(np.log1p(r))
    scores = []
    best_score = -np.inf
    with threadpool_limits(limits=1):
        for k in range(2, 9):
            for algo, model in [
                ("KMeans", KMeans(k, random_state=42, n_init=30)),
                ("Ward", AgglomerativeClustering(k)),
            ]:
                y = model.fit_predict(x)
                scores.append(
                    [
                        algo,
                        k,
                        getattr(model, "inertia_", None),
                        silhouette_score(x, y),
                        davies_bouldin_score(x, y),
                    ]
                )
                if scores[-1][3] > best_score:
                    best_score = scores[-1][3]
                    winner = model
                if k == 4 and algo == "KMeans":
                    chosen = model
    return (
        scaler,
        chosen,
        winner,
        pd.DataFrame(scores, columns=["Method", "K", "Inertia", "Silhouette", "DB"]),
    )


def best_parameters(r, scaler, winner, scores):
    """Export the silhouette winner independently of the four segment profiles."""
    top = scores.loc[scores.Silhouette.idxmax()]
    if top.Method != "KMeans" or top.K != 2:
        raise ValueError("Review inference and cluster labels for the new winner")
    groups = r.groupby(winner.labels_)
    medians = groups.median()
    low = medians.Frequency.idxmin()
    if medians.Frequency.nunique() != 2:
        raise ValueError("Review frequency labels for tied medians")
    labels = ["Lower frequency" if i == low else "Higher frequency" for i in range(2)]
    return {
        "method": top.Method,
        "k": int(top.K),
        "silhouette": float(top.Silhouette),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "centers": winner.cluster_centers_.tolist(),
        "labels": labels,
        "profiles": {
            labels[i]: {**row.to_dict(), "Customers": int(groups.size()[i])}
            for i, row in medians.iterrows()
        },
    }


def neighbors(d):
    # Each shopper contributes once per product, regardless of order size.
    pairs = d[["Description", "CustomerID"]].drop_duplicates()
    items, names = pd.factorize(pairs.Description, sort=True)
    users, _ = pd.factorize(pairs.CustomerID)
    matrix = csr_matrix((np.ones(len(items)), (items, users)))
    counts = np.asarray(matrix.sum(axis=1)).ravel()
    unit = normalize(matrix)
    result = {}
    for start in range(0, len(names), 128):
        sims = (unit[start : start + 128] @ unit.T).toarray()
        for i, row in enumerate(sims, start):
            if counts[i] < 5:
                continue
            row[i] = 0
            shared = np.rint(row * np.sqrt(counts[i] * counts))
            row[(shared < 3) | (counts < 5)] = 0
            best = np.argsort(-row, kind="stable")[:5]
            if row[best[-1]] > 0:
                result[names[i]] = [
                    [names[j], round(float(row[j]), 6), int(shared[j])] for j in best
                ]
    return result


def evaluate(d):
    # Predict other basket items from one randomly selected seed per invoice.
    cutoff = d.Day.max() - pd.Timedelta(days=29)
    train = d[d.Day < cutoff]
    graph = neighbors(train)
    popular = train.groupby("Description").CustomerID.nunique().nlargest(6).index
    rng = np.random.default_rng(42)
    total = eligible = hits = baseline = 0
    for _, group in d[d.Day >= cutoff].groupby("InvoiceNo"):
        basket = sorted(set(group.Description))
        if len(basket) < 2:
            continue
        total += 1
        seed = rng.choice(basket)
        if seed not in graph:
            continue
        eligible += 1
        hits += int(any(n in basket for n, _, _ in graph[seed]))
        baseline += int(any(n in basket for n in [p for p in popular if p != seed][:5]))
    return {
        "start": str(cutoff.date()),
        "baskets": total,
        "eligible": eligible,
        "hits": hits,
        "baseline": baseline,
    }


def labels_for(r, model):
    medians = r.groupby(model.labels_).median()
    order = medians.Frequency.sort_values().index
    labels = dict(zip(order, ["At-Risk", "Occasional", "Regular", "High-Value"]))
    if medians.Recency.idxmax() != order[0] or medians.Monetary.idxmax() != order[-1]:
        raise ValueError("Inspect new profiles before assigning labels")
    return [labels[i] for i in range(4)]


def export_segments(r):
    groups = r.groupby("Segment")
    profiles = groups.median()
    profiles["Customers"] = groups.size()
    profiles["Sales"] = groups.Monetary.sum()
    for column in ["Recency", "Frequency", "Monetary"]:
        profiles["Max" + column] = groups[column].max()
    profiles.to_csv(OUT / "segments.csv")


def build():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Source differs from the linked Drive snapshot")
    OUT.mkdir(exist_ok=True)
    d, audit = clean(pd.read_csv(SOURCE, parse_dates=["InvoiceDate"]))
    r = features(d)
    scaler, model, winner, scores = fit(r)
    best = best_parameters(r, scaler, winner, scores)
    (OUT / "best_model.json").write_text(json.dumps(best, indent=2))
    labels = labels_for(r, model)
    r["Segment"] = np.take(labels, model.labels_)
    r.to_csv(OUT / "customers.csv", index=False)
    export_segments(r)
    scores.to_csv(OUT / "scores.csv", index=False)
    daily = d.groupby(["Day", "Country"]).agg(
        Orders=("InvoiceNo", "nunique"),
        Sales=("Amount", "sum"),
        Units=("Quantity", "sum"),
    )
    assert daily.Orders.sum() == d.InvoiceNo.nunique()
    daily.to_csv(OUT / "daily.csv")
    d.groupby("Description").agg(
        Units=("Quantity", "sum"),
        Buyers=("CustomerID", "nunique"),
        Sales=("Amount", "sum"),
    ).to_csv(OUT / "products.csv")
    meta = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "centers": model.cluster_centers_.tolist(),
        "labels": labels,
        "audit": audit,
        "rows": len(d),
        "test": evaluate(d),
    }
    (OUT / "model.json").write_text(json.dumps(meta, indent=2))
    graph = neighbors(d)
    (OUT / "neighbors.json").write_text(json.dumps(graph))
    print(len(graph), "searchable products")
    print(r.groupby("Segment").Monetary.sum())
    print(daily.groupby("Country").Sales.sum().nlargest(3))


if __name__ == "__main__":
    build()

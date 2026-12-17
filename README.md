# Shopper Spectrum

**Customer segmentation and product recommendations in e-commerce**

[Open the live dashboard](https://shopper-spectrum-ankit.streamlit.app/) · [Read the executed notebook](Shopper_Spectrum.ipynb) · [Download the HTML report](https://github.com/Ankit-builds1/shopper-spectrum/raw/refs/heads/main/Shopper_Spectrum.html) · [Get the source data](https://drive.google.com/file/d/1rzRwxm_CJxcRzfoo9Ix37A2JTlMummY-/view)

Which shoppers return most often? Which products attract the same buyers? Shopper Spectrum uses order histories to group customers by buying behavior and recommend five products for a selected item.

| Orders | Customers | Markets | Searchable products | Hit rate at 5 |
|---:|---:|---:|---:|---:|
| 18,402 | 4,334 | 37 | 3,229 | 52.27% |

![Shopper Spectrum overview with weekly purchases, sales by customer segment, market rankings and best-selling products](overview.png)

## Try the dashboard

| Tab | Try this | What to look for |
|---|---|---|
| Overview | Select France in the market filter | The summary shows 379 orders. The weekly chart updates. Rankings and segments stay global. |
| Customer segments | Enter 8 days, 10 orders and 3715.44 total spend. Choose **Predict Cluster**. | The app returns **High-Value** and **Higher frequency**. |
| Product finder | Type **Party Bunting** in **Product Name** and choose **Get Recommendations**. | Spotty Bunting ranks first with 299 shared buyers. |
| Model evaluation | Compare the silhouette curves and open the cleaning audit. | Inspect the trade-off between statistical separation and the four customer profiles. |

## What the orders reveal

The 686 High-Value shoppers represent **15.8% of customers and 64.0% of gross purchases**. The largest group, At-Risk, typically bought just once. A retailer could test a return offer for inactive shoppers separately from a second-order offer for recent buyers.

| Segment | Customers | Median days since purchase | Median orders | Median spend | Gross purchases |
|---|---:|---:|---:|---:|---:|
| High-Value | 686 | 8 | 10 | 3,715.44 | 5,593,496.43 |
| Regular | 1,182 | 52 | 4 | 1,357.54 | 2,129,199.84 |
| Occasional | 820 | 17 | 2 | 467.28 | 443,648.20 |
| At-Risk | 1,646 | 173 | 1 | 296.67 | 570,883.17 |

[Segment statistics](artifacts/segments.csv) · [Daily market totals](artifacts/daily.csv) · [Product rankings](artifacts/products.csv)

The United Kingdom accounts for 16,579 orders. November 2023 has the largest gross purchase total among complete months. December 2023 contains only nine days.

> **Why the dashboard opens with buyer counts.** The largest order contained 80,995 units of one product from one buyer. A matching cancellation followed 12 minutes later. The two largest reversed sales contribute 245,653.20 to the gross total of 8,737,227.64. Ranking by distinct buyers reduces the influence of bulk orders. The source gives no currency code, and the totals do not deduct returns.

## Customer segmentation

[Training pipeline](pipeline.py) · [All 14 model comparisons](artifacts/scores.csv) · [Silhouette winner](artifacts/best_model.json) · [Four segments](artifacts/model.json) · [Prediction code](engine.py)

Each customer contributes one row. **Recency** counts calendar days from the last purchase to 9 December 2023. A smaller value means a more recent purchase. **Frequency** counts distinct invoices so a ten-item basket counts as one order. **Monetary value** sums quantity × unit price.

The pipeline applies `log1p` to reduce the influence of extreme values, then standardizes each feature. It evaluates K-Means and Ward hierarchical clustering for 2 through 8 groups. K-Means uses 30 initializations and random seed 42.

| Candidate | Silhouette ↑ | Davies–Bouldin ↓ | K-Means inertia ↓ |
|---|---:|---:|---:|
| K-Means, 2 groups · deployed | 0.434 | 0.891 | 6,481.26 |
| K-Means, 3 groups | 0.342 | 1.037 | 4,870.93 |
| **K-Means, 4 groups · deployed** | **0.337** | **1.013** | **3,955.71** |
| Ward, 4 groups | 0.249 | 1.172 | — |

**Why two outputs?** The pipeline selects the highest silhouette across all 14 candidates and saves the winning two-cluster model. Its lower-frequency group has 2,685 customers with a median of one order. The higher-frequency group has 1,649 customers with a median of six orders. The prediction uses all three RFM inputs.

The app also runs an independent four-segment model. Inertia falls more slowly as the number of groups increases. Four groups preserve the distinction between recent light buyers and inactive shoppers, whose median recencies differ by 156 days. K-Means has the better silhouette and lower Davies–Bouldin score of the two four-group candidates.

The app loads the fitted means, scales, centroids and labels from JSON. It applies the training transformation and assigns the nearest centroid. The labels reflect observed group medians. At-Risk describes inactivity and does not estimate a probability of churn.

## Product recommendations

The [item-based recommender](pipeline.py) builds a sparse binary matrix with one row per product description and one column per customer. Buying a product several times still counts as one buyer. It ranks products by the cosine similarity of their buyer vectors.

**Similarity = shared buyers ÷ √(buyers of A × buyers of B)**

Each product needs at least five buyers and each pair needs three shared buyers. The text box accepts partial names and suggests close matches. The catalog covers 3,229 of 3,861 descriptions with five qualifying matches. The model excludes the query item. Rare and unseen items may lack enough history. Changes to a description can split the history of a single stock code.

<details>
<summary>See all five results for Party Bunting</summary>

| Rank | Product | Cosine similarity | Shared buyers |
|---:|---|---:|---:|
| 1 | Spotty Bunting | 0.470 | 299 |
| 2 | Tea Time Party Bunting | 0.380 | 140 |
| 3 | Regency Cakestand 3 Tier | 0.349 | 276 |
| 4 | White Hanging Heart T-Light Holder | 0.328 | 255 |
| 5 | Assorted Colour Bird Ornament | 0.302 | 209 |

A widely bought item can share many buyers with the query and still rank lower because cosine similarity adjusts for audience size.

</details>

### How well did recommendations work on later orders?

Training used purchases before 10 November 2023. For each of the 2,485 multi-item baskets in the final 30 days, the test selected one product at random using seed 42. A hit means at least one suggestion appeared elsewhere in that basket.

| Method | Baskets with a hit | Eligible baskets | Hit rate at 5 |
|---|---:|---:|---:|
| Item-based cosine similarity | 1,265 | 2,420 | **52.27%** |
| Most popular products by buyer count | 570 | 2,420 | 23.55% |

Both methods exclude the query and use the same eligible baskets. The recommender covered **97.38%** of queries. The other 65 had too little training history. The test measures same-basket retrieval over one seasonal window. Measuring incremental sales would require a separate experiment. The live app uses [matches fitted on all dates](artifacts/neighbors.json).

## Data and architecture

The [original CSV](https://drive.google.com/file/d/1rzRwxm_CJxcRzfoo9Ix37A2JTlMummY-/view) covers 1 December 2022 through 9 December 2023. Each row is an invoice line. The public app runs from prepared files without downloading transactions or training during startup.

```mermaid
flowchart TD
    A[Source CSV] --> B[Verify SHA-256 and clean invoice lines]
    B --> C[Customer RFM]
    B --> D[Product and buyer matrix]
    B --> E[Market and product totals]
    C --> F[Log transform and standardize]
    F --> G[Compare K-Means and Ward]
    G --> H[Centroids and segment summaries]
    D --> I[Cosine similarity and top five matches]
    H --> J[Streamlit dashboard]
    I --> J
    E --> J
```

<details>
<summary>Cleaning audit · 541,909 source rows to 391,153 merchandise lines</summary>

| Sequential filter | Removed | Remaining |
|---|---:|---:|
| Missing customer ID | 135,080 | 406,829 |
| Invoice number beginning with C | 8,905 | 397,924 |
| Nonpositive quantity or unit price | 40 | 397,884 |
| Exact duplicate lines | 5,192 | 392,692 |
| Bank charges, carriage, postage and manual entries | 1,539 | 391,153 |

The raw file has 5,268 exact duplicates. Earlier filters already remove some of them. Without a unique line ID, genuinely repeated lines can look identical. Excluding anonymous sales also limits the conclusions to identifiable customers.

</details>

## Run locally

Use Python 3.12. The app requires only the files in this repository.

```bash
git clone https://github.com/Ankit-builds1/shopper-spectrum.git
cd shopper-spectrum
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.port 8511
```

Open [localhost on port 8511](http://localhost:8511). Streamlit Community Cloud runs [app.py](app.py) from the `main` branch with [the runtime dependencies](requirements.txt).

### Rebuild and verify

1. Download the [source file](https://drive.google.com/file/d/1rzRwxm_CJxcRzfoo9Ix37A2JTlMummY-/view) and save it as `data/online_retail.csv`. The pipeline checks the file against the SHA-256 digest in [pipeline.py](pipeline.py).
2. Run the commands below from the repository root in the activated environment.
3. Restart Streamlit after rebuilding. To rerun the notebook, select the same environment as the kernel and run all cells from the project root.

```bash
python -m pip install -r requirements-dev.txt
python pipeline.py
python -m pytest -q
```

The [test suite](test_project.py) checks cleaning and RFM calculations, saved predictions, all 3,229 recommendation lists and the app controls. Rebuilding creates a local customer table so the tests can also compare all 4,334 assignments. Git excludes that table and the raw CSV.

## Review guide

| Question | Where to look |
|---|---|
| How were missing records, duplicates and extreme orders handled? | [Notebook, cleaning and reversals](Shopper_Spectrum.ipynb) |
| Where are the country, product, time series, order value and RFM plots? | [Executed notebook with six figures](Shopper_Spectrum.ipynb) |
| How were the clusters selected and interpreted? | [Model comparisons](artifacts/scores.csv), [segment profiles](artifacts/segments.csv) and the notebook scatter plot |
| Where are the similarity heatmap and basket evaluation? | [Notebook, final analysis cells](Shopper_Spectrum.ipynb) and [evaluation counts](artifacts/model.json) |
| Can I use both features without installing Python? | [Live dashboard](https://shopper-spectrum-ankit.streamlit.app/) |

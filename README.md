# Shopper Spectrum

Explore retail orders, classify a customer from purchase history and find five products with overlapping buyers. The Streamlit app reads a local snapshot. It needs no external API or training job at startup.

![Retail dashboard](overview.png)

## Run the app

From the project folder with Python 3.12 and uv installed, run the following in PowerShell. Skip the first two lines if the environment is already installed.

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8511
```

Open [the local dashboard](http://127.0.0.1:8511). Try 8 days, 10 orders and 3715.44 total spend in Customer segments. In Product finder, type Party Bunting and select Get recommendations. The country filter applies to the overview totals and weekly chart. Other panels cover all countries.

## Findings

The [source CSV](https://drive.google.com/file/d/1rzRwxm_CJxcRzfoo9Ix37A2JTlMummY-/view) spans 1 December 2022 to 9 December 2023. Of 541,909 lines, 391,153 remained across 18,402 orders, 4,334 customers and 37 countries. Sequential exclusions were 135,080 missing customer IDs, 8,905 cancellation lines, 40 invalid quantities or prices, 5,192 repeated lines and 1,539 manual or service entries.

| Segment | Customers | Median days since purchase | Median orders | Gross purchases |
|---|---:|---:|---:|---:|
| High-Value | 686 | 8 | 10 | 5,593,496.43 |
| Regular | 1,182 | 52 | 4 | 2,129,199.84 |
| Occasional | 820 | 17 | 2 | 443,648.20 |
| At-Risk | 1,646 | 173 | 1 | 570,883.17 |

The largest segment has a median of one order. Test a return offer against a control group before spending on reactivation. Inactivity alone does not establish churn.

The file does not specify currency. Gross purchases include the original sales on reversed orders. Two such sales alone contribute 245,653.20. Review returns before using this analysis for financial reporting. December 2023 covers only nine days.

## Architecture

```mermaid
flowchart LR
    A[Verified CSV] --> B[Clean merchandise lines]
    B --> C[Customer RFM]
    B --> D[Binary buyer and product matrix]
    B --> E[Daily and product totals]
    C --> F[Log transform and scale]
    F --> G[K-Means centroids]
    D --> H[Cosine neighbors]
    G --> I[JSON and CSV artifacts]
    H --> I
    E --> I
    I --> J[Streamlit and Plotly]
```

- **Segmentation** uses distinct invoices, days since the last purchase relative to 9 December 2023 and total spend. K-Means and Ward were compared for 2–8 clusters. Two K-Means groups scored highest on silhouette (0.434). Four groups (0.337 versus Ward’s 0.249) distinguish light recent buyers from inactive customers and regular shoppers from heavy buyers. The app uses the saved scaling parameters and nearest centroid.
- **Product matching** counts each buyer once per normalized product description. Five buyers per item and three shared buyers per pair are required. Of 3,861 descriptions, 3,229 have five supported neighbors. Unseen products have no recommendations.
- **Evaluation** trains on orders before 10 November 2023. For each of 2,485 later multi-item baskets, one random item serves as the query. Among 2,420 supported queries, five suggestions recovered another basket item 1,265 times (52.3%). The popularity baseline hit 570 times (23.6%). This measures basket overlap over one month. A sales impact estimate would require a separate experiment.

## Reproduce the analysis

[Read the executed notebook](Shopper_Spectrum.ipynb) or open Shopper_Spectrum.html in a browser. The original CSV stays outside the distribution. To rebuild from a fresh copy, save the linked file as data/online_retail.csv. The pipeline verifies its SHA-256 digest before fitting.

```powershell
uv pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe pipeline.py
.\.venv\Scripts\python.exe -m pytest -q
```

Select the same Python environment in a notebook editor to rerun the analysis. Restart the app after rebuilding its cached data. The tests cover the cleaning rules, inference parity across every customer, recommendation constraints and interactive controls.

## Hosting

For a Streamlit host, use Python 3.12 with app.py as the entry point. Include engine.py, requirements.txt, .streamlit/config.toml and artifacts/. No raw invoice file is needed. The public app uses segment summaries. Individual RFM rows stay local.

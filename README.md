# AI-Driven Multi-Warehouse Inventory Management and Demand Forecasting System

OMBA final year project. Uses free, open-source tools only.

## Run it

```bash
pip install -r requirements.txt
python run.py                  # builds output/dashboard.html (1 to 2 minutes)
python -m pytest -q            # tests
streamlit run app.py           # live app: record sales, receipts and transfers
python robustness.py           # optional: repeats the study on five simulated datasets
```

`robustness.py` writes `output/robustness.csv`. Run `run.py` after it to show those results on the dashboard.

Open `output/dashboard.html` in any browser. It needs no server.

## Use the real data

1. Download "Forecasts for Product Demand" from Kaggle (free account):
   https://www.kaggle.com/datasets/felixzhao/productdemandforecasting
2. Put `Historical Product Demand.csv` in the `data` folder.
3. Run `python run.py` again. The "simulated data" notice disappears.

Without that file the project creates **simulated** data with the same columns.
Never present simulated results as real findings.

## What each file does

| File | Purpose |
|---|---|
| `ims/config.py` | All assumptions: costs, lead time, service factor |
| `ims/data.py` | Loads, cleans and selects data; creates simulated data |
| `ims/forecast.py` | Moving average, ARIMA and LightGBM, with accuracy measures |
| `ims/inventory.py` | Safety stock, reorder point, EOQ, ABC, transfer rule |
| `ims/simulate.py` | Day-by-day simulation and costs |
| `ims/policies.py` | The four policies compared |
| `ims/db.py` | SQLite database and safe stock changes |
| `ims/report.py`, `templates/dashboard.html` | HTML dashboard |
| `run.py` | Runs everything in order |
| `app.py` | Streamlit app |

## Method in brief

- Last 6 months: test. The 12 months before: choose the best method and estimate error.
- Every forecast uses only months before its forecast date. A test checks this.
- All policies start with the same stock and use the same formulas, so differences come
  from the forecast and the transfer rule.
- A transfer is made only if it costs less than the lost sales and the sender stays above
  its reorder point.

## Limitations

- The dataset has no stock, lead times or costs. All of these are assumptions in `config.py`.
- Recorded orders are treated as demand. Quantities in brackets are treated as returns and excluded.
- Purchase cost and the value of stock left at the end are not in total cost.
- One supplier lead time is used for every product, and unmet demand is lost.
- The Streamlit app has no login. Run it on your own computer only.
- Stock shown in the dashboard and app is sample data from the simulation.

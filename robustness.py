"""Repeat the comparison on five differently seeded SIMULATED datasets.

One dataset can favour a method by chance. This checks whether the result repeats.
"""
import pandas as pd
from ims import config as C, data, forecast
from ims.policies import Comparison, series_table

rows = []
for seed in (42, 7, 11, 23, 101):
    d = data.select(data.clean(data.simulate_orders(seed))[0])
    uc = data.unit_costs(d["products"])
    y, _, codes = series_table(d)
    f = forecast.run_all(y, codes)
    c = Comparison(d, uc, f)
    row = dict(seed=seed, best=f["best"], **{f"WAPE {m}": round(f["test"][m][1]["WAPE"], 2) for m in C.METHODS})
    for label, (r, *_) in zip(("fixed", "moving avg", "forecast", "forecast+transfers"), c.run()):
        row[f"cost {label}"], row[f"fill {label}"] = round(r["total"]), round(r["fill_rate"], 2)
    rows.append(row)
table = pd.DataFrame(rows)
C.OUTPUT.mkdir(exist_ok=True)
table.to_csv(C.OUTPUT / "robustness.csv", index=False)
print(table.T.to_string())

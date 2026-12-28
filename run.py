"""Run the whole project: data -> forecasts -> policies -> database -> HTML dashboard."""
import json
import time
import numpy as np
import pandas as pd
from ims import config as C, data, db, forecast, report
from ims.inventory import abc_classes, plan_orders, plan_transfers, reorder_point
from ims.policies import Comparison, cube, series_table


def main():
    began = time.time()
    C.OUTPUT.mkdir(exist_ok=True)
    raw, real = data.load_orders()
    clean, quality = data.clean(raw)
    d = data.select(clean)
    print(f"{'REAL' if real else 'SIMULATED'} data: {quality['kept']:,} of {quality['rows']:,} rows kept, "
          f"{len(d['products'])} products, {len(d['warehouses'])} warehouses")
    mask, uc = d["mask"], data.unit_costs(d["products"])
    y, where, codes = series_table(d)
    print("Training forecasting models (about a minute or two)...")
    f = forecast.run_all(y, codes)
    best = f["best"]
    print(f"Best method on validation months: {best}")

    comparison = Comparison(d, uc, f)
    compare = comparison.run
    base = compare()
    print("Running what-if scenarios...")
    grid = {f"{a}|{l}|{z}": [r[0] for r in compare(a, l, z)]
            for a in (0.8, 1.0, 1.2) for l in (7, 14, 21) for z in (1.28, 1.65, 2.33)}
    sensitivity = []
    for name, key in (("Order cost", "ORDER_COST"), ("Holding cost", "HOLDING_RATE"),
                      ("Shortage cost", "SHORTAGE_RATE"), ("Transfer cost", "TRANSFER_FIXED")):
        old = getattr(C, key)
        for change in (0.5, 1.5):
            setattr(C, key, old * change)
            runs = compare()
            sensitivity.append(dict(name=name, change=change, totals=[r[0]["total"] for r in runs]))
        setattr(C, key, old)

    # Current position: stock left by the fixed policy on the last day (sample records).
    _, on, pipe = base[0]
    on = np.floor(on)
    future = f["future"][best]
    next_d, s = cube(mask, future)[:, :, 0], comparison.sigma[best]
    rop = np.where(mask, reorder_point(next_d, s, C.LEAD_DAYS), 0)
    due = pipe > 0
    wait = np.where(due.any(axis=2), due.argmax(axis=2) + 1, C.LEAD_DAYS)
    moves = plan_transfers(on, wait, next_d, rop, uc, mask)
    after = on + pipe.sum(axis=2)
    for p, a, b, q, _ in moves:
        after[p, a] -= q; after[p, b] += q
    buy = plan_orders(after, next_d, rop, uc, mask)
    abc = abc_classes((d["monthly"][:, :, -12:].sum(axis=(1, 2))) * uc)

    C.DB_PATH.unlink(missing_ok=True)
    con = db.connect()
    future_months = [str(d["months"][-1] + i) for i in range(1, C.HORIZON + 1)]
    db.load(con, d, abc, uc, on, pipe, future, s, best, future_months)
    con.close()

    # Results of robustness.py, if it has been run (simulated data only).
    repeat_file, repeats = C.OUTPUT / "robustness.csv", []
    if repeat_file.exists() and not real:
        repeats = pd.read_csv(repeat_file).to_dict("records")

    r0 = lambda v: [int(round(float(x))) for x in v]
    payload = dict(
        title=C.TITLE, real=real, quality=quality, best=best, products=d["products"], abc=abc,
        categories=d["categories"], cost=uc.tolist(), warehouses=d["warehouses"],
        months=[str(m) for m in d["months"]], future_months=future_months, test=C.TEST_MONTHS,
        methods=list(C.METHODS), accuracy=f["test"], validation=f["valid"], importance=f["importance"],
        series=[dict(p=int(p), w=int(w), y=r0(y[k]),
                     t={m: r0(f["test_fc"][m][k]) for m in C.METHODS},
                     f={m: r0(f["future"][m][k]) for m in C.METHODS},
                     on=int(on[p, w]), due=int(pipe[p, w].sum()), rop=int(np.ceil(rop[p, w])),
                     ss=int(np.ceil(rop[p, w] - next_d[p, w] * C.LEAD_DAYS / C.DAYS_PER_MONTH)),
                     buy=int(buy[p, w]), wait=int(wait[p, w])) for k, (p, w) in enumerate(where)],
        moves=[list(m) for m in moves], policies=comparison.names, grid=grid, sensitivity=sensitivity, repeats=repeats,
        days=len(d["days"]),
        assume=dict(lead=C.LEAD_DAYS, z=C.Z, order=C.ORDER_COST, holding=C.HOLDING_RATE,
                    shortage=C.SHORTAGE_RATE, tfixed=C.TRANSFER_FIXED, trate=C.TRANSFER_RATE, tdays=C.TRANSFER_DAYS))
    (C.OUTPUT / "results.json").write_text(json.dumps(payload), encoding="utf-8")
    pd.DataFrame([dict(Policy=n, Total_cost=r["total"], **r["cost"],
                       **{k: v for k, v in r.items() if k not in ("cost", "total")})
                  for n, (r, *_) in zip(comparison.names, base)]).to_csv(C.OUTPUT / "policy_comparison.csv", index=False)
    pd.DataFrame([dict(Method=m, Months_ahead=h, **v) for m in C.METHODS for h, v in f["test"][m].items()]
                 ).to_csv(C.OUTPUT / "forecast_accuracy.csv", index=False)
    path = report.write(payload)
    for n, (r, *_) in zip(comparison.names, base):
        print(f"{n:34s} cost {r['total']:>12,.0f}  fill {r['fill_rate']:.2f}%  stock {r['avg_stock_value']:,.0f} transfers {r['transfers']}")
    for m in C.METHODS:
        print(f"{m:16s} test WAPE by horizon", [round(v["WAPE"], 2) for v in f["test"][m].values()],
              "valid", round(f["valid"][m][1]["WAPE"], 2))
    print(f"Done in {time.time() - began:.0f}s. Open {path}")


if __name__ == "__main__":
    main()

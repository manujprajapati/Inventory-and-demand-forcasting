import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ims import config as C, data, db, forecast, inventory as inv
from ims.simulate import simulate


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "t.db")
    with c:
        c.execute("INSERT INTO warehouses VALUES(1,'A'),(2,'B')")
        c.execute("INSERT INTO products VALUES(1,'P1','Cat','A',100)")
    yield c
    c.close()


def qty(c, w):
    r = c.execute("SELECT qty FROM stock WHERE product_id=1 AND warehouse_id=?", (w,)).fetchone()
    return r[0] if r else 0


def test_receipt_and_sale(con):
    db.record(con, 1, 1, 10, "receipt"); db.record(con, 1, 1, 4, "sale")
    assert qty(con, 1) == 6

def test_sale_cannot_exceed_stock(con):
    db.record(con, 1, 1, 3, "receipt")
    with pytest.raises(db.StockError): db.record(con, 1, 1, 4, "sale")
    assert qty(con, 1) == 3

@pytest.mark.parametrize("bad", [0, -1, 1.5, "2", True])
def test_bad_quantity(con, bad):
    with pytest.raises(db.StockError): db.record(con, 1, 1, bad, "receipt")

def test_transfer(con):
    db.record(con, 1, 1, 10, "receipt"); db.transfer(con, 1, 1, 2, 3)
    assert (qty(con, 1), qty(con, 2)) == (7, 3)

def test_transfer_rolls_back(con):
    db.record(con, 1, 1, 10, "receipt")
    with pytest.raises(Exception): db.transfer(con, 1, 1, 99, 3)
    assert qty(con, 1) == 10
    assert con.execute("SELECT COUNT(*) FROM movements").fetchone()[0] == 1

def test_ledger_matches_stock(con):
    db.record(con, 1, 1, 10, "receipt"); db.record(con, 1, 1, 2, "sale"); db.transfer(con, 1, 1, 2, 5)
    for w in (1, 2):
        total = con.execute("SELECT SUM(qty) FROM movements WHERE warehouse_id=?", (w,)).fetchone()[0]
        assert total == qty(con, w)


def test_formulas_by_hand():
    month = C.DAYS_PER_MONTH
    assert inv.safety_stock(10, month, 2) == pytest.approx(20)
    assert inv.reorder_point(100, 10, month, 2) == pytest.approx(120)
    assert inv.eoq(1000, 50, 100, .2) == pytest.approx(np.sqrt(2 * 1000 * 100 / 10))

def test_abc():
    assert inv.abc_classes([80, 15, 5]) == ["A", "B", "C"]

def test_transfer_keeps_sender_above_reorder_point():
    on = np.array([[0., 500.]]); rop = np.array([[200., 300.]])
    moves = inv.plan_transfers(on, np.array([[14, 14]]), np.array([[1000., 1000.]]), rop, np.array([500.]), np.ones((1, 2), bool))
    assert moves[0][:4] == (0, 1, 0, 200)

def test_no_transfer_when_not_worth_it():
    on = np.array([[0., 500.]]); rop = np.array([[2., 10.]])
    assert inv.plan_transfers(on, np.array([[14, 14]]), np.array([[4., 4.]]), rop, np.array([10.]), np.ones((1, 2), bool)) == []

def test_order_only_at_reorder_point():
    q = inv.plan_orders(np.array([[50., 101.]]), np.array([[100., 100.]]), np.array([[100., 100.]]), np.array([10.]), np.ones((1, 2), bool))
    assert q[0, 0] >= 50 and q[0, 1] == 0


def test_simulation_conserves_units():
    r = np.random.default_rng(0)
    dem = r.poisson(20, (3, 2, 90)).astype(float); fc = np.full_like(dem, 600.); s = np.full((3, 2), 60.)
    start = np.full((3, 2), 400.)
    res, on, pipe = simulate(dem, fc, s, np.array([100., 200, 300]), np.ones((3, 2), bool), start, True)
    assert (on >= 0).all() and res["total"] == pytest.approx(sum(res["cost"].values()))
    assert 0 <= res["fill_rate"] <= 100

def test_no_demand_lost_with_plenty_of_stock():
    dem = np.ones((1, 1, 30))
    res, on, _ = simulate(dem, np.full_like(dem, 30.), np.zeros((1, 1)), np.array([10.]), np.ones((1, 1), bool), np.array([[1000.]]))
    assert res["fill_rate"] == 100 and res["orders"] == 0 and on[0, 0] == 970


def test_cleaning():
    raw = pd.DataFrame([["P", "W", "C", "2012/1/5", "10 "], ["P", "W", "C", None, "5"],
                        ["P", "W", "C", "2012/1/6", "(7)"], ["P", "W", "C", "2012/1/7", "x"]], columns=data.COLUMNS)
    df, rep = data.clean(raw)
    assert df["Order_Demand"].tolist() == [10] and rep["returns"] == 1 and rep["missing_date"] == 1

def test_metrics():
    m = forecast.metrics([10, 10], [12, 8])
    assert m["WAPE"] == 20 and m["Bias"] == 0

def test_forecasts_ignore_the_future():
    """Changing later months must not change a forecast made earlier (no data leakage)."""
    y = np.random.default_rng(1).gamma(5, 40, (12, 40)); z = y.copy(); z[:, 36:] *= 9
    codes = np.column_stack([np.arange(12) % 3, np.arange(12) % 2, np.arange(12)])
    assert np.allclose(forecast.moving_average(y, [36]), forecast.moving_average(z, [36]))
    assert np.allclose(forecast.lightgbm(y, codes, [36])[0], forecast.lightgbm(z, codes, [36])[0])
    assert np.allclose(forecast._arima_one(y[0], [36], {36}), forecast._arima_one(z[0, :36], [36], {36}), rtol=1e-6)

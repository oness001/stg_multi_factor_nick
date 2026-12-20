# -*- coding: utf-8 -*-
"""多进程分级诊断:定位"进程池打不开"的病因。跑完可删。"""
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _echo(x):
    return (os.getpid(), x)


def _payload_worker(payload, val):
    df, arr = payload
    return (os.getpid(), len(df), round(float(arr.sum()), 3), val)


def _factor_import_worker(factor_module_name):
    import importlib
    mod = importlib.import_module(factor_module_name)
    return (os.getpid(), hasattr(mod, "channel_up_dn_k"))


def _stage_a():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as pool:
        r = list(pool.map(_echo, range(4)))
    return sorted({pid for pid, _ in r})


def _stage_b():
    from concurrent.futures import ProcessPoolExecutor
    market_df = pd.DataFrame({
        "datetime": pd.date_range("2026-08-01", periods=9796, freq="15min", tz="UTC"),
        "open": np.random.rand(9796), "high": np.random.rand(9796),
        "low": np.random.rand(9796), "close": np.random.rand(9796),
        "volume": np.random.rand(9796),
    })
    basedata = pd.DataFrame({f"col{i}": np.random.rand(9796) for i in range(25)})
    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_payload_worker, (market_df, basedata["col0"].to_numpy()), i) for i in range(4)]
        return [f.result()[0] for f in futs]


def _stage_c():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as pool:
        return pool.submit(_factor_import_worker, "factor_pool_channel_V2_raw").result()


def _stage_d():
    """完整路径:按名导入 demo 模块,initializer 建真实 ctx,跑一列 STOCHRSI"""
    import 信号点统计_15min_demo as spd
    start = pd.to_datetime("2026-08-01", utc=True)
    end = pd.to_datetime("2026-11-30", utc=True)
    market_df = spd.load_market_data(start, end, spd.get_market_data_path("GCmain", "15min"), 30)
    basedata = spd.build_basedata(market_df, [10, 20, 30, 40, 50])
    ev = np.ones(len(market_df), dtype=bool)
    cfg = {"n_set": [10, 20, 30, 40, 50], "primary_n": 20, "round_trip_cost": 0.0016,
           "n_blocks": 10, "pair_mode": "long_only"}
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2, initializer=spd._init_worker,
                             initargs=(market_df, basedata, ev, ev.copy(),
                                       np.zeros(len(market_df), dtype=bool),
                                       cfg, "factor_pool_channel_V2_raw")) as pool:
        sid = "right_STOCHRSI_K_direct_long^110^BB^121^1.2"
        pool_sid, rows, err = pool.submit(spd._eval_signal_id, sid).result()
        return (pool_sid, None if rows is None else len(rows), err)


if __name__ == "__main__":
    print("=" * 64)
    print(f"解释器: {sys.executable}")
    print(f"Python : {sys.version.split()[0]}")
    stages = [
        ("A. 进程池基础(spawn 2 worker)", _stage_a),
        ("B. 真实规模 initargs(行情+basedata)", _stage_b),
        ("C. worker 内按名导入因子池", _stage_c),
        ("D. 完整路径(_init_worker+一列评估)", _stage_d),
    ]
    for name, fn in stages:
        t0 = time.time()
        try:
            r = fn()
            print(f"[PASS] {name} ({time.time() - t0:.1f}s) | {str(r)[:100]}")
        except Exception:
            import traceback
            print(f"[FAIL] {name} ({time.time() - t0:.1f}s) <<< 病因在这一级")
            traceback.print_exc()
            break
    print("=" * 64)

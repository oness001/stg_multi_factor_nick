# -*- coding: utf-8 -*-
"""V500 vs V600 对拍验证(临时脚本, 验证后删除)"""
import sys
import time
sys.path.insert(0, r"D:\stg_multi_factor_nick")
import numpy as np
import pandas as pd

CSV = r"D:\stg_multi_factor_nick\run_data_result\signal-V3-11month-trailing_stop\15min\stg_results_inverse\CLmain_20260701_20261125_4_1_res_metrics.csv"
MK = {"CLmain": r"D:\贵金属_data\comex_15min\comex_CLmain_15min.csv"}
M_LIST = ["因子工程.测试文档.filter_pool",
          "因子工程.测试文档.factor_pool_channel_V2_raw",
          "因子工程.测试文档.exit_pool_2"]

BASE_CFG = {"transaction_cost": 0.0005, "rf": 0.0, "jz_mode": "d",
            "start": "2026-07-01", "end": "2026-11-25",
            "resample_rule": "1MS", "base_time_inv": "15min", "his_buff_days": 30}


def dict_diff(d5, d6):
    out = []
    for mk in set(d5) | set(d6):
        a, b = d5.get(mk, "<缺>"), d6.get(mk, "<缺>")
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            if abs(a - b) > 1e-8 + 1e-8 * abs(a):
                out.append(f"{mk}: {a} vs {b}")
        elif a != b:
            out.append(f"{mk}: {a!r} vs {b!r}")
    return out


def main():
    from 因子工程.全流程运行文档.优化回测_V500_new import run_batch_single_stg_with_jz as v5_run
    from 因子工程.全流程运行文档.优化回测_V600 import run_batch_single_stg as v6_run

    df = pd.read_csv(CSV)
    names = [x for x in df['策略名称'].dropna().astype(str).tolist() if x]
    print(f"对拍策略数: {len(names)}")

    # 与 V500 严格对齐: 子时段全算(None) + 回传序列
    cfg5 = dict(BASE_CFG)
    cfg6 = {**BASE_CFG, "return_series": True, "sub_period_last_n": None, "keep_factor_dict": False}

    t0 = time.time(); (n5, pos5, jz5), met5 = v5_run("CLmain", MK, names, cfg5, M_LIST, cpu_n=1); t5 = time.time() - t0
    t0 = time.time(); (n6, pos6, jz6), met6 = v6_run("CLmain", MK, names, cfg6, M_LIST, cpu_n=1); t6 = time.time() - t0
    print(f"\nV500: 成功 {len(met5)} 个, 用时 {t5:.1f}s")
    print(f"V600: 成功 {len(met6)} 个, 用时 {t6:.1f}s  (单进程加速 {t5 / max(t6, 1e-9):.2f}x)")

    m5 = {m['策略名称']: m for m in met5}
    m6 = {m['策略名称']: m for m in met6}

    issues = []
    for k in set(m5) | set(m6):
        if k not in m5 or k not in m6:
            issues.append(f"[缺失] {k[:80]}")
            continue
        for line in dict_diff(m5[k], m6[k]):
            issues.append(f"[指标] {k[:60]} | {line}")

    jz_bad = 0
    for k in m6:
        if k in jz5.columns and k in jz6.columns:
            a5 = jz5[k].to_numpy(dtype=float)
            a6 = jz6[k].to_numpy(dtype=float)
            if not np.allclose(a5, a6, atol=1e-9, equal_nan=True):
                jz_bad += 1
                if jz_bad <= 3:
                    issues.append(f"[净值] {k[:60]} maxdiff={np.nanmax(np.abs(a5 - a6))}")

    pos_bad = 0
    for k in m6:
        if k in pos5.columns and k in pos6.columns:
            a5 = np.nan_to_num(pos5[k].to_numpy(dtype=float))
            a6 = np.nan_to_num(pos6[k].to_numpy(dtype=float))
            if not np.array_equal(a5, a6):
                pos_bad += 1
                if pos_bad <= 3:
                    d = np.where(a5 != a6)[0][:5]
                    issues.append(f"[持仓] {k[:60]} 不一致bar={d.tolist()}")

    print(f"\n指标差异条数: {len(issues)} | 净值不一致策略: {jz_bad} | 持仓不一致策略: {pos_bad}")
    for s in issues[:20]:
        print("  " + s)
    if not issues:
        print("== 指标/净值/持仓: V500 与 V600 完全一致 ==")

    # ---- 多进程一致性 ----
    (_, _, _), met6b = v6_run("CLmain", MK, names, cfg6, M_LIST, cpu_n=4)
    m6b = {m['策略名称']: m for m in met6b}
    diff = 0
    for k in set(m6) | set(m6b):
        if k not in m6 or k not in m6b or dict_diff(m6.get(k, {}), m6b.get(k, {})):
            diff += 1
    print(f"\n多进程(4 workers): 成功 {len(met6b)}/{len(met6)}, 与单进程不一致策略数: {diff}")

    # ---- 控制字段验证: sub_period_last_n=3 ----
    cfg6c = {**BASE_CFG, "return_series": False, "sub_period_last_n": 3}
    (_, _, _), met6c = v6_run("CLmain", MK, names, cfg6c, M_LIST, cpu_n=1)
    mm = met6c[0]
    pref = sorted({kk.split('+')[0] for kk in mm if '+' in str(kk)})
    print(f"sub_period_last_n=3 → 子时段前缀: {pref}")
    print("\nDONE")


if __name__ == "__main__":
    main()

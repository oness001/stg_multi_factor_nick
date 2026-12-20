# -*- coding: utf-8 -*-
"""K/J 成对函数同质化检验：
同一参数组合（N1/T2/N3/F4/出场/方向完全一致）下，只把函数名从 K 版换成 J 版，
配对比较两者回测收益是否一致。一致 → 两函数同质（可互相替代）；差异大 → 各有信息。
对照组：不同指标、相同样式的配对（理论上应显示低相关）。"""
import pandas as pd
import numpy as np

BASE = 'D:/stg_multi_factor_nick/run_data_result/策略dir/signal-V600-11month-trailing_stop_profit_plus2-both/raw_base_ft/'
RETS = ['累计收益率%', '2026-09-01+累计收益率%', '2026-10-01+累计收益率%', '2026-11-01+累计收益率%']

PAIRS_KJ = [
    ('right_STOCHRSI_K_2madiff', 'right_STOCHRSI_J_2madiff'),
    ('right_SMI_K_2madiff', 'right_SMI_J_2madiff'),
    ('right_STOCH_K_2madiff', 'right_STOCH_J_2madiff'),
    ('right_STOCH_K_direct', 'right_STOCH_J_direct'),
    ('right_SMI_K_direct', 'right_SMI_J_direct'),
    ('right_STOCHRSI_K_direct', 'right_STOCHRSI_J_direct'),
    ('right_RVI_K_direct', 'right_RVI_J_direct'),
    ('right_RVI_K_2madiff', 'right_RVI_J_2madiff'),
]
PAIRS_CTRL = [  # 对照组：同风格不同指标（预期低相关）
    ('right_SMI_K_direct', 'right_STOCH_K_direct'),
    ('right_STOCHRSI_K_2madiff', 'right_SMI_K_2madiff'),
    ('right_RVI_K_direct', 'right_STOCHRSI_K_direct'),
]

def parse(s):
    parts = s.split('&')
    long_full = parts[1].split('+', 1)[1]
    fname, lparams = long_full.split('^', 1)
    short_full = parts[2].split('+', 1)[1]
    _, sparams = short_full.split('^', 1)
    # 除函数名外的全部内容：多空参数 + 出场 + 方向
    key = '^'.join([lparams, sparams] + parts[3:])
    return fname[:-5] if fname.endswith('_long') else fname, key

def load(sym, fn):
    df = pd.read_csv(BASE + fn, encoding='utf-8-sig')
    info = df['策略名称'].map(parse)
    df['func'] = [x[0] for x in info]
    df['key'] = [x[1] for x in info]
    for c in RETS:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df

def compare(df, fa, fb):
    da = df[df['func'] == fa].set_index('key')
    db = df[df['func'] == fb].set_index('key')
    keys = da.index.intersection(db.index)
    if len(keys) < 5:
        return None
    ra, rb = da.loc[keys], db.loc[keys]
    ret_a, ret_b = ra['累计收益率%'], rb['累计收益率%']
    d = (ret_a - ret_b).abs()
    seg_a = pd.concat([ra[c] for c in RETS[1:]])
    seg_b = pd.concat([rb[c] for c in RETS[1:]])
    ok = seg_a.notna() & seg_b.notna()
    seg_corr = np.corrcoef(seg_a[ok], seg_b[ok])[0, 1] if ok.sum() >= 5 else np.nan
    return {
        'n配对': len(keys),
        '收益相关': round(np.corrcoef(ret_a, ret_b)[0, 1], 3),
        '分段相关': round(seg_corr, 3),
        '|Δ|中位': round(d.median(), 2),
        '|Δ|P90': round(d.quantile(0.9), 2),
        '≤1pp比例': round((d <= 1.0).mean() * 100, 1),
    }

for sym, fn in [('BTC', 'BTCmain_15min_20260701_20261130.csv'),
                ('GC', 'GCmain_15min_20260701_20261130.csv')]:
    df = load(sym, fn)
    rows = []
    for fa, fb in PAIRS_KJ:
        r = compare(df, fa, fb)
        if r: rows.append({'品种': sym, '类型': 'K/J 同指标', '配对': f"{fa[6:]} vs {fb[6:]}", **r})
    for fa, fb in PAIRS_CTRL:
        r = compare(df, fa, fb)
        if r: rows.append({'品种': sym, '类型': '对照组(异指标)', '配对': f"{fa[6:]} vs {fb[6:]}", **r})
    if not rows:
        print(f"\n================ {sym} 同质化检验 ================")
        print(f"[跳过] {sym} 各配对的共同参数组合数 < 5，样本不足以做配对检验")
        continue
    out = pd.DataFrame(rows).sort_values(['类型', '收益相关'], ascending=[True, False])
    print(f"\n================ {sym} 同质化检验 ================")
    print(out.to_string(index=False))

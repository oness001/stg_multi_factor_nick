# -*- coding: utf-8 -*-
"""按信号函数聚合统计收益：raw_base_ft 全集为主，ft_pool 看存活率。口径：全期累计收益率%，中位数为主。"""
import pandas as pd
import numpy as np

BASE = r"D:\stg_multi_factor_nick\run_data_result\策略dir\signal-V600-11month-trailing_stop_profit_plus2-both"
FILES = {
    ("raw", "BTC"): rf"{BASE}\raw_base_ft\BTCmain_15min_20260701_20261130.csv",
    ("raw", "GC"): rf"{BASE}\raw_base_ft\GCmain_15min_20260701_20261130.csv",
    ("ft", "BTC"): rf"{BASE}\ft_pool\过滤结果_BTCmain_15min_20260701_20261130.csv",
    ("ft", "GC"): rf"{BASE}\ft_pool\过滤结果_GCmain_15min_20260701_20261130.csv",
}

def parse_name(s):
    parts = s.split('&')
    long_full = parts[1].split('+', 1)[1]          # right_XXX_long^N1^T2^N3^F4
    short_full = parts[2].split('+', 1)[1]
    fname = long_full.split('^')[0]
    lp, sp = long_full.split('^')[1:], short_full.split('^')[1:]
    base = fname[:-5] if fname.endswith('_long') else fname   # 去 _long
    return base, lp == sp

def load(kind, sym):
    df = pd.read_csv(FILES[(kind, sym)], encoding='utf-8-sig')
    info = df['策略名称'].map(parse_name)
    df['func'] = [x[0] for x in info]
    df['ls_same'] = [x[1] for x in info]
    df['ret'] = pd.to_numeric(df['累计收益率%'], errors='coerce')
    return df

def agg(df):
    g = df.groupby('func')['ret'].agg(
        n='count', 中位数='median', 均值='mean',
        正收益率pct=lambda x: (x > 0).mean() * 100,
        top20均值=lambda x: x[x >= x.quantile(0.8)].mean(),
    ).round(2)
    return g.sort_values('中位数', ascending=False)

def style_of(base):
    mid = base[len('right_'):]
    if '_2madiff' in mid: return '2madiff'
    if '_J0_' in mid: return 'J0通道'
    return 'direct'

def family_of(base):
    mid = base[len('right_'):]
    for tag in ('_2madiff', '_direct'):
        if tag in mid:
            mid = mid.split(tag)[0]
            break
    mid = mid.split('_J0_')[0] if '_J0_' in mid else mid
    fam = mid.split('_')[0]
    line = 'J' if mid.endswith('_J') else ('K' if mid.endswith('_K') else '-')
    return fam, line

raw = {s: load('raw', s) for s in ('BTC', 'GC')}
ft = {s: load('ft', s) for s in ('BTC', 'GC')}

# 长短参数是否一致
for s in ('BTC', 'GC'):
    bad = (~raw[s]['ls_same']).sum()
    print(f"[校验] {s} raw 长短信号参数不一致的行数: {bad}/{len(raw[s])}")

for s in ('BTC', 'GC'):
    print(f"\n================ {s} raw_base_ft 按函数（全期累计收益率%） ================")
    t = agg(raw[s])
    t.insert(0, '排名', range(1, len(t) + 1))
    print(t.to_string())
    print(f"[参考] {s} 全体策略收益中位数: {raw[s]['ret'].median():.2f}%")

# 风格 / 指标家族 rollup
for s in ('BTC', 'GC'):
    d = raw[s].copy()
    d['style'] = d['func'].map(style_of)
    fl = d['func'].map(family_of)
    d['fam'] = [x[0] for x in fl]
    d['line'] = [x[1] for x in fl]
    print(f"\n================ {s} 按风格 rollup（各函数中位数的加权汇总，权重=n） ================")
    r1 = d.groupby('style')['ret'].agg(函数数=lambda x: x.nunique(), n='count', 中位数='median', 正收益率pct=lambda x: (x>0).mean()*100).round(2)
    print(r1.to_string())
    print(f"\n================ {s} 按指标家族 rollup ================")
    r2 = d.groupby('fam')['ret'].agg(函数数=lambda x: x.nunique(), n='count', 中位数='median', 正收益率pct=lambda x: (x>0).mean()*100).round(2).sort_values('中位数', ascending=False)
    print(r2.to_string())

# ft 存活率
print("\n================ ft_pool 存活率（过滤后条数 / raw 条数） ================")
rows = []
for s in ('BTC', 'GC'):
    a = raw[s]['func'].value_counts()
    b = ft[s]['func'].value_counts()
    for f in a.index:
        rows.append({'品种': s, 'func': f, 'raw_n': a[f], 'ft_n': int(b.get(f, 0)),
                     '存活率pct': round(b.get(f, 0) / a[f] * 100, 1)})
surv = pd.DataFrame(rows)
print(surv.pivot(index='func', columns='品种', values=['raw_n', 'ft_n', '存活率pct']).to_string())

# 综合：两边排名合并
tb, tg = agg(raw['BTC']), agg(raw['GC'])
tb['rank_BTC'] = range(1, len(tb) + 1)
tg['rank_GC'] = range(1, len(tg) + 1)
comb = tb[['中位数', 'n', 'rank_BTC']].join(tg[['中位数', 'n', 'rank_GC']], how='outer',
      lsuffix='_BTC', rsuffix='_GC')
print("\n================ 综合排名（rank 越小越好；NaN=该品种无此函数） ================")
print(comb.sort_values(['rank_BTC', 'rank_GC']).to_string())

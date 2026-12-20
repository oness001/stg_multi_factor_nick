# -*- coding: utf-8 -*-
"""补充评价：① 筛选提升效果 ② ft_pool 函数排名 vs raw 排名一致性 ③ 分月排名稳健性 ④ 风险调整口径"""
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

ROOT = 'D:/stg_multi_factor_nick/run_data_result/策略dir/signal-V600-11month-trailing_stop_profit_plus2-both/'
FILES = {('raw','BTC'): ROOT+'raw_base_ft/BTCmain_15min_20260701_20261130.csv',
         ('raw','GC'):  ROOT+'raw_base_ft/GCmain_15min_20260701_20261130.csv',
         ('ft','BTC'):  ROOT+'ft_pool/过滤结果_BTCmain_15min_20260701_20261130.csv',
         ('ft','GC'):   ROOT+'ft_pool/过滤结果_GCmain_15min_20260701_20261130.csv'}
RETS = ['累计收益率%','2026-09-01+累计收益率%','2026-10-01+累计收益率%','2026-11-01+累计收益率%']

def load(kind, sym):
    df = pd.read_csv(FILES[(kind,sym)], encoding='utf-8-sig')
    fn = df['策略名称'].map(lambda s: s.split('&')[1].split('+',1)[1].split('^')[0])
    df['func'] = [x[:-5] if x.endswith('_long') else x for x in fn]
    for c in RETS+['sharpe比率','最大回撤%','calmar比率','交易次数','交易成本占比%']:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors='coerce')
    return df

raw = {s: load('raw',s) for s in ('BTC','GC')}
ft  = {s: load('ft',s)  for s in ('BTC','GC')}

print('== ① 筛选提升（raw -> ft_pool 全体） ==')
for s in ('BTC','GC'):
    r, f = raw[s]['累计收益率%'], ft[s]['累计收益率%']
    rs, fs = raw[s]['sharpe比率'], ft[s]['sharpe比率']
    print(f"{s}: 收益中位数 {r.median():.2f}% -> {f.median():.2f}%  | sharpe中位 {rs.median():.2f} -> {fs.median():.2f}"
          f" | 回撤中位 {raw[s]['最大回撤%'].median():.1f}% -> {ft[s]['最大回撤%'].median():.1f}%")

print('\n== ② ft_pool 内按函数（中位数收益/中位sharpe/条数） + 与 raw 排名一致性 ==')
for s in ('BTC','GC'):
    a = raw[s].groupby('func').agg(n=('累计收益率%','count'), med=('累计收益率%','median')).sort_values('med',ascending=False)
    b = ft[s].groupby('func').agg(ft_n=('累计收益率%','count'), ft_med=('累计收益率%','median'),
                                  ft_sharpe=('sharpe比率','median'), ft_dd=('最大回撤%','median')).sort_values('ft_med',ascending=False)
    common = a.index.intersection(b.index)
    rho = spearmanr(a.loc[common,'med'].rank(), b.loc[common,'ft_med'].rank())[0] if len(common)>2 else np.nan
    print(f'--- {s}（raw/ft 排名 spearman={rho:.2f}, 共同函数 {len(common)} 个）---')
    print(b.round(2).to_string())

print('\n== ③ 分月稳健性：函数级全期排名 vs 各分段月排名的 spearman（raw） ==')
for s in ('BTC','GC'):
    d = raw[s]
    m = d.groupby('func')[RETS].median()
    base = m[RETS[0]].rank(ascending=False)
    row = {c.split('+')[0]: round(spearmanr(base, m[c].rank(ascending=False))[0],2) for c in RETS[1:]}
    print(f"{s}: {row}")

print('\n== ④ 风险调整口径（BTC raw）：按中位 sharpe / 中位 calmar 的前8名 ==')
d = raw['BTC']
g = d.groupby('func').agg(med_ret=('累计收益率%','median'), med_sharpe=('sharpe比率','median'),
                          med_calmar=('calmar比率','median'), med_dd=('最大回撤%','median'))
print('-- by sharpe --'); print(g.sort_values('med_sharpe',ascending=False).head(8).round(2).to_string())
print('-- by calmar --'); print(g.sort_values('med_calmar',ascending=False).head(8).round(2).to_string())
rho = spearmanr(g['med_ret'].rank(), g['med_sharpe'].rank())[0]
print(f"收益排名 vs sharpe排名 spearman = {rho:.2f}")

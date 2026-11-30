import pandas as pd
import os

pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 1000)



s = "GCmain"

df1 = pd.read_csv(
    rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-channel-V2-10month-trailing_stop_profit_plus-NEW-bzh\15min\entries_results\{s}_15min_entries_20260701_20261030_4_1_全量滚动窗口筛选结果.csv",
    usecols=['策略名称', '累计收益率%', 'calmar比率', 'max_period_sum_rate', '交易次数', '交易胜率%', '盈亏比', ])
df1['label'] = df1['策略名称'].apply(lambda x: x.replace('direct', "test").replace('bzh', "test"))
df1['label'] = df1['label'].apply(lambda x: x.split("&")[1].split("^")[0])
df2 = pd.read_csv(
    rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-channel-V2-10month-trailing_stop_profit_plus-NEW\15min\entries_results\{s}_15min_entries_20260701_20261030_4_1_全量滚动窗口筛选结果.csv",
    usecols=['策略名称', '累计收益率%', 'calmar比率', 'max_period_sum_rate', '交易次数', '交易胜率%', '盈亏比', ])

df2['label'] = df2['策略名称'].apply(lambda x: x.replace('direct', "test").replace('bzh', "test"))
df2['label'] = df2['label'].apply(lambda x: x.split("&")[1].split("^")[0])

df = pd.merge(df1, df2, on='label', how='inner', suffixes=['_bzh', "_raw"])

for g, v in df.groupby('label'):
    print(g)
    print(v.describe()[sorted([i for i in v.keys() if i not in ['label', '策略名称_bzh', '策略名称_raw']])])

print("*" * 100)

df1 = pd.read_csv(
    rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-channel-V2-10month-trailing_stop_profit_plus-NEW-bzh\15min\results_new_pool_zq\{s}_res_metrics_filter.csv",
    usecols=['策略名称', '累计收益率%', 'calmar比率', 'max_period_sum_rate', '交易次数', '交易胜率%', '盈亏比', ])
df1['label'] = df1['策略名称'].apply(lambda x: x.replace('direct', "test").replace('bzh', "test"))
df1['label'] = df1['label'].apply(lambda x: x.split("&")[1].split("^")[0])
df2 = pd.read_csv(
    rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-channel-V2-10month-trailing_stop_profit_plus-NEW\15min\results_new_pool_zq\{s}_res_metrics_filter.csv",
    usecols=['策略名称', '累计收益率%', 'calmar比率', 'max_period_sum_rate', '交易次数', '交易胜率%', '盈亏比', ])

df2['label'] = df2['策略名称'].apply(lambda x: x.replace('direct', "test").replace('bzh', "test"))
df2['label'] = df2['label'].apply(lambda x: x.split("&")[1].split("^")[0])

df = pd.merge(df1, df2, on='label', how='inner', suffixes=['_bzh', "_raw"])
# print(df1['label'])
# print(df2['label'])
for g, v in df.groupby('label'):
    print(g)
    print(v.describe()[sorted([i for i in v.keys() if i not in ['label', '策略名称_bzh', '策略名称_raw']])])


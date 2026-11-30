import pandas as pd
import os

pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 1000)



s = "GCmain"

df1 = pd.read_csv(
    rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-channel-V2-11month-trailing_stop-TEST\15min\entries_results\long-right_SMI_J0_direct_long_all_result.csv",
    )
df1['label'] = df1['策略名称'].apply(lambda x: x.replace('long', "test").replace('short', "test"))
df2 = pd.read_csv(
    rf"D:\nick01\stg_multi_factor_nick\因子工程\筛选模块-channel-V2-11month-trailing_stop-TEST\15min\entries_results\short-right_SMI_J0_direct_short_all_result.csv",
    )

df2['label'] = df2['策略名称'].apply(lambda x: x.replace('long', "test").replace('short', "test"))

df = pd.merge(df1, df2, on='label', how='inner', suffixes=['_l', "_s"]).fillna(0)
print(list(df.keys()))
print(df.describe())
print(df.tail())
lcol = ['累计收益率%_l','2026-01-01+累计收益率%_l', '2026-02-01+累计收益率%_l', '2026-03-01+累计收益率%_l', '2026-04-01+累计收益率%_l', '2026-05-01+累计收益率%_l', '2026-06-01+累计收益率%_l', '2026-07-01+累计收益率%_l', '2026-08-01+累计收益率%_l', '2026-09-01+累计收益率%_l', '2026-10-01+累计收益率%_l']
scol = ['累计收益率%_s','2026-01-01+累计收益率%_s', '2026-02-01+累计收益率%_s', '2026-03-01+累计收益率%_s', '2026-04-01+累计收益率%_s', '2026-05-01+累计收益率%_s', '2026-06-01+累计收益率%_s', '2026-07-01+累计收益率%_s', '2026-08-01+累计收益率%_s', '2026-09-01+累计收益率%_s', '2026-10-01+累计收益率%_s']
lscol = [ ]
for i in lcol:
    i2 = i+"s"
    df[i2] = df[i] + df[i.replace("l", "s")]
    lscol.append(i2)


sum_list_long = [[('2026-01-01+累计收益率%_l', '2026-02-01+累计收益率%_l', '2026-03-01+累计收益率%_l', '2026-04-01+累计收益率%_l',),'2026-05-01+累计收益率%_l'],
            [('2026-02-01+累计收益率%_l', '2026-03-01+累计收益率%_l', '2026-04-01+累计收益率%_l', '2026-05-01+累计收益率%_l',),'2026-06-01+累计收益率%_l'],
            [('2026-03-01+累计收益率%_l', '2026-04-01+累计收益率%_l', '2026-05-01+累计收益率%_l', '2026-06-01+累计收益率%_l',),'2026-07-01+累计收益率%_l'],
            [('2026-04-01+累计收益率%_l', '2026-05-01+累计收益率%_l', '2026-06-01+累计收益率%_l', '2026-07-01+累计收益率%_l',),'2026-08-01+累计收益率%_l'],
            [('2026-05-01+累计收益率%_l', '2026-06-01+累计收益率%_l', '2026-07-01+累计收益率%_l', '2026-08-01+累计收益率%_l',),'2026-09-01+累计收益率%_l'],
            [('2026-06-01+累计收益率%_l', '2026-07-01+累计收益率%_l', '2026-08-01+累计收益率%_l', '2026-09-01+累计收益率%_l',),'2026-10-01+累计收益率%_l']]

sum_list_short = [[('2026-01-01+累计收益率%_s', '2026-02-01+累计收益率%_s', '2026-03-01+累计收益率%_s', '2026-04-01+累计收益率%_s',),'2026-05-01+累计收益率%_s'],
            [('2026-02-01+累计收益率%_s', '2026-03-01+累计收益率%_s', '2026-04-01+累计收益率%_s', '2026-05-01+累计收益率%_s',),'2026-06-01+累计收益率%_s'],
            [('2026-03-01+累计收益率%_s', '2026-04-01+累计收益率%_s', '2026-05-01+累计收益率%_s', '2026-06-01+累计收益率%_s',),'2026-07-01+累计收益率%_s'],
            [('2026-04-01+累计收益率%_s', '2026-05-01+累计收益率%_s', '2026-06-01+累计收益率%_s', '2026-07-01+累计收益率%_s',),'2026-08-01+累计收益率%_s'],
            [('2026-05-01+累计收益率%_s', '2026-06-01+累计收益率%_s', '2026-07-01+累计收益率%_s', '2026-08-01+累计收益率%_s',),'2026-09-01+累计收益率%_s'],
            [('2026-06-01+累计收益率%_s', '2026-07-01+累计收益率%_s', '2026-08-01+累计收益率%_s', '2026-09-01+累计收益率%_s',),'2026-10-01+累计收益率%_s']]
sum_list_longshort = [[('2026-01-01+累计收益率%_ls', '2026-02-01+累计收益率%_ls', '2026-03-01+累计收益率%_ls', '2026-04-01+累计收益率%_ls',),'2026-05-01+累计收益率%_ls'],
            [('2026-02-01+累计收益率%_ls', '2026-03-01+累计收益率%_ls', '2026-04-01+累计收益率%_ls', '2026-05-01+累计收益率%_ls',),'2026-06-01+累计收益率%_ls'],
            [('2026-03-01+累计收益率%_ls', '2026-04-01+累计收益率%_ls', '2026-05-01+累计收益率%_ls', '2026-06-01+累计收益率%_ls',),'2026-07-01+累计收益率%_ls'],
            [('2026-04-01+累计收益率%_ls', '2026-05-01+累计收益率%_ls', '2026-06-01+累计收益率%_ls', '2026-07-01+累计收益率%_ls',),'2026-08-01+累计收益率%_ls'],
            [('2026-05-01+累计收益率%_ls', '2026-06-01+累计收益率%_ls', '2026-07-01+累计收益率%_ls', '2026-08-01+累计收益率%_ls',),'2026-09-01+累计收益率%_ls'],
            [('2026-06-01+累计收益率%_ls', '2026-07-01+累计收益率%_ls', '2026-08-01+累计收益率%_ls', '2026-09-01+累计收益率%_ls',),'2026-10-01+累计收益率%_ls']]


# ========== 分5组求平均 ==========
def group_mean_by_sum(df, sum_list, prefix, n_groups=5):
    """
    对每个预测列：
      1) 用前4个月累计收益之和(_sum)作为分组依据
      2) 升序 rank 后 qcut 成 n_groups 组
      3) 组内对预测列(resco)求均值
    返回：index=group(1..n)，columns=各预测列(去掉'+累计收益率%')
    """
    out = {}
    out2 = {}
    for sumcol, resco in sum_list:
        sum_name = resco + "_sum"
        if sum_name not in df.columns:
            df[sum_name] = df[list(sumcol)].apply(lambda x: x.sum(), axis=1)
        con = df[sum_name] > df[sum_name].quantile(0.9)
        # con &= df[sum_name] < df[sum_name].quantile(0.9995)
        _dfl = df[con]
        # _dfl = df[df[sum_name] > 0.5]

        rank = _dfl[sum_name].rank(method="first")
        grp = pd.qcut(rank, q=n_groups, labels=False, duplicates="drop") + 1


        means = _dfl.groupby(grp)[sum_name].mean()
        out[resco.replace("+累计收益率%", "_sum")] = means
        means = _dfl.groupby(grp)[resco].mean()
        out2[resco.replace("+累计收益率%", "_res")] = means

    res = pd.DataFrame(out)
    res['mean'] = res.mean(axis=1)
    res2 = pd.DataFrame(out2)
    res2['sum'] = res2.sum(axis=1)

    res.index.name = f"group_{prefix}"
    res2.index.name = f"group_{prefix}"
    return res,res2

g_long, g_long2 = group_mean_by_sum(df, sum_list_long,      "long")
g_short, g_short2 = group_mean_by_sum(df, sum_list_short,     "short")
g_ls, g_ls2 = group_mean_by_sum(df, sum_list_longshort, "longshort")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

print("\n===== LONG 分5组求平均 =====")
print(g_long)
print(g_long2)
print(g_long2.apply(lambda x: x.rank(method="first")))

print("\n===== SHORT 分5组求平均 =====")
print(g_short)
print(g_short2)
print(g_short2.apply(lambda x: x.rank(method="first")))

print("\n===== LONG+SHORT 分5组求平均 =====")
print(g_ls)
print(g_ls2)
print(g_ls2.apply(lambda x: x.rank(method="first")))


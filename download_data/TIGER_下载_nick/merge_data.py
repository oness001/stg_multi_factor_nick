import numpy as np
import pandas as pd
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)


hl_aim = "1H"
hl_aim = "4H"
hl_aim = "15T"
is_use_hl_name = "uc" #如果是空字符串，则不使用汇率
symbol_name = f'AGSI{is_use_hl_name}main'
A_leg = "D:\贵金属_data\comex_1min\comex_SImain_1min.csv"
B_leg = "D:\stg_multi_factor_nick\download_data\SHFE_ag_1min.csv"

# symbol_name = f'AUGC{is_use_hl_name}main'
# A_leg = "D:\贵金属_data\comex_1min\comex_GCmain_1min.csv"
# B_leg = "D:\stg_multi_factor_nick\download_data\SHFE_au_1min.csv"



b_inv = "15min"

s_path = rf"D:\贵金属_data\merge_1min\{symbol_name}_1min_{hl_aim}.csv"
b_path = rf"D:\贵金属_data\merge_1min\{symbol_name}_{b_inv}_{hl_aim}.csv"
dfhl = pd.read_csv(rf"D:\stg_multi_factor_nick\download_data\ib_get_data\USDCNH_15m_UTC.csv")
print(dfhl.tail())


dfhl['candle_begin_time'] = pd.to_datetime(dfhl['date'],utc=True)
dfhl = dfhl.drop_duplicates(subset='candle_begin_time', keep='last')
dfhl = dfhl.sort_values('candle_begin_time')

dfhl = dfhl.resample(hl_aim, on="candle_begin_time").agg({
    'open':'first',
    'high':'max',
    'low':'min',
    'close':'last',
    'volume':'sum',
}).reset_index(drop=False)
dfhl['close_uc'] =  dfhl.pop('open')
dfhl['close_uc'] = dfhl['close_uc'].ffill()
dfhl.dropna(subset=["close_uc"],inplace=True)


dfm = pd.read_csv(A_leg)
dfm['candle_begin_time'] = pd.to_datetime(dfm['candle_begin_time'],utc=True)
dfm = dfm.drop_duplicates(subset='candle_begin_time', keep='last')
dfm = dfm.sort_values(by=['candle_begin_time'], ascending=True)
print(dfm.tail())


dfs = pd.read_csv(B_leg)
# dfs['candle_begin_time'] = pd.to_datetime(dfs['candle_begin_time'],utc=True)
dfs['candle_end_time'] = pd.to_datetime(dfs['datetime_nano']/1000000,unit='ms',utc=True)
dfs['candle_begin_time'] = pd.to_datetime(dfs['datetime_nano']/1000000,unit='ms',utc=True)-pd.Timedelta('1min')
dfs = dfs.drop_duplicates(subset='candle_begin_time', keep='last')
dfs = dfs.sort_values(by=['candle_begin_time'], ascending=True)
close_hms = ['02:14','03:29', '06:59', '18:29']
hm = dfs['candle_begin_time'].dt.strftime('%H:%M')
dfs = dfs[~hm.isin(close_hms)].copy()

# dfs.loc[hm.isin(close_hms), ['open','high','low','close','volume']] = np.nan
# dfs = dfs.dropna()
# print(dfs[hm.isin(close_hms)])
# exit()
# dfs = dfs.ffill()
print(dfs.tail())

df = pd.merge( dfs,dfm, on=['candle_begin_time'],how='left',suffixes=["_s",'_m'])

if is_use_hl_name:
    df2 = pd.merge(df, dfhl[['candle_begin_time','close_uc']], on=['candle_begin_time'], how='left')
    df = df2.ffill()
else:
    df = df.ffill()
    df['close_uc'] = 1


df = df.dropna()

if symbol_name.startswith("AG"):
    if is_use_hl_name:

        df['close'] = df['close_s'] - (df['close_uc']*df['close_m']*1000* 1.13/31.10347) #
        df['open'] = df['open_s'] - (df['close_uc'].shift()*df['open_m']*1000* 1.13/31.10347) #
        df = df.round(1)
    else:
        df['close'] = df['close_s'] / (df['close_uc']*df['close_m']*1000* 1.13/31.10347) #
        df['open'] = df['open_s'] / (df['close_uc'].shift()*df['open_m']*1000* 1.13/31.10347) #

        df = df.round(5)

elif symbol_name.startswith("AU"):
    if is_use_hl_name:

        df['close'] = df['close_s'] - (df['close_uc']*df['close_m']/31.10347)
        scale = df['close_uc'].shift() * df['open_m'] / 31.10347
        df['open'] = df['open_s'] - scale
        df = df.round(3)

    else:
        df['open'] = df['open_s'] / (df['close_uc'].shift()*df['open_m']/31.10347)
        df['close'] = df['close_s'] / (df['close_uc'].shift()*df['close_m']/31.10347)
        df = df.round(5)

# df['open'] = df['close'].shift()
df['high'] = df[['close','open']].max(axis=1)
df['low'] = df[['close','open']].min(axis=1)
df['volume'] = df[['volume_m','volume_s']].min(axis=1)

close_hms = ['02:14','03:29', '06:59', '18:29']
hm = df['candle_begin_time'].dt.strftime('%H:%M')
df.loc[hm.isin(close_hms), ['open','high','low','close','volume']] = np.nan
# df = df.ffill()
df = df.dropna()

print(df[hm.isin(close_hms)])
df = df[['candle_begin_time','open','high',"low","close","volume",'close_uc','close_m','close_s']].reset_index(drop=True)
# df['candle_end_time'] = pd.to_datetime(df['candle_begin_time'],utc=True).shift(-1)
df = df.drop_duplicates(subset='candle_begin_time', keep='first')
df = df.dropna()
print(df.tail())
print(s_path)
df.to_csv(s_path)
exit()

# df15 = df.resample(b_inv, on="candle_begin_time").agg({
#     'open':'first',
#     'high':'max',
#     'low':'min',
#     'close':'last',
#     'volume':'sum',
# }).reset_index(drop=False)
# df15.dropna(subset=["close"],inplace=True)
# df15.to_csv(b_path)
# ============================================================
# 收盘前一分钟异常检查（直接接在原脚本后面）
# 北京时间收盘：
#   上午 11:30 -> UTC 03:30 -> 最后一根 begin_time = 03:29
#   下午 15:00 -> UTC 07:00 -> 最后一根 begin_time = 06:59
#   夜盘 02:30 -> UTC 18:30 -> 最后一根 begin_time = 18:29
# ============================================================
close_hms = ['03:29', '06:59', '18:29']

# 1) 沪金单腿统计
dfs_chk = dfs.copy()
dfs_chk['hm']         = dfs_chk['candle_begin_time'].dt.strftime('%H:%M')
dfs_chk['prev_ts']    = dfs_chk['candle_begin_time'].shift(1)
dfs_chk['prev_close'] = dfs_chk['close'].shift(1)
dfs_chk['prev_vol']   = dfs_chk['volume'].shift(1)
dfs_chk['is_cont']    = (dfs_chk['candle_begin_time'] - dfs_chk['prev_ts']) == pd.Timedelta('1min')
dfs_chk['jump']       = dfs_chk['close'] - dfs_chk['prev_close']
dfs_chk['jump_pct']   = dfs_chk['jump'] / dfs_chk['prev_close']
dfs_chk['vol_ratio']  = dfs_chk['volume'] / dfs_chk['prev_vol'].replace(0, np.nan)

last_dfs = dfs_chk[dfs_chk['hm'].isin(close_hms) & dfs_chk['is_cont']].copy()

print("\n--- 1. 沪金单腿：收盘前一分钟 jump_pct / vol_ratio 分布 ---")
print(last_dfs.groupby('hm')[['jump_pct', 'vol_ratio']].describe(percentiles=[.5, .9, .99]))

print("\n--- 2. 沪金单腿：Top 20 绝对跳变 ---")
top_dfs = last_dfs.reindex(last_dfs['jump_pct'].abs().sort_values(ascending=False).index).head(20)
print(top_dfs[['candle_begin_time', 'prev_close', 'close',
               'jump', 'jump_pct', 'volume', 'prev_vol', 'vol_ratio']])

print("\n--- 3. 沪金单腿：收盘前一分钟 |jump_pct| > 0.5% 的日期 ---")
big_dfs = last_dfs[last_dfs['jump_pct'].abs() > 0.005].sort_values('candle_begin_time')
print(f"共 {len(big_dfs)} 条")
print(big_dfs[['candle_begin_time', 'prev_close', 'close',
               'jump', 'jump_pct', 'volume', 'vol_ratio']])

# 2) 合成价差统计
df_chk = df.copy()
df_chk['hm']         = df_chk['candle_begin_time'].dt.strftime('%H:%M')
df_chk['prev_ts']    = df_chk['candle_begin_time'].shift(1)
df_chk['prev_syn']   = df_chk['close'].shift(1)
df_chk['is_cont']    = (df_chk['candle_begin_time'] - df_chk['prev_ts']) == pd.Timedelta('1min')
df_chk['syn_jump']   = df_chk['close'] - df_chk['prev_syn']

last_df = df_chk[df_chk['hm'].isin(close_hms) & df_chk['is_cont']].copy()

print("\n--- 4. 合成价差：Top 20 绝对跳变 ---")
top_syn = last_df.reindex(last_df['syn_jump'].abs().sort_values(ascending=False).index).head(20)
print(top_syn[['candle_begin_time', 'close_s', 'close_m', 'close_uc',
               'close', 'prev_syn', 'syn_jump']])

# 3) 对 Top 5 异常时间点，打印前后 3 根原始沪金 K 线
print("\n--- 5. Top 5 异常点前后 3 根沪金 K 线 ---")
top_ts = top_dfs['candle_begin_time'].head(5).tolist()
for ts in top_ts:
    m = dfs[(dfs['candle_begin_time'] >= ts - pd.Timedelta('2min')) &
            (dfs['candle_begin_time'] <= ts + pd.Timedelta('1min'))]
    print(f"\n>>> {ts}")
    print(m[['candle_begin_time', 'open', 'high', 'low', 'close', 'volume']])
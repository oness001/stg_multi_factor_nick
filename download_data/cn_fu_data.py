import requests
import pandas as pd
# Optional: set display options so full DataFrame isn't truncated when printed
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

from io import StringIO

# 构造请求参数：symbol 为主连合约，period=60 代表分钟线
params = {
    "symbol0": "SHFE_au",  # 沪金主连合约的代码格式
    "symbol": "KQ.m@SHFE.au",  # 沪金主连合约的代码格式
    "period": 60,               # 60 秒，即 1 分钟线
    "start_time": "2026-10-01 00:00:00", # 可根据需要调整起始时间
    "end_time": "2026-12-18 00:00:00"
}
#
url = "https://edb.shinnytech.com/md/kline"
# response = requests.get(url, params=params)
#
# # 检查请求是否成功
# if response.status_code == 200:
#     # 将返回的 CSV 文本直接读入 DataFrame
#     df = pd.read_csv(StringIO(response.text))
#     df['candle_end_time'] = pd.to_datetime(df['datetime_nano']/1000000,unit='ms',utc=True)
#     df['candle_begin_time'] = pd.to_datetime(df['datetime_nano']/1000000,unit='ms',utc=True).shift(1)
#     print(df.head())
#     print(df.describe())
#     df.to_csv(f"{params.get("symbol0")}_{params.get('period')}s2.csv", index=False) # 可以保存到本地
# else:
#     print(f"请求失败，状态码: {response.status_code}")
#     print(response.text[:500]) # 打印部分错误信息以供排查
#
#
# exit()

import requests
import pandas as pd
from io import StringIO

def fetch_edb_kline(symbol, period=60, start="2026-10-01 09:00:00", end="2026-12-19 15:00:00"):
    url = "https://edb.shinnytech.com/md/kline"
    params = {
        "symbol": symbol,
        "period": period,
        "start_time": start,
        "end_time": end,
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    df["date"] = pd.to_datetime(df["datetime_nano"])
    df['candle_begin_time'] = pd.to_datetime(df['date'], utc=True)

    return df[['candle_begin_time',"close", "volume"]]

# dfm = fetch_edb_kline("SHFE.au2702")
# dfs  = fetch_edb_kline("SHFE.au2704")
# df = pd.merge(dfm, dfs, on=['candle_begin_time'],how='outer',suffixes=['_m',"_s"])
#
# df['close'] = df['close_s']-df['close_m']
# df['open'] = df['close'].shift()
# df['high'] = df['close'].rolling(5).max()
# df['low'] = df['close'].rolling(5).min()
# df['volume'] = df[['volume_m','volume_s']].min(axis=1)
# df['candle_end_time'] = df['candle_begin_time'].copy()
# df['candle_begin_time'] = df['candle_begin_time'].shift()
#
# df = df.dropna()
# df = df.round(6)
# df[['candle_begin_time','open','high',"low","close","volume"]].to_csv("D:\贵金属_data\comex_1min\AU_270204_1min_bs.csv")


from tqsdk import TqApi, TqAuth
from datetime import date, datetime
api = TqApi(auth=TqAuth("18682281787", "Yw7R3y4DZJjZtGA."))
# #
# #
# dfm = api.get_kline_serial("KQ.m@SHFE.ag", 60*7, data_length=10000)
# dfm["candle_begin_time"] = pd.to_datetime(dfm["datetime"], unit="ns",utc=True)
# dfm["datetime_nano"] = dfm["datetime"].astype(int)
# dfm = dfm[dfm['candle_begin_time'] <=pd.to_datetime('2026-11-24 18:30:00',utc=True)]
# dfm = dfm[dfm['candle_begin_time'] >=pd.to_datetime('2026-11-13 18:15:00',utc=True)]
# dfm['candle_end_time'] = pd.to_datetime(dfm['datetime_nano']/1000000,unit='ms',utc=True)
# dfm['candle_begin_time'] = pd.to_datetime(dfm['datetime_nano']/1000000,unit='ms',utc=True).shift(1)
# print(dfm.head())
# print(dfm.tail())

dfm = pd.read_csv("D:\stg_multi_factor_nick\download_data\SHFE_ag_1min.csv")
dfm["candle_begin_time"] = pd.to_datetime(dfm["candle_begin_time"],utc=True)
dfm.drop_duplicates(subset=["candle_begin_time"],keep='first', inplace=True)
dfm.sort_values(by=["candle_begin_time"], inplace=True)
#
dfm[["datetime_nano","open","high","low","close","volume","open_oi","close_oi","candle_end_time","candle_begin_time"]].to_csv("D:\stg_multi_factor_nick\download_data\SHFE_ag_1min.csv",mode='w', index=False,header = 1)
api.close()
exit()



print(dfm.head())
print(dfm.tail())
exit()
# 示例：获取日线数据（86400秒）
# dfm = api.get_kline_data_series(
#     symbol="KQ.m@SHFE.au",  # 上海黄金主连（如非 TqSdk，可按平台规则改为 AU0 / SHFE.au）
#     duration_seconds=60,  # K线周期：86400=日线, 3600=1小时, 300=5分钟, 60=1分钟
#     start_dt=date(2026, 11, 1),  # 开始日期
#     end_dt=date(2026, 11, 20),  # 结束日期
#     adj_type=None,  # 复权方式：None=不复权, "F"=前复权, "B"=后复权
# )
# dfm = api.get_kline_serial("SHFE.ag2702", 60, data_length=10000)
# dfs = api.get_kline_serial("SHFE.ag2704", 60, data_length=10000)
# ─── 把 datetime(纳秒) 转成可读时间，并重命名为 candle_begin_time ───
# dfm["candle_begin_time"] = pd.to_datetime(dfm["datetime"], unit="ns")
# dfs["candle_begin_time"] = pd.to_datetime(dfs["datetime"], unit="ns")

# df = pd.merge(dfm, dfs, on=['candle_begin_time'],how='outer',suffixes=['_m',"_s"])
#
# df['close'] = df['close_s']-df['close_m']
# df['open'] = df['close'].shift()
# df['high'] = df['close'].rolling(5).max()
# df['low'] = df['close'].rolling(5).min()
# df['volume'] = df[['volume_m','volume_s']].min(axis=1)
# df['candle_end_time'] = df['candle_begin_time'].copy()
# df['candle_begin_time'] = df['candle_begin_time'].shift()
#
# df = df.dropna()

# df = df.round(6)
dfm = dfm[dfm['candle_begin_time'] <pd.to_datetime('2026-11-24 18:30:00',utc=True)]
dfm = dfm[dfm['candle_begin_time'] >pd.to_datetime('2026-11-13 18:15:00',utc=True)]
dfm['candle_end_time'] = pd.to_datetime(dfm['datetime_nano']/1000000,unit='ms',utc=True)
dfm['candle_begin_time'] = pd.to_datetime(dfm['datetime_nano']/1000000,unit='ms',utc=True).shift(1)
dfm[["datetime_nano","open","high","low","close","volume","open_oi","close_oi","candle_end_time","candle_begin_time"]].to_csv("D:\stg_multi_factor_nick\download_data\SHFE_au_1min.csv",mode='a', header = False)

api.close()

print(dfm.head())
print(dfm.tail())
exit()
# #
# # # 获取沪金主连最近 200 个交易日的主力合约映射
# conts = api.query_his_cont_quotes(symbol=["KQ.m@SHFE.au"], n=200)
# print(conts)
# # all_futures = api.query_quotes(ins_class="FUTURE", expired=False)
# # print(f"未下市期货合约总数: {len(all_futures)}")
# # print(f"未下市期货合约总数: {all_futures}")
# # 示例3：获取所有交易所的主连合约（CONT）
# all_cont = api.query_quotes(ins_class="CONT")
# print(f"主连合约总数: {len(all_cont)}{all_cont}")
# 将 USER.xxx 替换为终端创建组合后实际分配到的 symbol
ks = api.get_kline_serial("SHFE.SP au2702&au2704", duration_seconds=60)


print(ks)
api.close()

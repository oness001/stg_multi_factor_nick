import time

import requests
import pandas as pd

# Optional: set display options so full DataFrame isn't truncated when printed
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

import requests
import pandas as pd
from io import StringIO


# def fetch_edb_kline(symbol, period=60, start="2026-01-01 09:00:00", end="2026-12-19 15:00:00"):
def fetch_edb_kline(params):
    url = "https://edb.shinnytech.com/md/kline"
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))

    df["candle_begin_time"] = pd.to_datetime(df["datetime_nano"] / 1000000, unit='ms', utc=True)
    df["candle_end_time"] = pd.to_datetime(df["candle_begin_time"], utc=True) + pd.Timedelta('1min')

    return df


# 构造请求参数：symbol 为主连合约，period=60 代表分钟线
params = {
    "symbol0": "SHFE_au",  # 沪金主连合约的代码格式
    "symbol": "KQ.m@SHFE.au",  # 沪金主连合约的代码格式
    "period": 60,  # 60 秒，即 1 分钟线
    "start_time": "2026-01-01 00:00:00",  # 可根据需要调整起始时间
    "end_time": "2026-12-18 00:00:00"
}
# df = fetch_edb_kline(params)
# df.to_csv(f"{params.get("symbol0")}_{params.get('period')}.csv", index=False) # 可以保存到本地


# dfm = fetch_edb_kline("SHFE.au2702")
# dfs  = fetch_edb_kline("SHFE.au2704")
# df = pd.merge(dfm, dfs, on=['candle_begin_time'],how='outer',suffixes=['_m',"_s"])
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
# ============ 1. 前复权（原始频率上做，以最新合约为基准） ============
def pre_adjust(df):
    """
    前复权：最新合约价格保持真实，历史（旧合约）价格乘因子对齐到最新合约。
    因子 f[t] = prod(r_k for 换月点 k > t)，r_k = new_open / old_close。
    """
    df = df.sort_values('candle_begin_time').reset_index(drop=True)

    # 换月点：main_name 变化且非首行
    is_roll = (df['main_name'] != df['main_name'].shift(1)) & (df.index > 0)

    # s[i] = r（换月点），其他 = 1
    s = pd.Series(1.0, index=df.index)
    for idx in df.index[is_roll]:
        old_close = df.loc[idx - 1, 'close']
        new_open  = df.loc[idx, 'open']
        if pd.isna(old_close) or pd.isna(new_open) or old_close <= 0:
            continue
        s.loc[idx] = new_open / old_close

    # 反向累积乘积 + shift(-1)：
    #   rc[t] = prod(s[k] for k >= t)
    #   f[t]  = rc[t+1] = prod(s[k] for k > t)  -> 换月点本身不乘自己的 r
    rc = s[::-1].cumprod()[::-1]
    factor = rc.shift(-1).fillna(1.0)

    for col in ['open', 'high', 'low', 'close']:
        df[col] = df[col] * factor
    df['adj_factor'] = factor

    return df


from tqsdk import TqApi, TqAuth
from datetime import date, datetime

api = TqApi(auth=TqAuth("18682281787", "Yw7R3y4DZJjZtGA."))
# all_futures = api.query_quotes(ins_class="FUTURE", expired=False)
# all_futures = [i for i in all_futures if "KQD." not in i ]
# print(f"未下市期货合约总数: {len(all_futures)}")
# print(f"未下市期货合约总数: {all_futures}")

FUTURES_CN_NAME_MAP = {
    # ==================== CFFEX (中金所 - 8个) ====================
    'CFFEX.IC': '中证500股指',
    'CFFEX.IF': '沪深300股指',
    'CFFEX.IH': '上证50股指',
    'CFFEX.IM': '中证1000股指',
    'CFFEX.T': '十年期国债',
    'CFFEX.TF': '五年期国债',
    'CFFEX.TL': '三十年期国债',
    'CFFEX.TS': '二年期国债',

    # ==================== CZCE (郑商所 - 27个) ====================
    'CZCE.AP': '苹果',
    'CZCE.CF': '棉花',
    'CZCE.CJ': '红枣',
    'CZCE.CY': '棉纱',
    'CZCE.FG': '玻璃',
    'CZCE.JR': '粳稻',
    'CZCE.MA': '甲醇',
    'CZCE.OI': '菜油',
    'CZCE.PF': '短纤',
    'CZCE.PK': '花生',
    'CZCE.PL': '丙烯',
    'CZCE.PM': '普麦',
    'CZCE.PR': '瓶片',
    'CZCE.PX': '对二甲苯',
    'CZCE.RI': '早籼稻',
    'CZCE.RM': '菜粕',
    'CZCE.RS': '菜籽',
    'CZCE.SA': '纯碱',
    'CZCE.SF': '硅铁',
    'CZCE.SH': '烧碱',
    'CZCE.SM': '锰硅',
    'CZCE.SO': '豆油(注:疑为新/特定代码)',
    'CZCE.SR': '白糖',
    'CZCE.TA': 'PTA',
    'CZCE.UR': '尿素',
    'CZCE.WH': '强麦',
    'CZCE.ZC': '动力煤',

    # ==================== DCE (大商所 - 23个) ====================
    'DCE.a': '豆一',
    'DCE.b': '豆二',
    'DCE.bb': '胶合板',
    'DCE.bz': '纯苯',
    'DCE.c': '玉米',
    'DCE.cs': '玉米淀粉',
    'DCE.eb': '苯乙烯',
    'DCE.eg': '乙二醇',
    'DCE.fb': '纤维板',
    'DCE.i': '铁矿石',
    'DCE.j': '焦炭',
    'DCE.jd': '鸡蛋',
    'DCE.jm': '焦煤',
    'DCE.l': '塑料(LLDPE)',
    'DCE.lg': '原木',
    'DCE.lh': '生猪',
    'DCE.m': '豆粕',
    'DCE.p': '棕榈油',
    'DCE.pg': '液化石油气',
    'DCE.pp': '聚丙烯',
    'DCE.rr': '粳米',
    'DCE.v': 'PVC',
    'DCE.y': '豆油',

    # ==================== GFEX (广期所 - 6个) ====================
    'GFEX.lc': '碳酸锂',
    'GFEX.li': '碳酸锂(注:疑为新/特定代码)',
    'GFEX.pd': '钯',
    'GFEX.ps': '多晶硅',
    'GFEX.pt': '铂',
    'GFEX.si': '工业硅',

    # ==================== INE (上期能源 - 5个) ====================
    'INE.bc': '国际铜',
    'INE.ec': '集运指数(欧线)',
    'INE.lu': '低硫燃料油',
    'INE.nr': '20号胶',
    'INE.sc': '原油',

    # ==================== SHFE (上期所 - 21个) ====================
    'SHFE.ad': '铸造铝合金',
    'SHFE.ag': '白银',
    'SHFE.al': '铝',
    'SHFE.ao': '氧化铝',
    'SHFE.au': '黄金',
    'SHFE.br': '丁二烯橡胶',
    'SHFE.bu': '沥青',
    'SHFE.cm': '纸浆/新上市代码(注:需核对)',
    'SHFE.cu': '铜',
    'SHFE.fu': '燃料油',
    'SHFE.hc': '热轧卷板',
    'SHFE.ni': '镍',
    'SHFE.op': '胶版印刷纸',
    'SHFE.pb': '铅',
    'SHFE.rb': '螺纹钢',
    'SHFE.ru': '天然橡胶',
    'SHFE.sn': '锡',
    'SHFE.sp': '纸浆',
    'SHFE.ss': '不锈钢',
    'SHFE.wr': '线材',
    'SHFE.zn': '锌',
}
KQD_CN_NAME_MAP = {
    # ==================== CBOT (美国 - 12个) ====================
    'KQD.m@CBOT.KE': '美KC硬红冬麦',
    'KQD.m@CBOT.MYM': '美微型道琼斯指数',
    'KQD.m@CBOT.YM': '美小型道琼斯指数',
    'KQD.m@CBOT.ZB': '美30年期国债',
    'KQD.m@CBOT.ZC': '美玉米',
    'KQD.m@CBOT.ZF': '美5年期国债',
    'KQD.m@CBOT.ZL': '美豆油',
    'KQD.m@CBOT.ZM': '美豆粕',
    'KQD.m@CBOT.ZN': '美10年期国债',
    'KQD.m@CBOT.ZS': '美大豆',
    'KQD.m@CBOT.ZT': '美2年期国债',
    'KQD.m@CBOT.ZW': '美小麦(软红冬麦)',

    # ==================== CFE (美国 - 1个) ====================
    'KQD.m@CFE.VX': '美VIX恐慌指数',

    # ==================== CME (美国 - 14个) ====================
    'KQD.m@CME.6A': '美澳元期货',
    'KQD.m@CME.6B': '美英镑期货',
    'KQD.m@CME.6C': '美加元期货',
    'KQD.m@CME.6E': '美欧元期货',
    'KQD.m@CME.6J': '美日元期货',
    'KQD.m@CME.6N': '美纽元期货',
    'KQD.m@CME.6S': '美瑞郎期货',
    'KQD.m@CME.ES': '美标普500指数',
    'KQD.m@CME.M2K': '美微型罗素2000',
    'KQD.m@CME.MES': '美微型标普500',
    'KQD.m@CME.MNQ': '美微型纳斯达克100',
    'KQD.m@CME.NIY': '美日元计价日经225',
    'KQD.m@CME.NQ': '美纳斯达克100指数',
    'KQD.m@CME.RTY': '美小型罗素2000',

    # ==================== COMEX (美国 - 5个) ====================
    'KQD.m@COMEX.GC': '美黄金',
    'KQD.m@COMEX.HG': '美铜',
    'KQD.m@COMEX.MGC': '美微型黄金',
    'KQD.m@COMEX.SI': '美白银',
    'KQD.m@COMEX.SIL': '美微型白银',

    # ==================== EUREX (欧洲 - 6个) ====================
    'KQD.m@EUREX.FDAX': '欧德国DAX指数',
    'KQD.m@EUREX.FDXM': '欧小型德国DAX',
    'KQD.m@EUREX.FESX': '欧斯托克50指数',
    'KQD.m@EUREX.FGBL': '欧德国10年期国债',
    'KQD.m@EUREX.FGBM': '欧德国5年期国债',
    'KQD.m@EUREX.FGBS': '欧德国2年期国债',

    # ==================== HKFE (香港 - 7个) ====================
    'KQD.m@HKFE.CUS': '港美元兑离岸人民币',
    'KQD.m@HKFE.HHI': '港恒生国企指数',
    'KQD.m@HKFE.HSI': '港恒生指数',
    'KQD.m@HKFE.MCA': '港微型USD/CNH(需核对)',
    'KQD.m@HKFE.MCH': '港小型恒生国企',
    'KQD.m@HKFE.MCS': '港小型美元兑离岸人民币',
    'KQD.m@HKFE.MHI': '港小型恒生指数',

    # ==================== LMEOTC (伦敦/英国 - 6个) ====================
    'KQD.m@LMEOTC.AH': '伦铝',
    'KQD.m@LMEOTC.CA': '伦铜',
    'KQD.m@LMEOTC.NI': '伦镍',
    'KQD.m@LMEOTC.PB': '伦铅',
    'KQD.m@LMEOTC.SN': '伦锡',
    'KQD.m@LMEOTC.ZS': '伦锌',

    # ==================== NYBOT (美国 - 2个) ====================
    'KQD.m@NYBOT.CT': '美棉(2号棉花)',
    'KQD.m@NYBOT.DX': '美美元指数',

    # ==================== NYMEX (美国 - 9个) ====================
    'KQD.m@NYMEX.CL': '美WTI原油',
    'KQD.m@NYMEX.HO': '美取暖油',
    'KQD.m@NYMEX.MCL': '美微型WTI原油',
    'KQD.m@NYMEX.NG': '美天然气',
    'KQD.m@NYMEX.PA': '美钯金',
    'KQD.m@NYMEX.PL': '美铂金',
    'KQD.m@NYMEX.QG': '美小型天然气',
    'KQD.m@NYMEX.QM': '美小型WTI原油',
    'KQD.m@NYMEX.RB': '美RBOB汽油',

    # ==================== SGX (新加坡 - 4个) ====================
    'KQD.m@SGX.CN': '新富时中国A50',
    'KQD.m@SGX.FEF': '新铁矿石(62%Fe)',
    'KQD.m@SGX.TF': '新20号橡胶(TSR20)',
    'KQD.m@SGX.UC': '新美元兑离岸人民币',
}

for s,cn_s in FUTURES_CN_NAME_MAP.items():
    if "DCE" not in s:continue
    params = {
        "symbol0": s,  # 沪金主连合约的代码格式
        "symbol": rf"KQ.m@{s}",  # 沪金主连合约的代码格式
        "period": 60,  # 60 秒，即 1 分钟线
        "start_time": "2026-01-01 00:00:00",  # 可根据需要调整起始时间
        "end_time": "2026-12-19 00:00:00"
    }
    sp = f"{params.get("symbol0").replace('.','_')}_{cn_s}_{params.get('period')}s.csv"
    if 0 :
        if params.get('period')==60:

            df = fetch_edb_kline(params)
            df['symbol'] = s
            df['cn_symbol'] = cn_s

            print(df.head())
            print(df.tail())
            df.to_csv(sp , index=False) # 可以保存到本地
            max_dt = df['candle_begin_time'].max()
            max_ns = df['datetime_nano'].max()
            print(max_dt)
            for ii in [1,2,3,5,7]:
                dfm = api.get_kline_serial(params.get('symbol'), 60 * ii, data_length=10000)
                dfm["candle_begin_time"] = pd.to_datetime(dfm["datetime"], unit="ns", utc=True)
                dfm["datetime_nano"] = dfm["datetime"].astype(int)
                dfm["candle_end_time"] = pd.to_datetime(dfm["candle_begin_time"], utc=True) + pd.Timedelta('1min')
                dfm.drop_duplicates(subset=["candle_begin_time"], keep='first', inplace=True)
                dfm.sort_values(by=["candle_begin_time"], inplace=True)
                dfm['symbol'] = s
                dfm['cn_symbol'] = cn_s
                dfm['main_name'] = pd.NA
                dfm = dfm[dfm['candle_begin_time'] > pd.to_datetime(max_dt, utc=True) - pd.Timedelta('30min')]
                dfm[["symbol", "cn_symbol", "candle_begin_time", "open", "high", "low", "close", "volume", "open_oi", "close_oi", "candle_end_time", "datetime_nano", 'main_name']].to_csv(sp, mode='a',
                                                                                                                                                                                           index=False,
                                                                                                                                                                                           header=0)
                if (dfm["datetime_nano"].min() < max_ns) and ii == 1:
                    print("当前最小值已满足要求")
                    print(dfm["candle_begin_time"].min())
                    print(dfm.head())
                    print(dfm.tail())
                    break
                else:
                    time.sleep(0.5)
                    print(dfm.head())
                    print(dfm.tail())
    if 1*0:
        for ii in [1]:
            data_length = 1000

            dfm = api.get_kline_serial(params.get('symbol'), 60*ii, data_length)
            dfm["candle_begin_time"] = pd.to_datetime(dfm["datetime"], unit="ns",utc=True)
            dfm["datetime_nano"] = dfm["datetime"].astype(int)
            dfm["candle_end_time"] = pd.to_datetime(dfm["candle_begin_time"],utc=True) + pd.Timedelta('1min')
            dfm.drop_duplicates(subset=["candle_begin_time"],keep='first', inplace=True)
            dfm.sort_values(by=["candle_begin_time"], inplace=True)
            dfm['symbol'] = s
            dfm['cn_symbol'] = cn_s
            dfm['main_name'] = pd.NA
            dfm[["symbol","cn_symbol","candle_begin_time", "open", "high", "low", "close", "volume", "open_oi", "close_oi", "candle_end_time","datetime_nano",'main_name' ]].to_csv(sp,mode='a', index=False,header = 0)
            time.sleep(0.5)
            print(dfm.head())
            print(dfm.tail())
    if 1:
        data_name = params.get('symbol')
        df_dt_m = api.query_his_cont_quotes(symbol=[data_name], n=300)
        df_dt_m['candle_begin_time'] = df_dt_m['date'].astype(str) + " 01:00:00+00:00"
        df_dt_m['candle_begin_time2'] = df_dt_m['date'].astype(str) + " 07:00:00+00:00"
        df_dt_m['candle_begin_time'] = pd.to_datetime(df_dt_m['candle_begin_time'], utc=True)
        df_dt_m['candle_begin_time2'] = pd.to_datetime(df_dt_m['candle_begin_time2'], utc=True)
        df_dt_m['main_name'] = df_dt_m[data_name]

    dfm = pd.read_csv(sp)
    dfm["candle_begin_time"] = pd.to_datetime(dfm["datetime_nano"] / 1000000, unit='ms', utc=True)
    dfm["candle_end_time"] = pd.to_datetime(dfm["datetime_nano"] / 1000000, unit='ms', utc=True) + pd.Timedelta('1min')
    dfm.drop_duplicates(subset=["candle_begin_time"], keep='first', inplace=True)
    dfm.sort_values(by=["candle_begin_time"], inplace=True)
    dfm.reset_index(drop=True, inplace=True)  # 注意加上 inplace=True

    # # ==================== 交集匹配与填充 ====================
    # df_map = df_dt_m[['candle_begin_time', 'candle_begin_time2', 'main_name']].sort_values('candle_begin_time')
    #
    # # 1. 每根K线向前找最近的一个 01:00 UTC（北京 09:00）节点
    # dfm = pd.merge_asof(
    #     dfm,
    #     df_map,
    #     on='candle_begin_time',
    #     direction='backward',
    #     suffixes=["_r",""]
    # )
    #
    # # 2. 只保留落在 [09:00, 15:00] 闭区间内的 main_name（其余置为 NaN）
    # mask_day = dfm['candle_begin_time'] <= dfm['candle_begin_time2']
    # dfm.loc[~mask_day, 'main_name'] = pd.NA
    # dfm['main_name'] = dfm['main_name'].bfill()
    # dfm['close_1'] = dfm['close'].shift()
    # dfm.drop(columns=['candle_begin_time2'], inplace=True)
    # dfm[["symbol","cn_symbol","candle_begin_time", "open", "high", "low", "close", "volume", "open_oi", "close_oi", "candle_end_time","datetime_nano",'main_name' ]].to_csv(sp, mode='w', index=False, header=1)

    print(dfm[dfm['main_name']!= dfm['main_name'].shift(1)].tail())
    # exit()
    print("最终整理后保存到:",sp)
    # continue
    # ============ 2. 先复权，再 resample 成 5min ============
    dfm_adj = pre_adjust(dfm)
    spdfm_adj = f"{params.get('symbol0').replace('.', '_')}_1min.csv"
    # dfm_adj.to_csv(spdfm_adj, mode='w', index=False, header=1)
    inv0 = '15min'
    df5 = dfm_adj.resample(rule=inv0, on='candle_begin_time', label='left').agg({
        'symbol': 'first',
        'cn_symbol': 'first',
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum',
        'open_oi': 'first',
        'close_oi': 'last',
        'main_name': 'first',
    }).reset_index(drop=False)

    df5 = df5[df5['open'].notna()].copy()
    sp5 = f"{params.get('symbol0').replace('.', '_')}_{inv0}.csv"
    df5.to_csv(sp5, mode='w', index=False, header=1)
    #
    # inv0 = '5min'
    # df5 = dfm.resample(rule=inv0, on='candle_begin_time',label='left').agg ( {
    #                                                                 'symbol':    'first',
    #                                                                 'cn_symbol': 'first',
    #                                                                 'open':      'first',
    #                                                                 'high':      'max',
    #                                                                 'low':       'min',
    #                                                                 'close':     'last',
    #                                                                 'volume':    'sum',
    #                                                                 'open_oi':   'first',
    #                                                                 'close_oi':  'last',
    #                                                                 'main_name': 'first',
    #                                                             })   .reset_index(drop=False)
    # df5 = df5[df5['open'].notna()].copy()
    # sp5 = f"{params.get("symbol0").replace('.','_')}_{inv0}.csv"
    #
    # df5.to_csv(sp5, mode='w', index=False, header=1)

    print(df5.head())
    print(df5.tail())
api.close()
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
dfm = dfm[dfm['candle_begin_time'] < pd.to_datetime('2026-11-24 18:30:00', utc=True)]
dfm = dfm[dfm['candle_begin_time'] > pd.to_datetime('2026-11-13 18:15:00', utc=True)]
dfm['candle_end_time'] = pd.to_datetime(dfm['datetime_nano'] / 1000000, unit='ms', utc=True)
dfm['candle_begin_time'] = pd.to_datetime(dfm['datetime_nano'] / 1000000, unit='ms', utc=True).shift(1)
dfm[["datetime_nano", "open", "high", "low", "close", "volume", "open_oi", "close_oi", "candle_end_time", "candle_begin_time"]].to_csv("D:\stg_multi_factor_nick\download_data\SHFE_au_1min.csv",
                                                                                                                                       mode='a', header=False)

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

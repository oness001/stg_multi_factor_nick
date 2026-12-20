
import numpy as np
import pandas as pd
import  os
import warnings
from loguru import logger
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 9999)

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
if True == 11:
    dir_p = rf"D:\贵金属_data\xagusd-1min_spot"
    dir_p = rf'D:\贵金属_data\comex_SI'
    dir_p = rf'D:\贵金属_data\comex_GC'
    dir_p = rf"D:\贵金属_data\xag2023-2025"
    dir_p = rf"D:\贵金属_data\xau2023-2025"
    dir_p = rf'D:\贵金属_data\comex_HG'

    for dir_p in [rf"D:\贵金属_data\xau2023-2025"]:  # ,rf'D:\贵金属_data\comex_GC',rf'D:\贵金属_data\comex_SI'rf"D:\贵金属_data\xau2023-2025",rf"D:\贵金属_data\xag2023-2025"
        dfall = pd.DataFrame()

        for a, b, c in os.walk(dir_p):
            for pp in c:
                print(pp)
                # continue
                pth = os.path.join(a, pp)
                df = pd.read_csv(pth, encoding='gbk')
                df["candle_begin_time"] = pd.to_datetime(df['date'], utc=True)
                df['candle_begin_time'] = df['candle_begin_time'].dt.tz_convert(None)
                df['is_00'] = (df['candle_begin_time'].dt.hour == 0) & (df['candle_begin_time'].dt.minute == 0)
                df["sum_vol"] = df['volume'].rolling(60 * 12).sum()
                df = df[df['is_00']]
                # print(df[df['is_00']])
                # continue

                df = df.reset_index(drop=True)
                df = df.sort_values(by='candle_begin_time')
                df_0 = df[['candle_begin_time', 'open', 'high', 'low', 'close', 'volume', 'sum_vol']].reset_index(
                    drop=True).copy()
                df_0[pp[:-4]] = df_0["sum_vol"]
                if dfall.empty:
                    dfall = df_0[['candle_begin_time', pp[:-4]]]
                    continue
                # dfall = pd.concat([dfall, df_0], axis=0)
                dfall = pd.merge(dfall, df_0[['candle_begin_time', pp[:-4]]], on='candle_begin_time', how='outer')
                dfall.set_index('candle_begin_time', inplace=True)
                # print(dfall)
                # exit()

        dfall['_main_name'] = dfall.idxmax(skipna=1, axis=1).bfill()
        dfall.loc[dfall['_main_name'] != dfall['_main_name'].shift(), 'main_name'] = dfall['_main_name']
        dfall['main_name'] = dfall['_main_name'].ffill().bfill()
        dfall = dfall.reset_index(drop=False)
        df_cahnge = dfall[dfall['main_name'] != dfall['main_name'].shift()][['candle_begin_time', 'main_name']]
        print(df_cahnge)
# 生成数据（现货）
if True == 1:
    dir_p = rf"D:\贵金属_data\xagusd-1min_spot"
    dir_p = rf'D:\贵金属_data\comex_SI'
    dir_p = rf'D:\贵金属_data\comex_GC'
    dir_p = rf"D:\贵金属_data\xag2023-2025"
    dir_p = rf'D:\贵金属_data\comex_HG'
    dir_p = rf"D:\贵金属_data\xau2023-2025"

def handle_df_from_dir(dir_p_list = [rf"D:\贵金属_data\xau2023-2025"]):

    for dir_p in dir_p_list:
        dfall = pd.DataFrame()

        for a, b, c in os.walk(dir_p):
            for pp in c:
                print(pp)
                # continue
                pth = os.path.join(a, pp)
                df = pd.read_csv(pth, encoding='gbk')
                df["candle_begin_time"] = pd.to_datetime(df['date'], utc=True)
                df['candle_begin_time'] = df['candle_begin_time'].dt.tz_convert(None)
                df['is_00'] = (df['candle_begin_time'] .dt.hour==0)&(df['candle_begin_time'] .dt.minute==0)
                # df = df[df['is_00']]
                # print(df[df['is_00']])
                # continue
                df = df.reset_index(drop=True)
                df = df.sort_values(by='candle_begin_time')
                df_0 = df[['candle_begin_time', 'open', 'high', 'low', 'close', 'volume']].reset_index(drop=True).copy()
                dfall = pd.concat([dfall, df_0], axis=0)
                dfall = dfall.sort_values(by='candle_begin_time')
                dfall = dfall.drop_duplicates(subset=['candle_begin_time'], keep='first')
                dfall = dfall.reset_index(drop=True)
                dfall = dfall.sort_values(by='candle_begin_time')
                print(dfall.head())
                print(dfall.tail())

        if not dfall.empty:
            dfall = dfall.sort_values(by='candle_begin_time')
            dfall = dfall.drop_duplicates(subset=['candle_begin_time'], keep='first')
            dfall = dfall.reset_index(drop=True)
            dfall = dfall.sort_values(by='candle_begin_time')
            print(dfall.head())
            print(dfall.tail())
            dfall.to_csv(rf"{dir_p}_1min.csv", index=False, mode='w', encoding='utf8')

        dfall = pd.read_csv(rf"{dir_p}_1min.csv", encoding='utf8')
        dfall['candle_begin_time'] = pd.to_datetime(dfall['candle_begin_time'], utc=True)
        dfall = dfall.sort_values(by='candle_begin_time')

        for rule0 in ['30min', '15min', '5min']:
            dfall0 = dfall.copy()

            dfall00 = dfall0.resample(on="candle_begin_time" ,rule=rule0 ,label='left' ,closed='left').agg({
                                    'open': 'first',
                                    'high': 'max',
                                    'low': 'min',
                                    'close': 'last',
                                    'volume': 'sum',

                                }).reset_index()
            dfall00 = dfall00.dropna(subset=['open'])
            dfall00.to_csv(rf"{dir_p}_{rule0}.csv", index=False,encoding='utf8', mode='w')

            print(dfall00.head())
            print(dfall00.tail())
            print(dfall00.keys())
            print(rf"{dir_p}_{rule0}.csv",'done!')

    return print('done!')


handle_df_from_dir([rf"D:\贵金属_data\xau2023-2025"])


# 生成数据(期货）
if True == 11:
    dir_p = rf"D:\贵金属_data\xagusd-1min_spot"
    dir_p = rf'D:\贵金属_data\comex_SI'
    dir_p = rf'D:\贵金属_data\comex_GC'
    dir_p = rf"D:\贵金属_data\xag2023-2025"
    dir_p = rf'D:\贵金属_data\comex_HG'
    dir_p = rf"D:\贵金属_data\xau2023-2025"

    for dir_p in [rf"D:\贵金属_data\xau2023-2025"]:#,rf'D:\贵金属_data\comex_GC',rf'D:\贵金属_data\comex_SI'rf"D:\贵金属_data\xau2023-2025",rf"D:\贵金属_data\xag2023-2025"
        dfall = pd.DataFrame()

        for a, b, c in os.walk(dir_p):
            for pp in c:
                print(pp)
                # continue
                pth = os.path.join(a, pp)
                df = pd.read_csv(pth, encoding='gbk')
                df["candle_begin_time"] = pd.to_datetime(df['date'], utc=True)
                df['candle_begin_time'] = df['candle_begin_time'].dt.tz_convert(None)
                df['is_00'] = (df['candle_begin_time'] .dt.hour==0)&(df['candle_begin_time'] .dt.minute==0)
                # df = df[df['is_00']]
                # print(df[df['is_00']])
                # continue
                df = df.reset_index(drop=True)
                df = df.sort_values(by='candle_begin_time')
                df_0 = df[['candle_begin_time', 'open', 'high', 'low', 'close', 'volume']].reset_index(drop=True).copy()
                if True == 1:
                    dfall = pd.concat([dfall, df_0], axis=0)
                    dfall = dfall.sort_values(by='candle_begin_time')
                    dfall = dfall.drop_duplicates(subset=['candle_begin_time'], keep='first')
                    dfall = dfall.reset_index(drop=True)
                    dfall = dfall.sort_values(by='candle_begin_time')
                    print(dfall.head())
                    print(dfall.tail())
                    continue
                df_0['name'] = pp[:-4]
                df_0 = pd.merge(df_0,df_cahnge,on='candle_begin_time', how='left')
                df_0['main_name'] = df_0['main_name'].ffill()
                df_0 = df_0[df_0['main_name']==df_0['name']].copy()
                df_0 = df_0.reset_index(drop=True)
                df_0 = df_0.sort_values(by='candle_begin_time')
                df_0.loc[df_0['candle_begin_time'] == df_0.iloc[-1]['candle_begin_time'], 'end_time'] = df_0['candle_begin_time']
                dfall = pd.concat([dfall, df_0], axis=0)
                dfall = dfall.drop_duplicates(subset=['candle_begin_time'], keep='first')
                print(dfall.head())
                print(dfall.tail())

        if not dfall.empty:
            dfall = dfall.sort_values(by='candle_begin_time')
            dfall = dfall.drop_duplicates(subset=['candle_begin_time'], keep='first')
            dfall = dfall.reset_index(drop=True)
            dfall = dfall.sort_values(by='candle_begin_time')
            dfall.loc[~dfall['end_time'].isna(), '复权值'] = dfall['open'].shift(-1) / dfall['close']

            dfall['复权值'] = dfall['复权值'].fillna(1).astype(float)
            reverse_cumprod = dfall['复权值'].iloc[::-1].cumprod()
            dfall['前复权系数'] = reverse_cumprod.iloc[::-1]
            for cc in ['open', 'high', 'low', 'close']:
                dfall[cc] = dfall[cc].astype(float)
                dfall[cc] = (dfall[cc]* dfall['前复权系数'])
            dfall = dfall.dropna(subset=['open'])
            print(dfall.head())
            print(dfall.tail())
            dfall.to_csv(rf"{dir_p}_1min.csv", index=False, mode='w', encoding='utf8')

        dfall = pd.read_csv(rf"{dir_p}_1min.csv", encoding='utf8')
        dfall['candle_begin_time'] = pd.to_datetime(dfall['candle_begin_time'], utc=True)
        dfall = dfall.sort_values(by='candle_begin_time')

        for rule0 in ['30min', '15min', '5min']:
            dfall0 = dfall.copy()

            dfall00 = dfall0.resample(on="candle_begin_time" ,rule=rule0 ,label='left' ,closed='left').agg({
                                    'open': 'first',
                                    'high': 'max',
                                    'low': 'min',
                                    'close': 'last',
                                    'volume': 'sum',
                                    'end_time' :'first',
                                    '前复权系数' :'last'
                                }).reset_index()
            dfall00 = dfall00.dropna(subset=['open'])
            dfall00.to_csv(rf"{dir_p}_{rule0}.csv", index=False,encoding='utf8', mode='w')

            print(dfall00.head())
            print(dfall00.tail())
            print(dfall00.keys())

    exit()


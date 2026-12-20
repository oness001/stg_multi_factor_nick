import asyncio
import os
import time
import traceback
from datetime import timedelta

import pandas as pd
from ib_async import IB, Contract, ContractDetails
import nest_asyncio

# 解决事件循环冲突
nest_asyncio.apply()


def handle_df_from_dir(dir_p_list=[rf"D:\贵金属_data\xau2023-2025"]):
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
                df['is_00'] = (df['candle_begin_time'].dt.hour == 0) & (df['candle_begin_time'].dt.minute == 0)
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

            dfall00 = dfall0.resample(on="candle_begin_time", rule=rule0, label='left', closed='left').agg({
                'open': 'first',
                'high': 'max',
                'low': 'min',
                'close': 'last',
                'volume': 'sum',

            }).reset_index()
            dfall00 = dfall00.dropna(subset=['open'])
            dfall00.to_csv(rf"{dir_p}_{rule0}.csv", index=False, encoding='utf8', mode='w')

            print(dfall00.head())
            print(dfall00.tail())
            print(dfall00.keys())
            print(rf"{dir_p}_{rule0}.csv", 'done!')

    return print('done!')


def get_his_kline(ibh, contract, sub_cfg={}):


    if contract.exchange in ['IDEALPRO', 'SMART']:
        whatToShow = 'MIDPOINT'
    else:
        whatToShow = 'TRADES'


    endDateTime = sub_cfg.pop('endDateTime', '')
    startDateTime = sub_cfg.pop('startDateTime', '')
    keepUpToDate = sub_cfg.pop('keepUpToDate', False)
    all_bars = []
    while True:
        bars = ibh.reqHistoricalData(contract, **sub_cfg,
                                         whatToShow=whatToShow,
                                         formatDate=2,
                                         useRTH=0,
                                         endDateTime=endDateTime,
                                         keepUpToDate=keepUpToDate)  # 获取历史数据
        time.sleep(0.2)
        all_bars.extend(bars)
        endDateTime = bars[0].date
        print(bars[0].date, bars[-1].date, len(bars), len(all_bars), bars[0])
        if endDateTime <= startDateTime:
            break

    df = pd.DataFrame(all_bars)
    df['date'] = pd.to_datetime(df['date'])
    df['北京时间'] = df['date'] + timedelta(hours=8)
    df = df.sort_values('date')
    df = df.reset_index(drop=True)

    return df



def get_kline_his_data(ibh,sub_info):
    c_name = sub_info.pop("contract_info")
    save_path = sub_info.pop("save_path")
    c0 = Contract(**c_name)
    try:
        df = get_his_kline(ibh, c0, sub_cfg=sub_info)
    except Exception as e:
        print(e,traceback.format_exc())
    df.to_csv(save_path, index=False)
    print(save_path,"done")



def main(ib,cfg = {}):



    dir_name =cfg['dir_name']
    os.makedirs(dir_name,exist_ok=True)
    c_name = cfg['c_name']
    st = cfg['st']
    et = cfg['et']

    sub_info = {
        "contract_info": c_name,
        "durationStr": "5 D",
        "barSizeSetting": "1 min",
        "startDateTime": pd.to_datetime(f'{st} 00:00:00', utc=True),
        "endDateTime": pd.to_datetime(f'{et} 00:00:00', utc=True),
        "save_path": fr"{dir_name}\{c_name['symbol']}-{st}-{et}.csv"
    }


    try:
        get_kline_his_data(ib, sub_info)

    except Exception as e:
        print(f"查询失败: {str(e)}")



if __name__ == "__main__":

    st = "20260401"
    et = "20260914"

    ib = IB()
    ib.connect(
        # host='192.168.31.78',
        host='127.0.0.1',
        port=7496,  # 实盘端口，模拟盘用7496
        clientId=4,  # 使用新的clientId避免冲突
        timeout=5
    )
    cfg1 = dict(
        c_name={
            "symbol": "XAGUSD",
            "conId": "77124483",
            "secType": "CMDTY",
            "exchange": "SMART",
            "currency": "USD"
        },
        st=st,
        et=et,
        dir_name=rf"D:\贵金属_data\xag2023-2025"

    )


    cfg2 = dict(
        c_name = {
                "symbol": "XAUUSD",
                "conId": "69067924",
                "secType": "CMDTY",
                "exchange": "SMART",
                "currency": "USD"
                },
        st = st,
        et = et,
        dir_name=rf"D:\贵金属_data\xau2023-2025",
    )
    for cfg in [cfg1, cfg2]:

        main(ib,cfg)
        handle_df_from_dir([cfg.get('dir_name')])


    if ib.isConnected():
        ib.disconnect()
        print("已断开连接")

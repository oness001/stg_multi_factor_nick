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


def get_his_kline(ibh, contract, sub_cfg={}):


    if contract.exchange == 'IDEALPRO':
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

def main():
    ib = IB()
    ib.connect(
    host='127.0.0.1',
    port=7496,  # 实盘端口，模拟盘用7496
    clientId=2,  # 使用新的clientId避免冲突
    timeout=30
    )
    dir_name = rf"D:\贵金属_data"
    os.makedirs(dir_name,exist_ok=True)
    c_name = {
        "symbol": "GC#C",
        # "lastTradeDateOrContractMonth": "20251229",
        # "conId": "462941489",
        "secType": "FUT",
        "exchange": "COMEX",
        "currency": "USD"
    }    

    sub_info = {
        "contract_info": c_name,
        "durationStr": "5 D",
        "barSizeSetting": "1 min",
        "startDateTime": pd.to_datetime('20260501 00:00:00', utc=True),
        "endDateTime": pd.to_datetime('20260517 00:00:00', utc=True),
        "save_path": fr"{dir_name}\{c_name['symbol']}-{pd.to_datetime('20260501', utc=True).strftime('%Y%m%d')}-{pd.to_datetime('20260517', utc=True).strftime('%Y%m%d')}.csv"
    }

    try:
        get_kline_his_data(ib, sub_info)

    except Exception as e:
        print(f"查询失败: {str(e)}")
    finally:
        if ib.isConnected():
            ib.disconnect()
            print("已断开连接")


if __name__ == "__main__":
    main()

import asyncio
import os
import time
import traceback
from datetime import timedelta

import pandas as pd
from ib_async import IB, Contract, ContractDetails, ContFuture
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
                                         # endDateTime='',
                                         endDateTime=endDateTime,
                                         keepUpToDate=False)  # 获取历史数据
        # print(bars)
        time.sleep(0.2)
        all_bars.extend(bars)
        endDateTime = bars[0].date
        print(bars[0].date,'~~~', bars[-1].date, len(bars))
        if endDateTime <= startDateTime:
            print(endDateTime , startDateTime)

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
    if not isinstance(c_name,Contract ):
        c0 = Contract(**c_name)
    else:
        c0 = c_name

    try:
        df = get_his_kline(ibh, c0, sub_cfg=sub_info)

        df.to_csv(save_path,index=False, mode='a')
        print(df.head())
        print(df.tail())
        df = pd.read_csv(save_path, encoding='gbk')  # 替换为你的文件实际编码（如gbk/gb2312等）
        df = df[df['open'] != "open"]
        df = df[df['date'] != "date"]
        # 再进行日期转换（使用之前确定的格式，如带时区的 %Y-%m-%d %H:%M:%S%z 或 mixed）
        df['date'] = pd.to_datetime(df['date'], format='mixed')  # 或根据实际格式调整
        # 后续去重、排序等逻辑不变
        df.drop_duplicates(subset=['date'], inplace=True)
        df = df.sort_values('date')
        df = df.reset_index(drop=True)
        df.to_csv(save_path,  mode='w',index=False, encoding='gbk')  # 保持编码一致
        print(df.tail())

    except Exception as e:
        print(e,traceback.format_exc())

def main(cfg):

    st = cfg["st"]
    et = cfg["et"]
    c_name = cfg["c_name"]
    # res = get_all_future_contract(ib,symbol=c_name.get('symbol'), exchange=c_name.get('exchange'), secType=c_name.get('secType'), currency=c_name.get('currency'),)
    # print(res)
    # exit()
    sub_info = {
        "contract_info": c_name,
        "durationStr": "3 D",
        # "barSizeSetting": "30 min",
        "barSizeSetting": "1 min",

        # "barSizeSetting": "1 hour",
        "startDateTime": pd.to_datetime(f'{st} 00:00:00', utc=True),
        "endDateTime": pd.to_datetime(f'{et} 00:00:00', utc=True),
        "save_path": cfg["save_path"],
    }

    try:
        get_kline_his_data(ib, sub_info)

    except Exception as e:
        print(f"查询失败: {str(e)}")
    finally:
        pass
        # if ib.isConnected():
        #     ib.disconnect()
        #     print("已断开连接")

def get_all_future_contract(ib, symbol='GC', exchange='COMEX', secType='FUT', currency='USD', ):
    """
    获取指定期货品种的主力合约并订阅行情
    :param symbol: 合约代码（如黄金'GC'）
    :param exchange: 交易所（必须为'NYMEX'，因IB将COMEX归类到NYMEX）
    :return: 主力合约对象
    """
    if secType != 'FUT':
        return

    try:
        _c = Contract(
            secType=secType,
            symbol=symbol,
            exchange=exchange,
            currency=currency,
        )
        # 1. 请求合约详情（需确保self.ib是有效的IB实例）
        contracts = ib.reqContractDetails(_c)

        # 2. 按到期日排序，选择最近的主力合约
        all_contracts = sorted(contracts, key=lambda x: x.contract.lastTradeDateOrContractMonth)
        # hys = pd.DataFrame(all_contracts)
        hys = pd.DataFrame([i.contract for i in all_contracts])
        print(hys.head())

        hys.to_csv(rf'{symbol}_{exchange}_{secType}_{currency}-所有合约.csv', )
        return all_contracts

    except Exception as e:
        print(f"获取合约失败: {e}")
        return None

if __name__ == "__main__":
    if True:
        from ib_async import IB, Future

        # 1. 连接到TWS
        ib = IB()
        ib.connect('127.0.0.1', 7496, clientId=2)

        print("正在获取所有 GC 期货合约...")
        # 2. 请求所有 GC 期货的合约详情
        #    includeExpired 默认为 False，只获取未到期的合约，这正是我们需要的
        contract_details = ib.reqContractDetails(Future(symbol='GC', exchange='COMEX', currency='USD'))

        if not contract_details:
            print("未找到任何有效的 GC 期货合约，请检查数据权限")
        else:
            # 3. 合约筛选逻辑：按到期月份排序，取最近到期的一个作为主力
            #    注意：contract_details 返回的对象列表，每个对象都有 .contract 属性
            valid_contracts = [cd.contract for cd in contract_details if cd.contract.lastTradeDateOrContractMonth]

            # 按到期日 (YYYYMM 格式) 升序排序，最小的即最近到期合约
            valid_contracts.sort(key=lambda x: x.lastTradeDateOrContractMonth)
            front_month_contract = valid_contracts[0]

            print(
                f"成功定位到主力合约: {front_month_contract.symbol}{front_month_contract.lastTradeDateOrContractMonth}")

            # 2. 定义合约 - 使用你的配置
        contract = Future(symbol='GC#C',
                          lastTradeDateOrContractMonth='202612',  # 加这一行
                          exchange='COMEX',
                          currency='USD')
        # 3. 请求历史数据
        bars = ib.reqHistoricalData(
            contract,
            endDateTime='',  # 空字符串表示最新
            durationStr='1 Y',  # 请求2年数据
            barSizeSetting='1 day',  # 日线
            whatToShow='TRADES',  # 成交数据
            useRTH=True,  # 仅交易时段
            formatDate=1
        )

        # 4. 打印结果
        for bar in bars:
            print(bar.date, bar.close)

        ib.disconnect()
        exit()
    st = "20260501"
    et = "20260509"
    cfg = dict(
                st = st,
                et = et,
                c_name={
                        "symbol": "GC#C",
                        "secType": "FUT",
                        "exchange": "COMEX",
                        "currency": "USD"
               },
               save_path =  fr"D:\贵金属_data\comex_GC\GC_c-{st}-{et}.csv"
               )

    ib = IB()
    ib.connect(
        host='127.0.0.1',
        # host='192.168.1.31',
        port=7496,
        clientId=2,
        timeout=5
    )
    main(cfg)

    exit()
    st = "20251123"
    et = "20260209"
    cfg = dict(
                st = st,
                et = et,
                c_name={
                        "symbol": "HG",
                        "secType": "FUT",
                        "conId": "462941465",
                        "exchange": "COMEX",
                        "currency": "USD"
               },
               save_path =  fr"D:\贵金属_data\comex_GC\HG-{st}-{et}.csv"
               )

    # 配置1 - 202403合约
    et = "20240301"
    st = "20231122"
    cfg1 = dict(
        st=st,
        et=et,
        c_name={
            "symbol": "HG",
            "secType": "FUT",
            "conId": "358917039",
            "exchange": "COMEX",
            "currency": "USD"
        },
        save_path=fr"D:\贵金属_data\comex_GC\HG-{st}-{et}.csv"
    )

    # 配置2 - 202405合约
    et = "20240501"
    st = "20240221"
    cfg2 = dict(
        st=st,
        et=et,
        c_name={
            "symbol": "HG",
            "secType": "FUT",
            "conId": "368776098",
            "exchange": "COMEX",
            "currency": "USD"
        },
        save_path=fr"D:\贵金属_data\comex_GC\HG-{st}-{et}.csv"
    )

    # 配置3 - 202407合约
    et = "20240701"
    st = "20240423"
    cfg3 = dict(
        st=st,
        et=et,
        c_name={
            "symbol": "HG",
            "secType": "FUT",
            "conId": "376344622",
            "exchange": "COMEX",
            "currency": "USD"
        },
        save_path=fr"D:\贵金属_data\comex_GC\HG-{st}-{et}.csv"
    )

    # 配置4 - 202409合约
    et = "20240901"
    st = "20240624"
    cfg4 = dict(
        st=st,
        et=et,
        c_name={
            "symbol": "HG",
            "secType": "FUT",
            "conId": "385426885",
            "exchange": "COMEX",
            "currency": "USD"
        },
        save_path=fr"D:\贵金属_data\comex_GC\HG-{st}-{et}.csv"
    )

    # 配置5 - 202412合约
    st = "20240823"
    et = "20241201"
    cfg5 = dict(
        st=st,
        et=et,
        c_name={
            "symbol": "HG",
            "secType": "FUT",
            "conId": "395719510",
            "exchange": "COMEX",
            "currency": "USD"
        },
        save_path=fr"D:\贵金属_data\comex_GC\HG-{st}-{et}.csv"
    )

    # 配置6 - 202503合约
    et = "20250301"
    st = "20241123"
    cfg55 = dict(
        st=st,
        et=et,
        c_name={
            "symbol": "HG",
            "secType": "FUT",
            "conId": "415176795",
            "exchange": "COMEX",
            "currency": "USD"
        },
        save_path=fr"D:\贵金属_data\comex_GC\HG-{st}-{et}.csv"
    )
    # 配置6 - 202505合约
    et = "20250501"
    st = "20250221"
    cfg6 = dict(
        st=st,
        et=et,
        c_name={
            "symbol": "HG",
            "secType": "FUT",
            "conId": "423935510",
            "exchange": "COMEX",
            "currency": "USD"
        },
        save_path=fr"D:\贵金属_data\comex_GC\HG-{st}-{et}.csv"
    )

    # 配置7 - 202507合约
    et = "20250701"
    st = "20250423"
    cfg7 = dict(
        st=st,
        et=et,
        c_name={
            "symbol": "HG",
            "secType": "FUT",
            "conId": "419743906",
            "exchange": "COMEX",
            "currency": "USD"
        },
        save_path=fr"D:\贵金属_data\comex_GC\HG-{st}-{et}.csv"
    )

    # 配置8 - 202509合约
    et = "20250901"
    st = "20250624"
    cfg8 = dict(
        st=st,
        et=et,
        c_name={
            "symbol": "HG",
            "secType": "FUT",
            "conId": "447585333",
            "exchange": "COMEX",
            "currency": "USD"
        },
        save_path=fr"D:\贵金属_data\comex_GC\HG-{st}-{et}.csv"
    )

    # 配置9 - 202512合约
    et = "20251201"
    st = "20250823"
    cfg9 = dict(
        st=st,
        et=et,
        c_name={
            "symbol": "HG",
            "secType": "FUT",
            "conId": "447766922",
            "exchange": "COMEX",
            "currency": "USD"
        },
        save_path=fr"D:\贵金属_data\comex_GC\HG-{st}-{et}.csv"
    )

    # 如果您需要将这些配置放入一个列表中cfg1, cfg2, cfg3, cfg4, ,cfg55, cfg6, cfg7, cfg8, cfg9
    cfg_list = [cfg5]

    ib = IB()
    ib.connect(
        host='127.0.0.1',
        # host='192.168.1.31',
        port=7498,
        clientId=2,
        timeout=30
    )


    for cfg00 in cfg_list[:]:
        print(cfg00)
        main(cfg00)
    # main(s = "SI2512")

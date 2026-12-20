import time, os, sys
import traceback
from collections import deque
from functools import wraps
from sys import exc_info

import numpy as np
import orjson, json
import requests
import talib
from ib_async import *
from datetime import datetime, timedelta, timezone
import pandas as pd
from loguru import logger
import redis
from ib_async import IB, Forex, util, BarData
from cl_cfg0 import *


def _load_config(config_path=rf''):
    # 配置文件路径如下
    with open(config_path, "r", encoding="utf-8") as f:
        return orjson.loads(f.read())

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 9999)

global redis_cli
# # 获取当前脚本的绝对路径，并提取目录路径
from ib_cfg import cfgs, stg_symbol_map

ib_cfg = cfgs
rds_cta_stg_log_name = ib_cfg['rds_cta_stg_log_name']
logger.remove()


if True:

    def cal_sleep_until_next_interval(interval_ms=200, err_slp_ms=15):
        if not interval_ms:
            return err_slp_ms

        now = datetime.now()
        interval_sec = interval_ms / 1000.0

        next_time = now - timedelta(microseconds=now.microsecond % (interval_ms * 1000)) + timedelta(
            seconds=interval_sec)
        tsl = max((next_time - now).total_seconds() - err_slp_ms / 1000, err_slp_ms / 1000)
        return tsl

    def check_target_time(control_seconds = 2,offset_seconds = -0,target_minutes = [i for i in range(0, 60, 1)]):
        # 获取当前UTC时间戳
        utc_timestamp = int(time.time())-offset_seconds
        # 总分钟数（整数，忽略秒和毫秒）
        total_minutes = utc_timestamp // 60
        # 当前分钟数（相对于当前小时：0-59）
        current_minute = int(total_minutes % 60)
        # 当前秒数（包含小数，用于判断是否为整分钟）
        current_second = utc_timestamp % 60

        # 判断：分钟在目标集合中，且秒数接近0（允许1秒内误差，避免毫秒级偏差）
        is_target = (current_minute in target_minutes) and (current_second < control_seconds)

        return is_target

    def check_target_time_pro(control_seconds=2, offset_seconds=-0, target_minutes=[i for i in range(0, 60, 1)], target_hours=[i for i in range(0, 24, 1)],inv='min'):
        # 获取当前UTC时间戳
        utc_timestamp = int(time.time()) - offset_seconds
        # 总分钟数（整数，忽略秒和毫秒）

        total_minutes = utc_timestamp // 60
        # 当前小时数（相对于当前天：0-23）
        current_hour = (utc_timestamp // 3600) % 24  # 总小时数%24 = 当天的小时数（0-23）
        # 当前分钟数（相对于当前小时：0-59）
        current_minute = int(total_minutes % 60)
        # 当前秒数（包含小数，用于判断是否为整分钟）
        current_second = utc_timestamp % 60

        if inv == "min":
            is_target = (current_minute in target_minutes) and (current_second < control_seconds)
            return is_target
        elif inv == "second":
            # 判断：分钟在目标集合中，且秒数接近0（允许1秒内误差，避免毫秒级偏差）
            is_target =  (current_second < control_seconds)
            return is_target

        # 修正inv="hour"分支的返回逻辑
        elif inv == "hour":
            is_target = (current_hour in target_hours) and (current_minute in target_minutes) and (
                        current_second < control_seconds)
            return is_target

    def to_send_redis_message( channel, message):
        global redis_cli

        while True:
            try:
                if not redis_cli.ping():
                    logger.info("Redis 连接失败，尝试重新连接...")
                else:
                    redis_cli.publish(channel, orjson.dumps(message,  option=orjson.OPT_SERIALIZE_NUMPY).decode('utf-8'))
                logger.info(f"已发送消息到--{channel}: {message.get('type')}")
                return
            except Exception as e:
                logger.error(f"发送消息到--{channel} 失败: {e}")
                redis_cli = redis.Redis(**ib_cfg.get("rds_cfg", {}))
                logger.info("Redis 连接失败，尝试重新连接...")
                time.sleep(1)
                continue



    def feishu_info_to_show(send_text="我是信号机器人",):
        global ib_cfg
        feishu_url = ib_cfg.get("feishu_url", "")
        payload_message = {
            "msg_type": "text",
            "content": {
                "text": send_text
            }
        }
        headers = {
            'Content-Type': 'application/json'
        }
        response = requests.request("POST", feishu_url, headers=headers, data=orjson.dumps(payload_message))
        # response.text  = {"StatusCode": 0, "StatusMessage": "success"}
        return response.text


class IBHelper:
    ib: IB
    tickers_log = {}
    deque_maxlen = 200

    def __init__(self, ib_cfg, data_cfg={}):
        self.ib = IB()
        self.tickers_log = {}
        self.tickers = {}
        self.bars = {}
        self.bars_inv ={}
        self.contract_map = {}

        self.ib.connect(**ib_cfg)
        self.ib.reqMarketDataType(1) #* 1 = Live  * 2 = Frozen  * 3 = Delayed  * 4 = Delayed frozen
        self.data_cfg = data_cfg
        logger.info('初始化结束！')
        self.get_all_future_contract(symbol='SI', exchange='COMEX', secType='FUT', currency='USD', )

    def get_all_future_contract(self, symbol='GC', exchange='COMEX', secType='FUT', currency='USD', ):
        """
        获取指定期货品种的主力合约并订阅行情
        :param symbol: 合约代码（如黄金'GC'）
        :param exchange: 交易所（必须为'NYMEX'，因IB将COMEX归类到NYMEX）
        :return: 主力合约对象
        """

        try:
            _c = Contract(
                secType=secType,
                symbol=symbol,
                exchange=exchange,  # 关键修正：COMEX期货在IB中属于NYMEX
                currency=currency,
            )

            # 1. 请求合约详情（需确保self.ib是有效的IB实例）
            contracts = self.ib.reqContractDetails(_c)


            for i in contracts:
                print(i)

            # 2. 按到期日排序，选择最近的主力合约
            all_contracts = sorted(contracts, key=lambda x: x.contract.lastTradeDateOrContractMonth)
            return all_contracts

        except Exception as e:
            print(f"获取合约失败: {e}")
            return None

    def init_data_sub(self):
        for k, symbol_cfg in self.data_cfg.items():
            contract_info = symbol_cfg['contract_info']
            contract = Contract(**contract_info)
            self.contract_map[k] = contract

            if symbol_cfg['ticker_sub']:
                sub_info = symbol_cfg['ticker_sub']
                self.tickers_log[k] = deque(maxlen=sub_info.get("maxsize",self.deque_maxlen))
                self.sub_ticker(contract_info, sub_info)

            if symbol_cfg.get('kline_sub'):
                self.sub_kline_by_invs(contract_info, symbol_cfg['kline_sub'])
            self.ib.sleep(0.1)

    def sub_kline(self, symbol_cfg, sub_cfg=dict( durationStr='2000 S', barSizeSetting='1 secs')):

        symbol = symbol_cfg.get('symbol')
        contract = Contract(**symbol_cfg)

        if contract.exchange in ['IDEALPRO','SMART']:
            whatToShow = 'MIDPOINT'
        else:
            whatToShow = 'TRADES'

        endDateTime = sub_cfg.pop('endDateTime', '')

        self.bars[symbol] = self.ib.reqHistoricalData(contract, **sub_cfg,
                                                      whatToShow=whatToShow,
                                                      formatDate=2,
                                                      useRTH=1,
                                                      endDateTime = '',
                                                      keepUpToDate=True
                                                      )  # 获取历史数据

        logger.info(f'订阅kline 信息:{contract}')

    def sub_kline_by_invs(self, symbol_cfg, sub_cfg={'1min':{}}):
        symbol = symbol_cfg.get('symbol')
        print(symbol)
        print(self.contract_map)
        contract = self.contract_map[symbol]
        if contract.exchange in ['IDEALPRO','SMART']:
            whatToShow = 'MIDPOINT'
        else:
            whatToShow = 'TRADES'

        self.bars_inv[symbol] = {}
        inv_list = [inv0 for inv0, subinfo in sub_cfg.items()]
        for inv0 in inv_list:
            subinfo = sub_cfg[inv0]
            self.bars_inv[symbol][inv0] = self.ib.reqHistoricalData(contract,
                                                                    **subinfo,
                                                                    whatToShow=whatToShow,
                                                                    formatDate=2,
                                                                    useRTH=1,
                                                                    endDateTime = '',
                                                                    keepUpToDate=True
                                                                    )
            logger.debug(f'订阅kline {inv0}-信息:{contract}')

    def sub_ticker(self, symbol_cfg, sub_info):
        symbol = symbol_cfg.get('symbol')
        contract = Contract(**symbol_cfg)
        self.tickers[symbol] = self.ib.reqMktData(contract,'',False,False)
        logger.info(f'ib.reqCurrentTime():\n{self.ib.reqCurrentTime()}')
        logger.info(f'订阅tick信息:\n{self.tickers[symbol]}')
        logger.info(f'---'*10)



    def get_sub_kline(self, symbol):
        bars = self.bars[symbol]
        df = util.df(bars)
        df['datetime'] = pd.to_datetime(df['date']).dt.tz_convert(None)
        df['datetime'] = pd.to_datetime(df['datetime'], utc=True)
        df['ts'] = pd.to_datetime(int(time.time() * 1000), unit='ms', utc=True)

        return df[['datetime', 'ts', 'open', 'high', 'low', 'close', 'volume']]

    def get_sub_ticker(self, symbol):
        ticker = self.tickers[symbol]

        return ticker

    def ib_open_orders(self):
        open_orders = self.ib.openOrders()
        return open_orders

    def ib_close(self):
        self.ib.disconnect()
        logger.info("当前ib连接关闭！")


def get_ib_sub_klines(ibh):
    dfs_inv = {}
    for symbol_name, symbol_cfg in ibh.data_cfg.items():
        dfs_inv[symbol_name] = {}
        tick0 = ibh.tickers[symbol_name]
        bar0 = BarData(date=tick0.time, open=tick0.ask,
                       high=tick0.ask, low=tick0.ask,
                       close=tick0.ask, volume=-1.0,
                       average=-1.0, barCount=-1)
        for inv0 in symbol_cfg.get("kline_sub").keys():
            bars_list = ibh.bars_inv[symbol_name][inv0] + [bar0]
            df = pd.DataFrame(bars_list)
            df['candle_begin_time'] = pd.to_datetime(df['date'])
            df = df.resample(rule=str(inv0).replace('hour', "h"),
                             on='candle_begin_time',
                             closed='left',
                             label='left').agg({
                                                'open': 'first',
                                                'high': 'max',
                                                'low': 'min',
                                                'close': 'last',
                                                'volume': 'sum',
                                            }).reset_index(drop=False)

            df = df[df['candle_begin_time'] < pd.to_datetime(tick0.time)]
            df['北京时间'] = df['candle_begin_time'] + timedelta(hours=8)
            df = df.sort_values('candle_begin_time')
            df = df.reset_index(drop=True)
            logger.info(f"{symbol_name}:数据周期：{inv0}，数量：{df.shape}，cols:{df.keys()}")
            dfs_inv[symbol_name][inv0] = df
    ibh.ib.sleep(0.01)
    return dfs_inv


def trans_time(df, inv, time_col="candle_begin_time"):
    df[time_col] = pd.to_datetime(df[time_col], utc=True)
    df = df.resample(rule=inv, on=time_col, label='left', closed='left').agg(
        {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
        }).reset_index(drop=False)

    df = df.dropna(subset=['open'])
    return df

def get_cls_and_run(data_ib, cl_group):
    '''
        cl_group = {
            # 新增配置（对应提供的参数列表）
            "cl01": {
                "cl_func": cci_tp_long2,  # 策略函数名与策略名称对应
                "cl_params": [160, 45, 60, 4, 3],  # 提取np.int64中的数值
                "cl_data_cfg": ["XAGUSD", "1h"],  # 标的+周期
                "direction": "long"  # 交易方向
            },
            "cl02": {
                "cl_func": cci_tp_long2,
                "cl_params": [140, 50, 80, 4, 2],
                "cl_data_cfg": ["XAGUSD", "15min"],
                "direction": "long"
            },
            "cl03": {
                "cl_func": cci_tp_long2,
                "cl_params": [200, 50, 80, 4, 3],
                "cl_data_cfg": ["XAGUSD", "15min"],
                "direction": "long"
            },
            "cl04": {
                "cl_func": cci_tp_long2,
                "cl_params": [100, 50, 80, 3, 2],
                "cl_data_cfg": ["XAGUSD", "15min"],
                "direction": "long"
            }
        }
    把上面这个参数配置成下面的格式
    :param data_ib:
    :param cl_group:
    :return:
    '''
    global redis_cli
    cl_pos = pd.DataFrame()
    cl_names = []
    cl_group_pos = []

    for cl_name0, cl_cfg0 in cl_group.items():

        cl_func = eval(cl_cfg0.get("cl_name"))
        cl_params = cl_cfg0.get("cl_canshu")
        symbol0 = str(cl_cfg0.get("coin_name")).upper()
        cl_id = cl_cfg0.get("cl_id")
        cl_names.append(cl_id)

        inv0 = cl_cfg0.get("inv0")

        if inv0 in ['2h']:
            inv00 = "1h"
            df = data_ib.get(symbol0).get(inv00)
            df = trans_time(df, inv0, time_col="candle_begin_time")
        else:
            inv00 = inv0
            df = data_ib.get(symbol0).get(inv00)

        df = df.dropna(subset=["open"],axis=0).copy()
        df = cl_func(df, cl_params)

        # exit()
        df['pos'] = df['pos'].ffill().fillna(0)
        df[cl_id] = df['pos']
        cl_cfg0["symbol"] = symbol0
        cl_cfg0["cl_name0"] = cl_name0
        cl_cfg0['pos'] = df['pos'].iloc[-2]
        cl_cfg0["time"] = df['candle_begin_time'].iloc[-2] + timedelta(hours=8)
        cl_cfg0["time_now"] = df['candle_begin_time'].iloc[-1] + timedelta(hours=8)
        cl_cfg0["close"] = df['close'].iloc[-1]

        cl_group_pos.append(cl_cfg0)
    #     if cl_pos.empty:
    #         cl_pos = df[["candle_begin_time", cl_id]]
    #     else:
    #         cl_pos = pd.merge(cl_pos, df[["candle_begin_time", cl_id]], on="candle_begin_time", how="outer")
    #
    # cl_pos = cl_pos.ffill().fillna(0)
    # cl_pos = cl_pos.set_index('candle_begin_time')
    # print(cl_pos)

    pos_cl_df = pd.DataFrame(cl_group_pos)

    pos_cl_df['now_ms'] = int(time.time()*1000)
    pos_cl_df['order_id'] = str(int(time.time()*1000))[-12:]

    pos_cl_df['cl_name'] = pos_cl_df['cl_name0']
    pos_cl_df['ex_size'] = pos_cl_df['pos']
    pos_cl_df['time_now'] = pos_cl_df['time_now'].astype(str)
    pos_cl_df['trade_type'] = 1
    logger.info(fr"{pos_cl_df.to_string()}")

    pos_df = pos_cl_df.groupby('symbol').agg({
        'coin_name': 'first',
        'close': 'mean',
        "cl_id": "count",
        "cl_name": "first",
        "cl_canshu": "first",
        'order_id': "first",
        "pos": "sum",
        'trade_type': 'first',
        "ex_size": "sum",
        "time_now": 'last',
        "now_ms": 'last'
    }).reset_index(drop=False)
    # print(pos_df)
    signal_list = []
    pos_cfg = _load_config(rf'D:\nick01\nick01\IB_CTA_SYS\ib_get_data\posset_cfg.json')
    # print(pos_cfg)

    for ix,s0 in enumerate(pos_df.to_dict('records')):
        signal_info = s0
        signal_info['order_id'] = f"{int(signal_info['order_id'])+int(ix) + 1}"
        signal_info["instrument_id"]= stg_symbol_map.get(signal_info["symbol"],"")
        signal_list.append(signal_info)
        # signal_info['ex_size'] = pos_cfg['ex_size']
    # print(signal_list)
    # exit()

    return signal_list , pos_cl_df


def ib_worker_rds(ib_cfg):
    check_tick_time_s = 60
    global redis_cli

    data_cfg_ib = ib_cfg.get("data_cfg_ib")

    per_sleep_ms = ib_cfg.get("per_sleep_ms")
    acc_config_ib = ib_cfg.get("acc_config_ib")
    cl_cfg_path = ib_cfg.get("cl_cfg_path")
    channel_signal_name = ib_cfg.get("channel_signal_name")
    if cl_cfg_path :
        df = pd.read_csv(cl_cfg_path)
        df = df[['coin_name', 'inv0', 'cl_name', 'cl_canshu',]]
        df['cl_canshu'] = df['cl_canshu'].apply(lambda x: list(eval(x)))
        df['coin_name'] = df['coin_name'].str.upper()
        df['cl_id'] = df[['coin_name', 'inv0', 'cl_name', 'cl_canshu']].apply(lambda v: "+".join([str(i) for i in v.values]), axis=1)
        cl_list = df.iloc[:]
        cl_group = {f"cl_{ix + 1}": v for ix, v in enumerate(cl_list.to_dict('records'))}

    ibh = IBHelper(acc_config_ib, data_cfg_ib)
    ibh.init_data_sub()
    ibh.ib.sleep(cal_sleep_until_next_interval(interval_ms=per_sleep_ms, err_slp_ms=15))
    now_time = pd.to_datetime(int(time.time() * 1000), unit='ms', utc=True)

    if not ibh.ib.isConnected():
        logger.info(f"ib:连接已经断开！{now_time}")
    else:
        logger.info(f"ib在交易中:{now_time}:== ib连接正常等待数据----")
    while True:

        #当前设置为一分钟秒运行一次，容错2秒，提前运行-0。
        if not check_target_time(control_seconds=2, offset_seconds=-0, target_minutes=[i for i in range(0, 60, 1)]):
            ibh.ib.sleep(0.5)
            ticker_dict = {
                'type': 'tick_data',
                'now_ms': int(time.time() * 1000),
                "data":{}
            }
            data = {}
            for symbol_name, symbol_cfg in ibh.data_cfg.items():
                tick0 = ibh.get_sub_ticker(symbol_name)
                tick_ts = str(tick0.timestamp).split('.')[0]
                data[symbol_name] = dict(timestamp=int(tick_ts ),
                                        symbol=symbol_name,
                                        bid=tick0.bid,
                                        ask=tick0.ask,
                                        raw_timestamp = int(tick_ts ))

                logger.info(f"收到-tick_data{tick_ts}：{tick0}")
                time_diff_tick =  time.time() - data[symbol_name].get('raw_timestamp')
                if time_diff_tick >check_tick_time_s:
                    logger.error(f"tick数据更新超时,symbol_name:{symbol_name},，time_diff_tick:{int(time_diff_tick)},tick_ts:{tick_ts}")
                    feishu_info_to_show(fr"tick数据更新超时:设定：{check_tick_time_s} 秒, symbol_name:{symbol_name},，实际：{time_diff_tick} 秒")

            ticker_dict['data'] = data

            to_send_redis_message(channel="ib_tick_dict", message=ticker_dict)

            continue

        logger.info(f"开始获取数据.")
        dfs_inv = get_ib_sub_klines(ibh)
        logger.info(f"获取Done")
        ibh.ib.sleep(0.01)

        if True:
            signal_list , pos_cl_df = get_cls_and_run(dfs_inv, cl_group)
            # 通知频道
            for signal_msg in signal_list:
                signal_msg0 = {'type':"cta_signal","data":signal_msg,"now_ms": int(time.time()*1000)}
                to_send_redis_message(channel=channel_signal_name, message=signal_msg0)


            signal_json_str = pos_cl_df.to_json(orient='records',
                              date_format='iso',
                              force_ascii=False,
                              default_handler=str).encode('utf-8')
            redis_cli.hset(rds_cta_stg_log_name , 'cta_signal', signal_json_str)
            logger.warning(f"to rds:key:{rds_cta_stg_log_name} field:cta_signal")

            aim_pos_json_str = pd.DataFrame(signal_list).to_json(orient='records',
                              date_format='iso',
                              force_ascii=False,
                              default_handler=str).encode('utf-8')
            redis_cli.hset(rds_cta_stg_log_name , 'cta_aim_position', aim_pos_json_str)
            logger.warning(f"to rds:key:{rds_cta_stg_log_name} field:cta_aim_position")

            if len(signal_list) == 0:
                logger.error(f"策略运行失败，没有持仓信息")
                time.sleep(2)
            else:
                logger.info(f"策略运行完成：\n{pd.DataFrame(signal_list)}")
        to_send_redis_message(channel=channel_signal_name, message={'type':"ping_signal","data": {},"now_ms": int(time.time()*1000)})

        time.sleep(5)
        # 下次获取数据时间点
        next_time = pd.to_datetime(int(time.time() ), unit='s', utc=True)+timedelta(minutes=1)
        logger.info(f"下次获取数据时间点:{(next_time).strftime('%Y-%m-%d %H:%M')}:00")


if __name__ == "__main__":

    log_cfg0 = {'sink': sys.stderr}
    log_cfg0.update(ib_cfg.get("log_cfg", {}))
    logger.add(**log_cfg0)
    logger.info('开始运行！')
    redis_cli = redis.Redis(**ib_cfg.get("rds_cfg", {}))
    print(redis_cli.ping())
    # exit()

    try:
        ib_worker_rds(ib_cfg)
    except Exception as e:
        logger.error(f"ib程序出错-退出",f"{e}")
        feishu_info_to_show(f"ib程序出错-退出:{e}")


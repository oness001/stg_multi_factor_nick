import time, os, sys
import traceback
from collections import deque
from functools import wraps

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

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 9999)

global redis_client
# # 获取当前脚本的绝对路径，并提取目录路径
from ib_cfg import cfgs
ib_cfg = cfgs

logger.remove()


if True:

    def feishu_info_to_show(send_text="我是信号机器人",
                            fs_url=rf'https://open.feishu.cn/open-apis/bot/v2/hook/fbfa7d2f-90e4-4e24-886d-d0ee38e0cb9b'):
        url = fs_url
        payload_message = {
            "msg_type": "text",
            "content": {
                "text": send_text
            }
        }
        headers = {
            'Content-Type': 'application/json'
        }
        response = requests.request("POST", url, headers=headers, data=orjson.dumps(payload_message))
        # response.text  = {"StatusCode": 0, "StatusMessage": "success"}
        return response.text


    def timeit(unit='us', flag_info=''):
        valid_units = {
            'us': (1_000_000, 'μs'),
            'ms': (1000, 'ms'),
            's': (1, 's')
        }
        if unit not in valid_units:
            raise ValueError(f"单位 {unit} 无效。可选: {list(valid_units.keys())}")

        multiplier, unit_name = valid_units[unit]

        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                start = time.perf_counter()
                result = func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                logger.debug(f"{flag_info}Run_time: {elapsed * multiplier:.2f} {unit_name}")
                return result

            return wrapper

        return decorator


    # 策略
    def safe_df_to_utf8_json(df):
        try:
            # df = df.applymap(lambda x: x.isoformat() if pd.api.types.is_datetime64_any_dtype(x) else x)
            # json_str = orjson.dumps(df.to_dict(orient='records')).decode('utf-8')
            return orjson.dumps(df.to_dict(orient='records')).decode('utf-8')

            # json_str = df.to_json(orient='records', date_format='iso')
            # return json_str
            # return orjson.dumps(df.to_dict(orient='records'),default=lambda x: x.isoformat() if pd.api.types.is_datetime64_any_dtype(x) else str(x)).decode('utf-8')
        except Exception as e:
            print(f"序列化失败: {e}")
            raise


    def safe_utf8_json_to_df(json_str):
        try:
            return pd.DataFrame(orjson.loads(json_str.encode('utf-8')))
        except orjson.JSONDecodeError as e:
            print(f"反序列化失败: {e}")
            raise


    def cal_sleep_until_next_interval(interval_ms=200, err_slp_ms=15):
        if not interval_ms:
            return err_slp_ms

        now = datetime.now()
        interval_sec = interval_ms / 1000.0

        next_time = now - timedelta(microseconds=now.microsecond % (interval_ms * 1000)) + timedelta(
            seconds=interval_sec)
        tsl = max((next_time - now).total_seconds() - err_slp_ms / 1000, err_slp_ms / 1000)
        return tsl


    def get_log_data_to_db(db_manager, log_data):
        for k, v in log_data.items():
            for db_flag, df_tick in v.items():
                if k == "ib":
                    db_manager.insert_df(table_name=f'ib_{db_flag}_tick', df=df_tick.copy())
                if k == "tq":
                    db_manager.insert_df(table_name=f'tq_{db_flag}_tick', df=df_tick.copy())

        logger.info(fr'本轮保存数据完成')



    def put_redis_data(key_name, data):
        global redis_client
        key_type = 'new_data'
        redis_client.hset(name=key_type, key=key_name, value=orjson.dumps(data).decode('utf-8'))
        redis_client.expire(key_type, 1 * 3600)
        return f'保存rds:{key_name},done!'


    def get_redis_data():
        global redis_client
        key_type = 'new_data'
        res = redis_client.hgetall(name=key_type)
        new_data = {}
        for k, v in res.items():
            new_data[k] = orjson.loads(v)
        return new_data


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


if True:

    def cross_long(yz1, yz2):
        con = np.empty_like(yz1, dtype=bool)
        con[:] = np.array(yz1) > np.array(yz2)
        con &= np.array(yz1.shift(1)) < np.array(yz2.shift(1))
        return con


    def cross_short(yz1, yz2):
        con = np.empty_like(yz1, dtype=bool)
        con[:] = np.array(yz1) < np.array(yz2)
        con &= np.array(yz1.shift(1)) >= np.array(yz2.shift(1))
        return con


    def cci_tp_long2(df, m=[100, 24, 50, 2, 1]):
        c1, c2, c3, c4, c5 = m
        df['pos'] = np.nan
        df['roc'] = df['close'].diff(c1)
        df['core_yz'] = talib.CCI(df['high'], df['low'], df['close'], c2)
        df['yz'] = talib.EMA(df['core_yz'], 3)

        df["up"] = df["yz"].rolling(c3).quantile(0.95)
        df["dn"] = df["yz"].rolling(c3).quantile(0.05)
        df['JC'] = np.where(cross_long(df['yz'], df["up"]), 1, 0)
        df['SC'] = np.where(cross_short(df['yz'], df["dn"]), 1, 0)

        df['JC_SUM'] = df['JC'].rolling(c1).sum()
        df['SC_SUM'] = df['SC'].rolling(c1).sum()

        df.loc[(df['JC_SUM'] >= int(c4)) & (df['JC'] > 0), f'pos'] = 1
        df.loc[(df['SC_SUM'] >= int(c5)) & (df['SC'] > 0), f'pos'] = 0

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
        cl_pos = pd.DataFrame()
        cl_names = []
        cl_group_pos = []

        for cl_name0, cl_cfg0 in cl_group.items():

            cl_func = eval(cl_cfg0.get("cl_name"))
            cl_params = cl_cfg0.get("cl_canshu")
            symbol0 = str(cl_cfg0.get("coin_name")).upper()
            inv0 = cl_cfg0.get("inv0")
            cl_id = cl_cfg0.get("cl_id")
            cl_names.append(cl_id)
            df = data_ib.get(symbol0).get(inv0)

            df = cl_func(df, cl_params)
            df['pos'] = df['pos'].ffill().fillna(0)
            df[cl_id] = df['pos']

            cl_cfg0["symbol"] = symbol0
            cl_cfg0["cl_name0"] = cl_name0
            cl_cfg0['pos'] = df['pos'].iloc[-2]
            cl_cfg0["time"] = df['candle_begin_time'].iloc[-2]
            cl_cfg0["close"] = df['close'].iloc[-1]

            cl_group_pos.append(cl_cfg0)
            if cl_pos.empty:
                cl_pos = df[["candle_begin_time", cl_id]]
            else:
                cl_pos = pd.merge(cl_pos, df[["candle_begin_time", cl_id]], on="candle_begin_time", how="outer")

        cl_pos = cl_pos.ffill().fillna(0)
        cl_pos = cl_pos.set_index('candle_begin_time')

        pos_cl_df = pd.DataFrame(cl_group_pos)
        pos_df = pos_cl_df.groupby('symbol').agg({
            'coin_name': 'first',
            'close': 'mean',
            "cl_id": "count",
            "cl_name0": "first",
            "pos": "sum",
        }).reset_index(drop=False)
        # print(pd.DataFrame(cl_pos).tail())
        # print(pd.DataFrame(cl_signal).tail())
        # print(np.nansum(cl_pos.iloc[-1:]))

        return pos_df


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
        self.data_cfg = data_cfg
        self.ib.reqMarketDataType(1) #* 1 = Live  * 2 = Frozen  * 3 = Delayed  * 4 = Delayed frozen
        self.sub_account = self.ib.accountValues()[0].account  # 设置账户
        self.init_data_account_info()

    def init_data_account_info(self):
        self.account_summary = self.ib.accountValues(self.sub_account)  # 订阅账号信息
        self.positions = self.ib.positions(account=self.sub_account)
        self.portfolio = self.ib.portfolio(account=self.sub_account)

        logger.info(f"初始化账户信息,done!")
        # logger.info(f"account_summary:\n{pd.DataFrame(self.account_summary)}")
        # logger.info(f"positions:\n{pd.DataFrame(self.positions)}")
        # logger.info(f"pos_portfolio:\n{pd.DataFrame(self.portfolio)}")

    def get_acc_pos_info(self):
        self.account_summary = self.ib.accountValues(self.sub_account)  # 订阅账号信息
        self.positions = self.ib.positions(account=self.sub_account)
        self.portfolio = self.ib.portfolio(account=self.sub_account)

        all_value = [a for a in self.account_summary if a.tag == 'NetLiquidation'][0]
        unpnl = [a for a in self.account_summary if a.tag == 'UnrealizedPnL'][0]
        TotalCashBalance = [a for a in self.account_summary if a.tag == 'TotalCashBalance'][0]
        account_summary = {"all_value":float(all_value.value),
                           "can_trade_value":float(TotalCashBalance.value),
                           "unpnl":float(unpnl.value),
                           }
        portfolio = {i.contract.symbol:{"symbol":i.contract.symbol,
                                        "position":i.position,
                                        "marketPrice":i.marketPrice,
                                        "marketValue":i.marketValue,
                                        "averageCost":i.averageCost,
                                        "unrealizedPNL":i.unrealizedPNL,
                                        "realizedPNL":i.realizedPNL,
                                        "account":i.account,
                                        "conId":i.contract.conId,
                                        "localSymbol":i.contract.localSymbol,
                                        "all_value": float(all_value.value),
                                        "can_trade_value": float(TotalCashBalance.value),
                                        "unpnl": float(unpnl.value),
                                        }
                      for i in self.portfolio}
        return account_summary, portfolio

    def init_data_sub(self):
        for k, symbol_cfg in self.data_cfg.items():
            contract_info = symbol_cfg['contract_info']
            contract = Contract(**contract_info)
            self.contract_map[k] = contract

            if symbol_cfg['ticker_sub']['is_yes']:
                sub_info = symbol_cfg['ticker_sub']['sub_info']
                self.tickers_log[k] = deque(maxlen=sub_info.get("maxsize",self.deque_maxlen))
                self.sub_ticker(contract_info, sub_info)

            if symbol_cfg['kline_sub']:
                # self.sub_kline(contract_info, sub_info)
                self.sub_kline_by_invs(contract_info, symbol_cfg['kline_sub'])
            self.ib.sleep(0.1)

    def on_ib_account_available(self):
        account_summary = self.ib.accountValues(self.sub_account)  # 订阅账号信息
        available = [a for a in account_summary if a.tag == 'NetLiquidation'][0]
        unpnl = [a for a in account_summary if a.tag == 'UnrealizedPnL'][0]
        return float(available.value), float(unpnl.value),

    def ib_positions(self, symbol=None):
        positions = self.ib.positions(account=self.sub_account)
        if symbol:
            pos = [p for p in positions if p.contract.symbol == symbol]
            pos = pos[0] if len(pos) > 0 else None
        else:
            pos = positions
        return pos

    def ib_portfolio(self, symbol):
        portfolio = self.ib.portfolio(account=self.sub_account)
        if symbol:
            pos = [p for p in portfolio if p.contract.symbol == symbol]
            pos = pos[0] if len(pos) > 0 else None
        else:
            pos = portfolio
        return pos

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
        # self.tickers[symbol] = self.ib.reqMktDepth(contract,5)
        # self.tickers[symbol] = self.ib.reqTickByTickData(contract,'MidPoint',1000)
        logger.info(f'time:\n{self.ib.reqCurrentTime()}')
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

    def ib_orders(self) -> dict:
        ib_orders = self.ib.orders()
        orders = {}
        for o in ib_orders:
            orders[o.permId] = {"permId": o.permId,  "action": o.action, "lmtPrice": o.lmtPrice, "totalQuantity": o.totalQuantity, "filledQuantity": o.filledQuantity,}
        return orders

    def ib_trades(self):
        trades = self.ib.trades()
        trade_dict = {}
        trades_list = []
        # 提取fills中的关键信息（取第一个填充记录）
        def handle0(trade):
            fill = trade.fills[0]

            return {
            # 合约关键信息
            "symbol": trade.contract.symbol,
            "con_id": trade.contract.conId,
            "account": trade.order.account,

            # 订单关键信息
            "order_action": trade.order.action,
            "order_type": trade.order.orderType,
            "limit_price": trade.order.lmtPrice,
            "filled_quantity": trade.order.filledQuantity,

            # 成交关键信息
            "exec_time": fill.execution.time if fill else None,
            "exec_price": fill.execution.price if fill else None,
            "exec_quantity": fill.execution.shares if fill else None,
            "avg_fill_price": fill.execution.avgPrice if fill else None,
            "permId": fill.execution.permId if fill else None,

            # 佣金信息
            "commission": fill.commissionReport.commission if fill else None,
            "commission_currency": fill.commissionReport.currency if fill else None,

            # 订单状态
            "order_status": trade.orderStatus.status
        }
        for t in trades:
            if len(t.fills) > 0 :
                trade_dict[str(t.fills[0].execution.permId)] = handle0(t)
                # trades_list.append(t.fills[0])


        return trade_dict

    def _place_order(self, contract, action, qty, price=None):
        if price:
            order = LimitOrder(account=self.sub_account, action=action, totalQuantity=qty, lmtPrice=price)
        else:
            order = MarketOrder(account=self.sub_account, action=action, totalQuantity=qty)

        trade = self.ib.placeOrder(contract, order)
        return trade

    def buy(self, contract, qty, price=None):
        order = self._place_order(contract, 'BUY', qty, price)
        self.ib.sleep(1)
        return order

    def sell(self, contract, qty, price=None):
        order = self._place_order(contract, 'SELL', qty, price)
        self.ib.sleep(1)
        return order

    def cancel_order(self, order_id):
        order = Order(orderId=int(order_id))
        res = self.ib.cancelOrder(order)
        return res

    def ib_close(self):
        self.ib.disconnect()
        logger.info("当前ib连接关闭！")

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


def ib_worker_rds(ib_cfg):
    global redis_client

    '''
    ib_cfg = {
    "rds_cfg":rds_cfg,
    "pg_cfg":pg_cfg,
    "log_cfg":log_cfg,
    "acc_config_ib" : acc_config_ib,
    "data_cfg_ib" : data_cfg_ib,
    "test_mode" : 1,
    "print_log":20,
    "per_sleep_ms":20,
    }
    :param ib_cfg:
    :param acc_config_ib:
    :param data_cfg_ib:
    :param queues:
    :return:
    '''

    per_sleep_ms = ib_cfg.get("per_sleep_ms")
    data_cfg_ib = ib_cfg.get("data_cfg_ib")
    acc_config_ib = ib_cfg.get("acc_config_ib")

    queues = {}
    for k in data_cfg_ib:
        queues[k] = {}

    while True:
        try:
            ibh = IBHelper(acc_config_ib, data_cfg_ib)

            # ibh.init_data_sub()


        except Exception as e:
            e = f'出错：{e}\n{traceback.format_exc()}'
            logger.error(f'ib连接出错：{e} 10s 后重连', exc_info=True)
            time.sleep(10)
            continue

        try:
            log_n = 0
            while True:
                ibh.ib.sleep(cal_sleep_until_next_interval(interval_ms=per_sleep_ms, err_slp_ms=15))
                ts = time.time()
                now_time = pd.to_datetime(int(time.time() * 1000), unit='ms', utc=True)

                if not ibh.ib.isConnected():
                    logger.info(f"ib:连接已经断开！{now_time}")
                    break
                else:
                    logger.debug(f"ib在交易中:{now_time}:== ib连接正常等待数据----")

                cfg = ibh.data_cfg
                # print(cfg)
                for k, v in cfg.items():

                    symbol_cfg = v
                    contract_info = symbol_cfg['contract_info']

                    if symbol_cfg['kline_sub']['is_yes']:
                        sub_info = symbol_cfg['kline_sub']['sub_info']
                        # print(sub_info)
                        # exit()
                        ibh.get_his_kline(contract_info, sub_info)


        except Exception as e:
            e = f'出错：{e}\n{traceback.format_exc()}'
            logger.error(f'出错：{e}', exc_info=True)
            if ibh.ib.isConnected():
                ibh.ib_close()
        finally:
            logger.info(f'ib，重新开始连接----')

def get_ib_sub_klines(ibh):
    dfs_inv = {}
    # 2.获取数据更新数据
    for symbol_name, symbol_cfg in ibh.data_cfg.items():
        if symbol_name == 'XAUUSD': continue
        dfs_inv[symbol_name] = {}

        tick0 = ibh.tickers[symbol_name]
        bar0 = BarData(date=tick0.time, open=tick0.ask, high=tick0.ask, low=tick0.ask, close=tick0.ask, volume=-1.0,
                       average=-1.0, barCount=-1)
        for inv0 in symbol_cfg.get("kline_sub").keys():
            bars_list = ibh.bars_inv[symbol_name][inv0] + [bar0]
            df = pd.DataFrame(bars_list)
            df['candle_begin_time'] = pd.to_datetime(df['date'])
            df = df.resample(rule=str(inv0).replace('hour', "h"), on='candle_begin_time', closed='left',
                             label='left').agg({
                'open': 'first',
                'high': 'max',
                'low': 'min',
                'close': 'last',
                'volume': 'sum',
            }).reset_index(drop=False)
            df = df[df['candle_begin_time'] <pd.to_datetime(tick0.time)]
            df['北京时间'] = df['candle_begin_time'] + timedelta(hours=8)
            df = df.sort_values('candle_begin_time')
            df = df.reset_index(drop=True)
            logger.info(f"{symbol_name}:数据周期：{inv0}，数量：{df.shape}，cols:{df.keys()}")
            dfs_inv[symbol_name][inv0] = df
    return dfs_inv

def ib_worker_rds(ib_cfg):

    global redis_client
    all_trades = {}

    per_sleep_ms = ib_cfg.get("per_sleep_ms")
    data_cfg_ib = ib_cfg.get("data_cfg_ib")
    acc_config_ib = ib_cfg.get("acc_config_ib")

    queues = {}
    for k in data_cfg_ib:
        queues[k] = {}

    ibh = IBHelper(acc_config_ib, data_cfg_ib)
    ibh.init_data_sub()
    ibh.ib.sleep(cal_sleep_until_next_interval(interval_ms=per_sleep_ms, err_slp_ms=15))
    now_time = pd.to_datetime(int(time.time() * 1000), unit='ms', utc=True)

    if not ibh.ib.isConnected():
        logger.info(f"ib:连接已经断开！{now_time}")
    else:
        logger.debug(f"ib在交易中:{now_time}:== ib连接正常等待数据----")

    dfs_inv = {}

    while True:

        if not check_target_time(control_seconds=2, offset_seconds=-0, target_minutes=[i for i in range(0, 60, 1)]):
            time.sleep(0.2)
            continue
        logger.info(f"开始获取数据.")
        dfs_inv = get_ib_sub_klines(ibh)
        logger.info(f"数据获取完成.")

        df_pos = get_cls_and_run(dfs_inv, cl_group)
        if df_pos.empty:
            logger.error(f"策略运行失败，没有持仓信息")
            time.sleep(2)
            continue
        logger.info(f"策略运行完成：\n{pd.DataFrame(df_pos)}")

        account_summary, pos_portfolio = ibh.get_acc_pos_info()

        df_pos0 = []
        for cl_pos_dict in df_pos.to_dict('records'):

            symbol = cl_pos_dict.get('symbol')

            symbol_data_cfg = ibh.data_cfg.get(symbol,None)
            if symbol_data_cfg is None:
                logger.error(f"ib 没有找到合约配置:{symbol}")
                continue
            trade_risk = symbol_data_cfg.get('trade_risk',None)
            contract0 = ibh.contract_map.get(symbol,None)
            acc_pos0 = pos_portfolio.get(symbol, {"position": 0,"marketPrice":0,"marketValue":0})
            cl_pos_dict.update(acc_pos0)
            cl_pos_dict.update(account_summary)
            df_pos0.append(cl_pos_dict)
            pos0 = cl_pos_dict
            symbol = pos0['symbol']
            cl_pos = pos0.get('pos',None)
            close_price = pos0.get('close',None)
            acc_pos = pos0.get("position", 0)
            max_order = trade_risk.get('max_order',0)
            if abs(acc_pos) >  max_order :
                logger.error(f"ib 持仓超过最大持仓:{symbol}:{acc_pos}")
                continue


            if cl_pos is None:
                logger.error(f"ib 没有找到持仓:{symbol}")
                continue
            if contract0 is None:
                logger.error(f"ib 没有找到合约:{symbol}")
                continue
            if close_price is None:
                logger.error(f"ib 没有找到close价格:{symbol}")
                continue

            trade_pos = (cl_pos - acc_pos)*500
            trade_pos = int(trade_pos)
            # per_trade_value = trade_risk.get('per_trade_value', 0)
            # if trade_pos>0:
            #     min(acc_pos + trade_pos ,max_order)
            tick0 = ibh.tickers[symbol]
            minTick0 = tick0.minTick
            logger.info(f"当前tick0：{tick0}")
            trade_value = float(close_price)*abs(trade_pos)
            can_trade_value = abs(pos0.get('can_trade_value',0))

            if trade_value > can_trade_value:
                logger.error(f"ib :{symbol}交易值超过可用value:{trade_value}")
                continue

            if trade_pos < 0:
                logger.warning(f"ib sell:{symbol}:{trade_pos}")
                res = ibh.sell(contract0, abs(trade_pos), tick0.ask+minTick0*3)
                logger.warning(f"ib sell:{symbol}:result:{res}")
                logger.warning(f"order_id:{res.order.orderId}")

            elif trade_pos < 0:
                logger.warning(f"ib buy:{symbol}:{trade_pos}")
                res = ibh.buy(contract0, trade_pos)
                logger.warning(f"ib buy:{symbol}:result:{res}")
                logger.warning(f"order_id:{res.order.order_id}")

            else:
                logger.info(f"ib no_trade:{symbol}:{trade_pos}")

        cl_df0 = pd.DataFrame(df_pos0)
        cl_df0['BJ_time'] = pd.to_datetime(int(time.time()), unit='s', utc=True)+pd.Timedelta(hours=8)
        cl_df0['trade_pos'] = cl_df0['pos'] - cl_df0['position']


        logger.info(f"当前策略：按交易对象分类：\n{cl_df0}")
        if os.path.exists(rf'策略账户持仓信息记录\策略持仓.csv'):
            cl_df0.to_csv(rf'策略账户持仓信息记录\策略持仓.csv',mode='a',header=False,index=False)
        else:
            cl_df0.to_csv(rf'策略账户持仓信息记录\策略持仓.csv',mode='w',header=True,index=False)

        pos_portfolio_df = pd.DataFrame(pos_portfolio.values())
        pos_portfolio_df['BJ_time'] = pd.to_datetime(int(time.time()), unit='s', utc=True)+pd.Timedelta(hours=8)
        if os.path.exists(rf'策略账户持仓信息记录\账户持仓.csv'):
            pos_portfolio_df.to_csv(rf'策略账户持仓信息记录\账户持仓.csv',mode='a',header=False,index=False)
        else:
            pos_portfolio_df.to_csv(rf'策略账户持仓信息记录\账户持仓.csv',mode='w',header=True,index=False)

        logger.info(f"当前持仓：按交易对象分类：\n{pos_portfolio_df}")

        ibh.ib.sleep(2)
        openTrades = ibh.ib.openTrades()

        logger.info(f"当前未平仓订单，\n{pd.DataFrame(openTrades)}")
        for order0 in openTrades:
                res = ibh.ib.cancelOrder(order0.order)
                logger.info(f"取消订单：{order0.order.orderId}，结果：{res}")


        trades = ibh.ib_trades()
        all_trades.update(trades)
        # logger.info(f"当前订单ib_orders，\n{ib_orders}")
        logger.info(f"当前订单trades，\n{trades}")
        logger.info(f"当前订单trades，\n{pd.DataFrame(all_trades.values())}")

        # 4.信号情况+持仓情况 转换 本周期 交易订单
        ibh.ib.sleep(5)


if __name__ == "__main__":
    df = pd.read_csv(rf'D:\time_cl_group\时序策略\CTA_base_pro\回测结果\组合信号-long2-xagusd\all_choose_good_canshu.csv')
    df = df[['coin_name', 'inv0', 'cl_name', 'cl_canshu', ]]
    df['cl_canshu'] = df['cl_canshu'].apply(lambda x: list(eval(x)))
    df['coin_name'] = df['coin_name'].str.upper()

    df['cl_id'] = df[['coin_name', 'inv0', 'cl_name', 'cl_canshu']].apply(
        lambda v: "+".join([str(i) for i in v.values]), axis=1)
    cl_list = df.iloc[:10]
    cl_group = {f"cl_{ix+1}": v for ix,v in enumerate(cl_list.to_dict('records'))}
    print(cl_list)

    if True == 1:
        log_cfg0 = {'sink': sys.stderr}
        log_cfg0.update(ib_cfg.get("log_cfg", {}))
        logger.add(**log_cfg0)

        try:
            ib_worker_rds(ib_cfg)

        except KeyboardInterrupt as e:
            logger.error("ib程序出错-退出"
                         f"{e}")


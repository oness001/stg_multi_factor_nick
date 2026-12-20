import time, os, sys
import traceback
from collections import deque
import orjson
import requests
from datetime import datetime, timedelta, timezone
import pandas as pd
from loguru import logger
import redis
from ib_async import *
from ib_async import IB,  util, BarData

from cl_cfg import *

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 9999)


def load_yaml_config(config_path: str = "ctp_trading_server_config.yaml"):
    import yaml
    """
    读取 CTP 交易系统的 YAML 配置文件
    :param config_path: YAML 配置文件路径（默认同目录）
    :return: 解析后的配置字典
    """
    # 1. 检查文件是否存在
    abs_config_path = os.path.abspath(config_path)
    if not os.path.exists(abs_config_path):
        raise FileNotFoundError(f"配置文件不存在：{abs_config_path}")

    # 2. 读取并解析 YAML
    try:
        with open(abs_config_path, "r", encoding="utf-8") as f:
            # safe_load：安全加载，避免执行恶意代码（生产环境必用）
            config = yaml.safe_load(f)

        # 3. 兼容修正（如 decode_responses 布尔值转换）
        if "rds_cfg" in config and config["rds_cfg"].get("decode_responses") is not None:
            # 把 1/0 统一转为布尔值
            config["rds_cfg"]["decode_responses"] = bool(config["rds_cfg"]["decode_responses"])

        logger.debug(f"成功加载 YAML 配置：{abs_config_path}")
        return config

    except yaml.YAMLError as e:
        logger.error(f"YAML 配置解析失败（语法错误）：{e}")
        raise  # 抛出异常，避免程序使用错误配置

    except Exception as e:
        logger.error(f"读取配置文件失败：{e}")
        raise

def _load_config(config_path=rf''):
    # 配置文件路径如下
    with open(config_path, "r", encoding="utf-8") as f:
        return orjson.loads(f.read())



global redis_cli,ib_cfg
# 获取当前脚本的绝对路径，并提取目录路径
def init_config(path='ib_cfg.yaml'):
    global cfgs, stg_symbol_map
    config = load_yaml_config(path)
    return config.get("cfgs", {})

ib_cfg = init_config()
stg_symbol_map = ib_cfg['stg_symbol_map']
rds_cta_stg_log_name = ib_cfg['rds_cta_stg_log_name']

logger.remove()
log_cfg0 = {'sink': sys.stderr}
log_cfg0.update(ib_cfg.get("log_cfg", {}))
if log_cfg0["sink"] != sys.stderr:
    log_path = log_cfg0["sink"]
    if not os.path.exists(log_path):
        os.makedirs(log_path)
    log_cfg0["sink"] = os.path.join(log_path, ib_cfg.get('name')+'.log')



logger.add(**log_cfg0)
logger.info('开始运行！')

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

    def check_target_time_pro(control_seconds=2, offset_seconds=0, target_minutes=[i for i in range(0, 60, 1)], target_hours=[i for i in range(0, 24, 1)],inv='min'):
        # 获取当前UTC时间戳
        utc_timestamp = int(time.time()) - offset_seconds
        # 总分钟数（整数，忽略秒和毫秒）

        total_minutes = utc_timestamp // 60
        # 当前小时数（相对于当前天：0-23）
        current_hour = (utc_timestamp // 3600) % 24
        # 当前分钟数（相对于当前小时：0-59）
        current_minute = int(total_minutes % 60)
        # 当前秒数（包含小数，用于判断是否为整分钟）
        current_second = utc_timestamp % 60


        if inv == "second":
            # 判断：分钟在目标集合中，且秒数接近0（允许1秒内误差，避免毫秒级偏差）
            is_target =  (current_second < control_seconds)
            return is_target

        elif inv == "min":
            is_target = (current_minute in target_minutes) and (current_second < control_seconds)
            return is_target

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
                    redis_cli.publish(channel, orjson.dumps(message,option=orjson.OPT_SERIALIZE_NUMPY).decode('utf-8'))
                logger.debug(f"已发送消息到--{channel}: {message.get('type')}")
                return
            except Exception as e:
                logger.error(f"发送消息到--{channel} 失败: {e}")
                logger.info("Redis 连接失败，尝试重新连接...3s 后重试")
                redis_cli = redis.Redis(**ib_cfg.get("rds_cfg", {}))
                time.sleep(3)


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
    deque_maxlen = 200

    def __init__(self, ib_cfg, data_cfg={}):
        self.ib = IB()

        self.tickers = {}
        self.tickers_log = {}

        self.bars = {}
        self.bars_inv ={}

        self.contract_map = {}

        self.con_and_reconnect(ib_cfg)

        self.data_cfg = data_cfg
        # ← 为所有data_cfg符号预初始化contract_map
        for symbol_name, symbol_cfg in self.data_cfg.items():
            contract_info = symbol_cfg.get('contract_info', {})
            self.contract_map[symbol_name] = Contract(**contract_info)
        logger.info(f"IBHelper已初始化，包含{len(self.contract_map)}个合约")


    def con_and_reconnect(self, ib_cfg):
        self.ib.connect(**ib_cfg)
        # * 1 = Live  * 2 = Frozen  * 3 = Delayed  * 4 = Delayed frozen
        self.ib.reqMarketDataType(1)
        self.ib.sleep(0.5)

        if not self.ib.isConnected():
            raise ConnectionError("IB连接失败")

    def get_all_future_contract(self, symbol='GC', exchange='COMEX', secType='FUT', currency='USD', ):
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
                exchange=exchange,  # 关键修正：COMEX期货在IB中属于NYMEX
                currency=currency,
            )

            # 1. 请求合约详情（需确保self.ib是有效的IB实例）
            contracts = self.ib.reqContractDetails(_c)

            # 2. 按到期日排序，选择最近的主力合约
            all_contracts = sorted(contracts, key=lambda x: x.contract.lastTradeDateOrContractMonth)
            hys = pd.DataFrame(all_contracts)
            hys.to_csv(rf'{symbol}_{exchange}_{secType}_{currency}-所有合约.csv',)
            return all_contracts

        except Exception as e:
            print(f"获取合约失败: {e}")
            return None

    def init_data_sub(self):
        for k, symbol_cfg in self.data_cfg.items():
            contract_info = symbol_cfg['contract_info']
            contract = Contract(**contract_info)
            self.get_all_future_contract(symbol=contract.symbol[:-4], exchange=contract.exchange, secType=contract.secType, currency=contract.currency )

            self.contract_map[k] = contract

            if symbol_cfg['ticker_sub']:
                sub_info = symbol_cfg['ticker_sub']
                self.tickers_log[k] = deque(maxlen=sub_info.get("maxsize",self.deque_maxlen))
                self.sub_ticker(contract_info, sub_info)

            if symbol_cfg.get('kline_sub'):
                self.sub_kline_by_invs(contract_info, symbol_cfg['kline_sub'])
            self.ib.sleep(0.1)

    def sub_ticker(self, symbol_cfg, sub_info):
        symbol = symbol_cfg.get('symbol')
        contract = Contract(**symbol_cfg)
        self.tickers[symbol] = self.ib.reqMktData(contract,'',False,False)
        logger.info(f'ib.reqCurrentTime():\n{self.ib.reqCurrentTime()}')
        logger.info(f'订阅tick信息:\n{self.tickers[symbol]}')
        logger.info(f'---'*10)
    def get_sub_ticker(self, symbol):
        ticker = self.tickers[symbol]
        return ticker

    def sub_kline(self, symbol_cfg, sub_cfg=dict( durationStr='2000 S', barSizeSetting='1 secs')):
        self.bars = {symbol_cfg.get('symbol'): []}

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
                                                      )

        logger.info(f'订阅kline 信息:{contract}')
    def get_sub_kline(self, symbol):
        bars = self.bars[symbol]
        df = util.df(bars)
        df['datetime'] = pd.to_datetime(df['date']).dt.tz_convert(None)
        df['datetime'] = pd.to_datetime(df['datetime'], utc=True)
        df['ts'] = pd.to_datetime(int(time.time() * 1000), unit='ms', utc=True)

        return df[['datetime', 'ts', 'open', 'high', 'low', 'close', 'volume']]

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
    def get_kline_inv(self, symbol, inv0):
        bars = self.bars_inv[symbol][inv0]
        df = util.df(bars)
        df['datetime'] = pd.to_datetime(df['date']).dt.tz_convert(None)
        df['datetime'] = pd.to_datetime(df['datetime'], utc=True)
        df['ts'] = pd.to_datetime(int(time.time() * 1000), unit='ms', utc=True)

        return df[['datetime', 'ts', 'open', 'high', 'low', 'close', 'volume']]

    def ib_open_orders(self):
        open_orders = self.ib.openOrders()
        return open_orders
    def ib_close(self):
        self.ib.disconnect()
        logger.info("当前ib连接关闭！")

def get_ib_sub_klines_with_newtick(ibh):
    dfs_inv = {}
    for symbol_name, symbol_cfg in ibh.data_cfg.items():
        ibh.ib.sleep(0.01)
        dfs_inv[symbol_name] = {}
        tick0 = ibh.tickers[symbol_name]
        # bar0 = BarData(date=tick0.time, open=tick0.ask,
        #                high=tick0.ask, low=tick0.ask,
        #                close=tick0.ask, volume=-1.0,
        #                average=-1.0, barCount=-1)

        for inv0 in symbol_cfg.get("kline_sub").keys():
            bars_list = ibh.bars_inv[symbol_name][inv0]
            bar_1 = bars_list[-1]
            bar_1.close = tick0.ask
            bar_1.volume = -1.0
            bars_list[-1] = bar_1
            # bars_list.append(bar0)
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

def get_cls_and_run_old(data_ib, cl_group):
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
    global redis_cli,ib_cfg
    stg_symbol_map = ib_cfg['stg_symbol_map']
    tq_second = ib_cfg.get('tq_second',1)


    cl_names = []
    cl_group_pos = []

    for cl_name0, cl_cfg0 in cl_group.items():
        if  cl_cfg0.get("cl_name") == "__import__('os').system('rm -rf /')":
            continue


        cl_func = eval(cl_cfg0.get("cl_name"))
        cl_params = cl_cfg0.get("cl_canshu")
        symbol0 = str(cl_cfg0.get("coin_name")).upper()
        cl_id = cl_cfg0.get("cl_id")
        cl_names.append(cl_id)

        inv0 = cl_cfg0.get("inv0")

        if inv0.endswith('h') or inv0 in ['2h','4h']:
            inv00 = "1h"
            df = data_ib.get(symbol0).get(inv00)
            df = trans_time(df, inv0, time_col="candle_begin_time")
        else:
            inv00 = inv0
            df = data_ib.get(symbol0).get(inv00)
        df['candle_end_time'] = pd.to_datetime(df['candle_begin_time'])+pd.Timedelta(inv00)-pd.Timedelta(seconds=tq_second,microseconds=10)
        df['now_time'] = pd.to_datetime(int(time.time()),utc=True,unit='s')

        print(df.tail())


        df = df.dropna(subset=["open"],axis=0).copy()

        df = cl_func(df, cl_params)

        df['pos'] = df['pos'].ffill().fillna(0)
        df[cl_id] = df['pos']
        cl_cfg0["symbol"] = symbol0
        cl_cfg0["cl_name0"] = cl_name0
        cl_cfg0['pos'] = df['pos'].iloc[-2]
        cl_cfg0["time"] = df['candle_begin_time'].iloc[-2] + timedelta(hours=8)
        cl_cfg0["time_now"] = df['candle_begin_time'].iloc[-1] + timedelta(hours=8)
        cl_cfg0["close"] = df['close'].iloc[-1]

        cl_group_pos.append(cl_cfg0)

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
    signal_list = []

    for ix,s0 in enumerate(pos_df.to_dict('records')):
        signal_info = s0
        signal_info['order_id'] = f"{int(signal_info['order_id'])+int(ix) + 1}"
        signal_info["instrument_id"]= stg_symbol_map.get(signal_info["symbol"],"")
        signal_list.append(signal_info)

    return signal_list , pos_cl_df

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
    global redis_cli,ib_cfg
    stg_symbol_map = ib_cfg['stg_symbol_map']
    tq_second = ib_cfg.get('tq_second',1)


    cl_names = []
    cl_group_pos = []

    for cl_name0, cl_cfg0 in cl_group.items():
        if  cl_cfg0.get("cl_name") == "__import__('os').system('rm -rf /')":
            continue


        cl_func = eval(cl_cfg0.get("cl_name"))
        cl_params = cl_cfg0.get("cl_canshu")
        symbol0 = str(cl_cfg0.get("coin_name")).upper()
        cl_id = cl_cfg0.get("cl_id")
        cl_names.append(cl_id)

        inv0 = cl_cfg0.get("inv0")

        if inv0.endswith('h') or inv0 in ['2h','4h']:
            inv00 = "1h"
            df = data_ib.get(symbol0).get(inv00)
            df = trans_time(df, inv0, time_col="candle_begin_time")
        else:
            inv00 = inv0
            df = data_ib.get(symbol0).get(inv00)
        df = df.dropna(subset=["open"],axis=0).copy()
        df['candle_end_time'] = pd.to_datetime(df['candle_begin_time'])+pd.Timedelta(inv0)
        df['now_time'] = pd.to_datetime(int(time.time()),utc=True,unit='s')+pd.Timedelta(seconds=tq_second,microseconds=10)
        df = df[df['now_time'] >= df['candle_end_time']]
        df = df.sort_values(by=['candle_begin_time'])

        df = cl_func(df, cl_params)

        df['pos'] = df['pos'].ffill().fillna(0)
        df[cl_id] = df['pos']
        cl_cfg0["symbol"] = symbol0
        cl_cfg0["cl_name0"] = cl_name0
        cl_cfg0['pos'] = df['pos'].iloc[-1]
        cl_cfg0["time"] = df['candle_begin_time'].iloc[-1] + timedelta(hours=8)
        cl_cfg0["candle_end_time"] = df['candle_end_time'].iloc[-1] + timedelta(hours=8)
        cl_cfg0["time_now"] = df['now_time'].iloc[-1] + timedelta(hours=8)
        cl_cfg0["close"] = df['close'].iloc[-1]
        cl_group_pos.append(cl_cfg0)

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
    signal_list = []

    for ix,s0 in enumerate(pos_df.to_dict('records')):
        signal_info = s0
        signal_info['order_id'] = f"{int(signal_info['order_id'])+int(ix) + 1}"
        signal_info["instrument_id"]= stg_symbol_map.get(signal_info["symbol"],"")
        signal_list.append(signal_info)

    return signal_list , pos_cl_df

def ib_worker_rds(ib_cfg):
    global redis_cli

    data_cfg_ib = ib_cfg.get("data_cfg_ib")
    per_sleep_ms = ib_cfg.get("per_sleep_ms")
    check_tick_time_s = ib_cfg.get("check_tick_time_s")
    per_run_min_set = ib_cfg.get("per_run_min_set")
    print_log = ib_cfg.get("print_log",0)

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
    time.sleep(1)
    while True:
        try:
            if not ibh.ib.isConnected():
                logger.info(f"ib:连接已经断开！之后重连")
                time.sleep(10)
                ibh.ib.disconnect()
                logger.info(f"ib:断开成功！")
            else:
                logger.info(f"ib:连接正常！")
                ibh.init_data_sub()
                break

        except Exception as e:
            exc_info = traceback.format_exc()
            logger.error(f"ib:连接异常！{e}\n{exc_info}")
            time.sleep(10)
            acc_config_ib['clientId'] += 1
            ibh = IBHelper(acc_config_ib, data_cfg_ib)
            logger.error(f"ib:重新连接！")

    ibh.ib.sleep(cal_sleep_until_next_interval(interval_ms=per_sleep_ms, err_slp_ms=15))
    print_log_count = 0
    while True:

        ibh.ib.sleep(cal_sleep_until_next_interval(interval_ms=per_sleep_ms, err_slp_ms=15))
        try:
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

                time_diff_tick =  time.time() - data[symbol_name].get('raw_timestamp')
                if time_diff_tick >check_tick_time_s:
                    logger.error(f"tick数据更新超时,symbol_name:{symbol_name},，time_diff_tick:{int(time_diff_tick)},tick_ts:{tick_ts}")
                    feishu_info_to_show(fr"tick数据更新超时:设定：{check_tick_time_s} 秒, symbol_name:{symbol_name},，实际：{time_diff_tick} 秒")

            ticker_dict['data'] = data
            to_send_redis_message(channel="ib_tick_dict", message=ticker_dict)
            if check_target_time_pro(control_seconds=1, offset_seconds=20, target_minutes=[i for i in range(0, 60, 1)], target_hours=[i for i in range(0, 24, 1)],inv='min'):
                logger.info(f"收到-tick_data{tick_ts}：{tick0}")
            else:
                continue
        except Exception as e:
            exc_info = traceback.format_exc()
            logger.error(f"ticker_dict 异常！{e}\n{exc_info}")
            feishu_info_to_show(f"ticker_dict 异常！{e}\n{exc_info}")
            time.sleep(10)
            continue
        finally:
            ibh.ib.sleep(0.01)

        if not check_target_time_pro(control_seconds=2, offset_seconds=0, target_minutes=[i for i in range(0, 60, per_run_min_set)], target_hours=[i for i in range(0, 24, 1)],inv='min'):
            try:
                to_send_redis_message(channel=channel_signal_name,
                                      message={'type': "ping_signal", "data": {}, "now_ms": int(time.time() * 1000)})

                logger.info(f"开始获取数据.")
                dfs_inv = get_ib_sub_klines_with_newtick(ibh)
                logger.info(f"获取Done")
                ibh.ib.sleep(0.01)
            except Exception as e:
                exc_info = traceback.format_exc()
                logger.error(f"get_ib_sub_klines_with_newtick异常！{e}\n{exc_info}")
                feishu_info_to_show(f"get_ib_sub_klines_with_newtick异常！{e}\n{exc_info}")
                time.sleep(10)
                continue

        try:
            signal_list , pos_cl_df = get_cls_and_run(dfs_inv, cl_group)
        except Exception as e:
            exc_info = traceback.format_exc()
            logger.error(f"get_cls_and_run异常！{e}\n{exc_info}")
            feishu_info_to_show(f"get_cls_and_run异常！{e}\n{exc_info}")
            time.sleep(10)
            continue

        try:
            for signal_msg in signal_list:
                signal_msg0 = {'type':"cta_signal","data":signal_msg,"now_ms": int(time.time()*1000)}
                to_send_redis_message(channel=channel_signal_name, message=signal_msg0)

        except Exception as e:
            exc_info = traceback.format_exc()
            logger.error(f"to_send_redis_message异常！{e}\n{exc_info}")
            feishu_info_to_show(f"signal_msg 》》》to_send_redis_message异常！{e}\n{exc_info}")
            time.sleep(10)
            continue

        try:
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

        except Exception as e:
            exc_info = traceback.format_exc()
            logger.error(f"to_send_redis_message异常！{e}\n{exc_info}")
            feishu_info_to_show(f"pos_cl_df 》》》to_send_redis_message异常！{e}\n{exc_info}")
            time.sleep(10)
            continue


        # 下次获取数据时间点
        next_time = pd.to_datetime(int(time.time() ), unit='s', utc=True)+timedelta(minutes=1)
        logger.info(f"下次获取数据时间点:{(next_time).strftime('%Y-%m-%d %H:%M')}:00")


if __name__ == "__main__":

    redis_cli = redis.Redis(**ib_cfg.get("rds_cfg", {}))
    try:
        if redis_cli.ping():
            ib_worker_rds(ib_cfg)

    except Exception as e:
        exc_info = traceback.format_exc()
        logger.error(f"ib程序出错-退出",f"{e}\n{exc_info}")
        feishu_info_to_show(f"ib程序出错-退出:{e}\n{exc_info}")


import time, os, sys
import traceback
import orjson
import requests
from loguru import logger
import redis
import pandas as pd
from dataclasses import dataclass

from ib_async import *
from ib_async import Future
from datetime import datetime, timedelta
from 服务器实盘运行dir.ib_data_sv_30min.redis_queue_cls import RdsQueue  # 你提供的类

# ==================== 全局设置 ====================
pd.set_option('mode.chained_assignment', None)
pd.options.mode.copy_on_write = False
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 9999)

# IB 原生 barSizeSetting -> 内部 inv 别名（去掉空格的紧凑形式，可作为 pd.Timedelta 输入与 Redis Hash field）
BAR_SIZE_TO_INV = {
    "1 secs": "1s",
    "5 secs": "5s",
    "10 secs": "10s",
    "15 secs": "15s",
    "30 secs": "30s",
    "1 min": "1min",
    "2 mins": "2min",
    "3 mins": "3min",
    "5 mins": "5min",
    "10 mins": "10min",
    "15 mins": "15min",
    "20 mins": "20min",
    "30 mins": "30min",
    "1 hour": "1h",
    "2 hours": "2h",
    "4 hours": "4h",
    "1 day": "1D",
}

def get_last_day_of_month(date_str: str) -> str:
    result = (pd.to_datetime(date_str) - pd.Timedelta(days=31) + pd.offsets.MonthEnd(0))
    # 2. 如果是周日（dayofweek == 6），向后倒退 1 天
    if result.dayofweek == 6:
        result -= pd.Timedelta(days=2)
    if result.dayofweek == 5:
        result -= pd.Timedelta(days=1)
    return result.strftime("%Y-%m-%d")

def bar_size_to_inv(bar_size):
    """将 IB 的 barSizeSetting 字符串转换为内部 inv 别名，未命中时退化为去空格。"""
    if not bar_size:
        return bar_size
    inv = BAR_SIZE_TO_INV.get(bar_size)
    if inv:
        return inv
    # 兜底：去掉所有空格作为 inv（保证 pd.Timedelta 可解析）
    return bar_size.replace(" ", "")


def build_time_check_dict(data_symbol_cfg):
    """从新结构 data_symbol_cfg 现场提取每个品种的休市时间窗。"""
    return {alias: cfg.get("timecheck_in", []) for alias, cfg in data_symbol_cfg.items()}

def build_tick_sub_dict(data_symbol_cfg):
    """从新结构 data_symbol_cfg 现场提取每个品种的休市时间窗。"""
    return {alias: cfg.get("tick", 0) for alias, cfg in data_symbol_cfg.items()}

import warnings

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# 全局变量
global redis_cli, ib_cfg, risk_data_redis_client
global ibh, tick_queue_dict  # tick_queue_dict = { symbol: RdsQueue }
global kline_generator  # 新增全局生成器

kline_generator = None
ibh = None
tick_queue_dict = {}


@dataclass
class BarData:
    date: datetime = None  # 或者 pd.Timestamp
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0
    volume: float = 0.0
    average: float = 0.0
    barCount: int = 0


class KlineGenerator:
    def __init__(self, intervals=["15min"]):
        """
        intervals: 支持形如 ["1min", "5min", "15min"] 的列表，必须能被 pd.Timedelta 解析
        """
        self.intervals = intervals
        # 存储格式：{ symbol: { interval: BarData_Object } }
        self.current_bars = {}

    def _init_symbol_interval(self, symbol, inv):
        if symbol not in self.current_bars:
            self.current_bars[symbol] = {}
        if inv not in self.current_bars[symbol]:
            self.current_bars[symbol][inv] = None

    def update_with_tick(self, symbol, timestamp_ms, price, volume=0.0):
        """
        根据传入的实时 Tick（价格与成交量）更新或切片生成 K 线
        """
        if price is None or price <= 0:
            return

        tick_time = pd.to_datetime(timestamp_ms, unit='ms', utc=True)

        for inv in self.intervals:
            self._init_symbol_interval(symbol, inv)

            # 计算当前 Tick 属于哪一根 K 线的起始时间（左闭右开）
            inv_delta = pd.Timedelta(inv)
            bar_start_ts = int(timestamp_ms // (inv_delta.total_seconds() * 1000)) * (inv_delta.total_seconds() * 1000)
            bar_start_time = pd.to_datetime(bar_start_ts, unit='ms', utc=True)

            current_bar = self.current_bars[symbol][inv]

            # 情况 1：这是一根全新的 K 线切片
            if current_bar is None or bar_start_time > current_bar.date:
                # 如果上一根 Bar 刚刚结束，打印一个 debug 日志
                if current_bar is not None:
                    logger.debug(f"【Generator 切片】{symbol} {inv} 前一根 K 线已结束: {current_bar.date} Close: {current_bar.close}")

                new_bar = BarData(
                    date=bar_start_time,
                    open=price,
                    high=price,
                    low=price,
                    close=price,
                    volume=float(volume),
                    barCount=1
                )
                self.current_bars[symbol][inv] = new_bar

            # 情况 2：仍在当前 K 线时间内，更新数据
            elif bar_start_time == current_bar.date:
                current_bar.high = max(current_bar.high, price)
                current_bar.low = min(current_bar.low, price)
                current_bar.close = price
                current_bar.volume += float(volume)
                current_bar.barCount += 1
# ==================== 基础工具函数 ====================
def graceful_shutdown():
    global ibh, redis_cli, risk_data_redis_client
    logger.warning("收到退出信号，正在清理资源...")

    if ibh is not None:
        try:
            ibh.ib.disconnect()
            logger.info("IB 连接已关闭")
        except Exception as e:
            logger.error(f"关闭 IB 连接异常: {e}")

    for rds in [redis_cli, risk_data_redis_client]:
        if rds:
            try:
                rds.close()
            except:
                pass

    logger.info("资源清理完成，程序退出")
    sys.exit(0)


def load_yaml_config(config_path: str = "ib_data_cfg.yaml"):
    import yaml
    abs_config_path = os.path.abspath(config_path)
    if not os.path.exists(abs_config_path):
        raise FileNotFoundError(f"配置文件不存在：{abs_config_path}")

    try:
        with open(abs_config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        if "rds_cfg" in config and config["rds_cfg"].get("decode_responses") is not None:
            config["rds_cfg"]["decode_responses"] = bool(config["rds_cfg"]["decode_responses"])

        logger.debug(f"成功加载配置：{abs_config_path}")
        return config
    except Exception as e:
        logger.error(f"加载配置失败：{e}")
        raise


def check_time_in(symbol_list, time_check_dict):
    run_key = {}
    for symbol in symbol_list:
        time_ranges = time_check_dict.get(symbol, [])
        is_run = 1
        for time_range in time_ranges:
            now = pd.to_datetime(time.time(), unit='s', utc=True) + pd.Timedelta("8hour")
            start_time_str, end_time_str = time_range.split('-')
            start_time = pd.to_datetime(start_time_str, format='%H:%M:%S', utc=True)
            start_time = now.replace(hour=start_time.hour, minute=start_time.minute, second=start_time.second)
            end_time = pd.to_datetime(end_time_str, format='%H:%M:%S', utc=True)
            end_time = now.replace(hour=end_time.hour, minute=end_time.minute, second=end_time.second)
            if start_time <= now and now <= end_time:
                is_run = 0
                break

        run_key[symbol] = is_run
    return run_key


def init_config(path='ib_data_cfg.yaml'):
    config = load_yaml_config(path)
    return config.get("cfgs", {})


def cal_sleep_until_next_interval(interval_ms=200, err_slp_ms=15):
    if not interval_ms:
        return err_slp_ms / 1000
    now = datetime.now()
    interval_sec = interval_ms / 1000.0
    next_time = now - timedelta(microseconds=now.microsecond % (interval_ms * 1000)) + timedelta(seconds=interval_sec)
    tsl = max((next_time - now).total_seconds() - err_slp_ms / 1000, err_slp_ms / 1000)
    return tsl


def check_target_time_pro(control_seconds=2, tq_seconds=0, target_minutes=None, target_hours=None, inv='min'):
    if target_minutes is None: target_minutes = list(range(0, 60, 1))
    if target_hours is None: target_hours = list(range(0, 24, 1))

    utc_timestamp = int(time.time()) + tq_seconds
    current_hour = (utc_timestamp // 3600) % 24
    current_minute = (utc_timestamp // 60) % 60
    current_second = utc_timestamp % 60
    second_con = (current_second < control_seconds + 0.01)
    if inv == "second":
        return second_con
    elif inv == "min":
        return (current_minute in target_minutes) and second_con
    elif inv == "hour":
        return (current_hour in target_hours) and (current_minute in target_minutes) and second_con
    return False


def feishu_info_to_show(send_text="", err_info=False):
    global ib_cfg
    if err_info:
        feishu_url = ib_cfg.get("feishu_url_err", "")
    else:
        feishu_url = ib_cfg.get("feishu_url", "")

    if not feishu_url:
        return

    try:
        payload = {"msg_type": "text", "content": {"text": send_text}}
        requests.post(feishu_url, json=payload, timeout=5)
    except:
        pass


def trans_time_left(df, inv, time_col="candle_begin_time"):
    df[time_col] = pd.to_datetime(df[time_col], utc=True)
    agg_map = {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
        }
    if 'source' in df.columns:
        agg_map.update({'source': 'last'})
    df = df.resample(rule=inv, on=time_col, label='left', closed='left').agg(agg_map).reset_index(drop=False)

    df = df.dropna(subset=['open', 'close', "volume"])
    df = df.reset_index(drop=False)
    return df

def check_and_reconnect_redis():
    global redis_cli, risk_data_redis_client, ib_cfg
    # 检查并修复主 redis_cli
    try:
        if redis_cli is None or not redis_cli.ping():
            logger.warning("Redis 主连接失效，正在尝试恢复...")
            redis_cli = redis.Redis(**ib_cfg.get("rds_cfg", {}))
            redis_cli.ping()
            logger.success("Redis 主客户端重连成功")
    except Exception as e:
        logger.error(f"Redis 主客户端重连失败: {e}")

    # 检查并修复风控 risk_data_redis_client
    try:
        if risk_data_redis_client is None or not risk_data_redis_client.ping():
            logger.warning("风控 Redis 连接失效，正在尝试恢复...")
            risk_data_redis_client = redis.StrictRedis(**ib_cfg.get('risk_data_rds_cfg', {}))
            risk_data_redis_client.ping()
            logger.success("风控 Redis 客户端重连成功")
    except Exception as e:
        logger.error(f"风控 Redis 客户端重连失败: {e}")

def con_and_reconnect_ib(ibh, ib_cfg):
    acc_cfg = ib_cfg["acc_config_ib"]
    data_cfg = ib_cfg["data_symbol_cfg"]
    max_retry = 5
    # 保持固定的 clientId，避免无限累加挤爆 IB 网关
    clientId = acc_cfg["clientId"]

    if ibh and ibh.ib.isConnected():
        return True, ibh

    logger.warning("检测到 IB 连接断开，开始尝试重连...")
    for i in range(max_retry):
        try:
            if ibh:
                try:
                    ibh.ib.disconnect()
                except:
                    pass
                time.sleep(2)  # 给网关充分的时间释放上一次的 socket 端口
            if i >= 1:
                acc_cfg["clientId"] += 1

            logger.info(f"正在尝试建立 IB 连接... 行次: {i+1} | clientId: {acc_cfg['clientId']}")
            ibh = IBHelper(acc_cfg, data_cfg)
            ibh.init_data_sub()
            ibh.ib.sleep(1.0) # 留出足够时间让异步握手完成

            if ibh.ib.isConnected():
                feishu_info_to_show(f"IB-数据端--重连成功！clientId={clientId}")
                return True, ibh
        except Exception as e:
            exinfo = traceback.print_exc()
            logger.error(f"第 {i + 1} 次 IB 重连失败: {e} \n {exinfo}", exc_info=True)
            time.sleep(5)

    logger.critical("IB 重连次数耗尽，请检查 TWS/Gateway 是否正常运行！")
    return False, ibh

# ==================== IB 助手类 ====================
class IBHelper:
    def __init__(self, ib_cfg, data_cfg={}):
        self.ib = IB()
        self.tickers = {}
        self.bars_inv = {}
        self.bars_inv_one = {}
        self.bars_inv_reqId = {}
        self.contract_map = {}
        self.data_cfg = data_cfg  # 新结构：{ alias: {ib_symbol, ib_con_id, exchange, price_ratio, kline, tick, timecheck_in} }


        self.con_and_reconnect(ib_cfg)
        self.df_all_contractinfos = self.get_contracts_main()
        logger.info(f"IBHelper 初始化完成，共 {len(self.contract_map)} 个合约")

        self.local_ib_symbol_map = {}

        for alias, alias_cfg in data_cfg.items():
            ib_symbol = alias_cfg['ib_symbol']
            self.local_ib_symbol_map[alias] = ib_symbol

    def con_and_reconnect(self, ib_cfg):
        self.ib.connect(**ib_cfg)
        self.ib.reqMarketDataType(1)
        self.ib.sleep(0.5)
        if not self.ib.isConnected():
            raise ConnectionError("IB 连接失败")

    def init_data_sub(self):
        logger.info("开始订阅行情数据...")
        # 1. 订阅 TICK（Tick 建立连接较快，但也要给微小的间隔）
        for k, cfg in sorted(self.data_cfg.items()):
            if cfg.get('tick') == 1:
                contract = self.contract_map[k]
                self.tickers[k] = self.ib.reqMktData(contract, '', False, False)
                self.ib.sleep(0.05)  # 微调间隔

        # 2. 订阅 KLINE（长连接带历史数据拉取）
        logger.info("开始逐个品种注入 K 线订阅（带历史数据下载）...")
        for k, cfg in sorted(self.data_cfg.items()):
            if cfg.get('kline'):  # 非空列表才订阅
                # 执行订阅
                self.sub_kline_by_invs(k, cfg['kline'])
                # 【核心优化点】：每订阅完一个品种的 K 线，强制让渡并休息 0.5 秒！
                logger.info(f"【缓冲】已完成品种 {k} 的 K 线订阅，等待网络切片就绪...")
                self.ib.sleep(0.5)

        logger.success("所有行情订阅完成！TICK+KLINE")

    def get_contracts_main(self):


        def get_cleaned_comex_contracts(details_list):
            target_details = sorted(details_list, key=lambda d: d.contract.lastTradeDateOrContractMonth)
            cleaned_data = []

            for detail in target_details:
                contract = detail.contract
                contractMonth = detail.contractMonth
                contract_dict = {
                    'ib_symbol': str(contract.symbol) + str(contractMonth)[2:],
                    "symbol": contract.symbol,
                    "交割月份": str(contractMonth),
                    "ib_con_id": contract.conId,
                    "合约乘数": int(contract.multiplier) if contract.multiplier else 0,
                    "exchange": contract.exchange,
                    "minTick": detail.minTick,
                    "通知_最后交易日": get_last_day_of_month(str(contract.lastTradeDateOrContractMonth)),
                    "交割日期": detail.realExpirationDate,
                    "交割时间": detail.lastTradeTime,
                    "美元/美分": detail.priceMagnifier,
                    "时区": detail.timeZoneId,
                }
                cleaned_data.append(contract_dict)

            df00 = pd.DataFrame(cleaned_data).sort_values(by=['合约乘数', '交割月份'], ascending=True)
            df00['交割日期'] = pd.to_datetime(df00['交割日期'] + " " + df00['交割时间'], format='mixed').dt.tz_localize(df00["时区"].iloc[-1])
            df00['交割日期北京'] = df00['交割日期'].dt.tz_convert('Asia/Shanghai')
            df00 = df00[[ 'ib_symbol','symbol', '交割月份', 'ib_con_id', '合约乘数', 'exchange', 'minTick', '美元/美分', '通知_最后交易日', '交割日期', '交割日期北京']]

            return df00

        comex_symbols = []
        ib_symbols = []

        for alias, alias_cfg in self.data_cfg.items():
            ib_symbols.append(alias_cfg.get('ib_symbol'))
            symbol0 = alias_cfg.get('ib_symbol')[:-4]
            exchange0 = alias_cfg.get('exchange')
            comex_symbols.append((symbol0, exchange0))

        all_df = pd.DataFrame()
        for (symbol, exchange) in comex_symbols:
            contract = Future(symbol=symbol, exchange=exchange, currency='USD')
            details = self.ib.reqContractDetails(contract)
            if details:
                df_contracts = get_cleaned_comex_contracts(details)

                all_df = pd.concat([all_df, df_contracts])
            else:
                print(f"未找到品种 {symbol} 的合约信息。")

        all_df_con = all_df[['ib_symbol', 'ib_con_id', 'exchange']].to_dict('records')
        ib_symbol_contract_map = {item['ib_symbol']: item for item in all_df_con if item['ib_symbol'] in ib_symbols}
        all_df['交割日期北京'] = pd.to_datetime(all_df['交割日期北京'])
        all_df = all_df[all_df['交割日期北京'] >= pd.Timestamp.now(tz='Asia/Shanghai')]
        all_df = all_df[all_df['交割日期北京'] <= pd.Timestamp.now(tz='Asia/Shanghai') + pd.Timedelta(days=200)].reset_index(drop=True)
        # all_df = all_df.groupby('合约乘数').tail(3)
        for alias, alias_cfg in self.data_cfg.items():
            contract_cfg0 = ib_symbol_contract_map[alias_cfg.get('ib_symbol')]

            symbol0 = contract_cfg0.get('ib_symbol')
            conId0 = contract_cfg0.get('ib_con_id')
            exchange0 = contract_cfg0.get('exchange')
            self.contract_map[alias] = Future(
                                                symbol=symbol0,
                                                conId=conId0,
                                                exchange=exchange0,
                                                currency='USD',
                                            )

        all_df = all_df.reset_index(drop=True)
        all_df = all_df.apply(lambda x: x.astype(str), axis=0)
        logger.success(f"已获取所有合约信息")
        all_df.to_csv(f"ib_all_contracts.csv", index=False)

        return all_df

    def sub_kline_by_invs(self, symbol, sub_cfg):
        """
        sub_cfg: 新结构下的 kline 列表，形如 [("15 mins","15 D"), ("30 mins","30 D")]
                  元组 = (barSizeSetting, durationStr)
        """
        contract = self.contract_map[symbol]
        whatToShow = 'TRADES'

        if symbol not in self.bars_inv:
            self.bars_inv[symbol] = {}
        if symbol not in self.bars_inv_one:
            self.bars_inv_one[symbol] = {}
        if symbol not in self.bars_inv_reqId:
            self.bars_inv_reqId[symbol] = {}

        for bar_size, duration_str in sub_cfg:
            # 周期之间也留出 0.2 秒安全间隔
            self.ib.sleep(0.2)
            inv0 = bar_size_to_inv(bar_size)  # 映射成紧凑 inv，如 "15min"

            try:
                logger.info(f"正在向 IB 请求长连接 K 线: {symbol} {inv0} (barSize={bar_size}, duration={duration_str})...")
                bar_list = self.ib.reqHistoricalData(
                    contract,
                    barSizeSetting=bar_size,
                    durationStr=duration_str,
                    whatToShow=whatToShow,
                    formatDate=2,
                    useRTH=False,
                    endDateTime='',
                    keepUpToDate=True,
                    timeout=30  # 长连接首次拉历史可以给到 30 秒超时
                )
                self.bars_inv[symbol][inv0] = bar_list
                self.bars_inv_one[symbol][inv0] = bar_list
                self.bars_inv_reqId[symbol][inv0] = bar_list.reqId

                if bar_list:
                    logger.info(f"成功订阅 K 线 {symbol} {inv0} | 初始历史条数: {len(bar_list)} bars_inv_reqId:{bar_list.reqId}")
                else:
                    logger.warning(f"订阅 K 线 {symbol} {inv0} 成功，但 IB 未返回初始历史数据")
            except Exception as e:
                logger.error(f"品种 {symbol} 周期 {inv0} 订阅失败: {e}")
                self.bars_inv[symbol][inv0] = []

    def get_realtime_kline_by_invs(self, symbol, sub_cfg):
        contract = self.contract_map[symbol]
        whatToShow = 'TRADES'
        if symbol not in self.bars_inv_one:
            self.bars_inv_one[symbol] = {}

        for inv0, subinfo in sub_cfg.items():
            inv_whatToShow = subinfo.get('whatToShow', whatToShow)
            duration_str = subinfo.get('durationStr', '15 D')
            bar_size_setting = subinfo.get('barSizeSetting', '15 mins')

            # 稍微放大一点限频，防止短时间内高频轰炸
            self.ib.sleep(0.2)

            try:
                # 调大原生的超时阈值至 15 秒，确保 15D 数据不会由于网络卡顿而轻易丢弃返回空数据
                bar_list = self.ib.reqHistoricalData(
                    contract=contract,
                    durationStr=duration_str,
                    barSizeSetting=bar_size_setting,
                    whatToShow=inv_whatToShow,
                    formatDate=2,
                    useRTH=False,
                    endDateTime='',
                    keepUpToDate=False,
                    timeout=15
                )
                self.bars_inv_one[symbol][inv0] = bar_list
                logger.info(f"成功获取K线 {symbol} {inv0} | 数量: {len(bar_list)} | whatToShow={inv_whatToShow}")
            except Exception as e:
                logger.error(f"获取一次性：K线 {symbol} {inv0} 失败: {e}")
                self.bars_inv_one[symbol][inv0] = []

    def check_kline_inv(self, time_check_dict):
        symbol_list = [symbol for symbol in self.bars_inv.keys()]
        run_key = check_time_in(symbol_list, time_check_dict)

        try:
            for symbol, inv_dict in self.bars_inv.items():
                if not run_key[symbol]:
                    logger.warning(f'{symbol}:当前休市：{time_check_dict.get(symbol, [])}')
                    continue
                for inv, bars in inv_dict.items():
                    reqId0 = self.bars_inv_reqId[symbol][inv]
                    if not bars:
                        logger.error(f"K线超时,为空 {symbol} {inv}，自动重订阅")
                        self.ib.client.cancelHistoricalData(reqId0)
                        self.ib.sleep(1)
                        self.sub_kline_by_invs(symbol, self.data_cfg[symbol]['kline'])
                        continue
                    logger.info(rf"最后一个kline：{bars[-1:]}")
                    last_bar_time = pd.to_datetime(bars[-1].date, utc=True)
                    now = pd.to_datetime(time.time(), unit='s', utc=True)
                    diff = now - last_bar_time

                    if pd.Timedelta(diff) > pd.Timedelta(inv):
                        logger.error(f"K线超时 {symbol} {inv}，自动重订阅")
                        self.ib.client.cancelHistoricalData(reqId0)
                        self.ib.sleep(1)
                        self.sub_kline_by_invs(symbol, self.data_cfg[symbol]['kline'])
            return True
        except Exception as e:
            logger.error(f"K线检查异常: {e}")
            return False


# ==================== 核心：初始化每个品种的 RdsQueue ====================
def init_symbol_queues(ib_cfg):
    global redis_cli, tick_queue_dict
    data_symbol_cfg = ib_cfg["data_symbol_cfg"]
    tick_queue_dict = {}
    local_ib_symbol_map = {}

    for alias, alias_cfg in data_symbol_cfg.items():
        ib_symbol = alias_cfg['ib_symbol']
        local_ib_symbol_map[alias] = ib_symbol
        tick_queue_dict[alias] = RdsQueue(
                            name=f"ib_tick:{ib_symbol}",
                            max_length=10000,
                            redis=redis_cli
                        )
    logger.info(f"初始化 {len(tick_queue_dict)} 个品种 Tick 队列完成")

# ==================== 1. Tick 推送到 对应 symbol 的 RdsQueue ====================
def push_tick_to_symbol_queue(ibh, ib_cfg):
    global redis_cli, kline_generator
    check_tick_time_s = ib_cfg.get("check_tick_time_s", 60)
    time_check_dict = build_time_check_dict(ib_cfg.get("data_symbol_cfg", {}))
    tick_sub_dict = build_tick_sub_dict(ib_cfg.get("data_symbol_cfg", {}))
    local_ib_symbol_map = ibh.local_ib_symbol_map

    try:
        if not redis_cli.ping():
            logger.error("Redis 连接断开！")
            return
    except:
        logger.error("Redis ping 失败！")
        return

    symbol_list = [symbol for symbol in ibh.data_cfg]
    run_key = check_time_in(symbol_list, time_check_dict)
    symbol_tick_list_done =[]
    for symbol in symbol_list:
        if not tick_sub_dict.get(symbol):
            # logger.warning(f'{symbol}:tick-未订阅')
            continue
        symbol_time_in_run = run_key.get(symbol, 1)
        if not symbol_time_in_run:
            logger.warning(f'{symbol}:当前休市：{time_check_dict.get(symbol, [])}')
            continue

        try:
            tick = ibh.tickers.get(symbol)
            ibh.ib.sleep(0.01)  # 微小让渡，保持事件循环顺畅
            if not tick or not tick.timestamp:
                err = f"【IB行情异常】{symbol} Ticker 数据无效/timestamp为空"
                logger.error(err)
                feishu_info_to_show(err, err_info=True)
                continue

            bid = float(tick.bid) if isinstance(tick.bid, (float, int)) else None
            ask = float(tick.ask) if isinstance(tick.ask, (float, int)) else None
            if bid is None or ask is None or bid <= 0 or ask <= 0:
                err = f"【IB行情异常】{symbol} 无效的买卖盘价格！bid={bid}, ask={ask}"
                logger.error(err)
                feishu_info_to_show(err, err_info=True)
                continue

            bid = round(bid, 6)
            ask = round(ask, 6)

            # 【修复 1】：调整顺序，先计算时间戳，再驱动 K 线合成
            tick_ts = float(tick.timestamp) * 1000
            ts = int(str(tick_ts)[:13])

            # 推荐利用买卖中价或 bid 价驱动 K 线本地合成
            last_price = round((bid + ask) / 2.0, 6) if (bid and ask) else bid
            if kline_generator and last_price:
                kline_generator.update_with_tick(symbol, ts, last_price, volume=1.0)
            ib_symbol = local_ib_symbol_map.get(symbol)

            data = {
                    "symbol": ib_symbol,
                    "timestamp": ts,
                    "bid": bid,
                    "ask": ask,
                    "now_ms": int(time.time() * 1000),
                    "raw_timestamp": ts,
                    "datetime": pd.to_datetime(ts, unit='ms').strftime('%Y-%m-%d %H:%M:%S.%f'),
                    "source": "ib",
                }

            q = tick_queue_dict.get(symbol)
            if q:
                q.push(orjson.dumps(data))
                logger.debug(f"Tick 已更新 => {symbol}")
                symbol_tick_list_done.append(symbol)

            current_ts = time.time() * 1000
            time_diff = current_ts - tick_ts
            if time_diff > check_tick_time_s * 1000:
                err = f"【IB-数据端】{symbol} 超过 {check_tick_time_s} 秒未更新！时差：{int(time_diff)} :ms\ntick:{tick.bid}, {tick.ask}"
                logger.error(err)

        except Exception as e:
            err_msg = f"【IB-数据端--行情异常】{symbol} 获取Tick失败：{str(e)}\n{traceback.format_exc()}"
            logger.error(err_msg)
            feishu_info_to_show(err_msg, err_info=True)
            continue
    if symbol_tick_list_done:
        logger.info(f'当前 tick 数据已经更新完成。done>:{symbol_tick_list_done}')


# ==================== 2. K线 推送到 Redis HASH ====================
def push_kline_to_redis_hash(ibh, ib_cfg):
    time_check_dict = build_time_check_dict(ib_cfg.get("data_symbol_cfg", {}))
    local_ib_symbol_map = ibh.local_ib_symbol_map
    try:
        if not redis_cli.ping():
            logger.error("Redis 连接断开！")
            return
    except:
        logger.error("Redis ping 失败！")
        return

    logger.success(f"开始处理 K 线融合发布...\n")
    symbol_list = [alias for alias, _ in ibh.data_cfg.items()]
    run_key = check_time_in(symbol_list, time_check_dict)

    for alias, cfg in ibh.data_cfg.items():
        ib_symbol = local_ib_symbol_map.get(alias)
        ibh.ib.sleep(0.05)
        kline_list = cfg.get('kline')
        if not kline_list:
            continue
        if not run_key.get(alias, 1):
            continue

        for bar_size, _duration in kline_list:
            inv = bar_size_to_inv(bar_size)  # "15 mins" -> "15min"
            try:

                ibh.ib.sleep(0.01)
                bars = ibh.bars_inv[alias].get(inv, [])
                if not bars or len(bars) == 0:
                    logger.error(f"【IB-kline 异常】{alias} 长连接原始 bars 为空，通知风控！！！必须处理！")
                    continue

                df = util.df(bars)
                df['candle_begin_time'] = pd.to_datetime(df['date'], utc=True)
                df['source'] = "ib"
                df = df[['candle_begin_time', 'open', 'high', 'low', 'close', 'volume','source']].dropna()

                max_time = df['candle_begin_time'].max()

                # 动态追加/校准最新未走完的实时 Bar 价格
                interval = pd.Timedelta(inv).total_seconds()
                now_bar_ts = int(time.time() // interval) * interval
                curr_bar_datetime = pd.to_datetime(now_bar_ts, unit='s', utc=True)
                if curr_bar_datetime not in df['candle_begin_time'].unique():
                    bars_1 = ibh.bars_inv_one.get(alias, {}).get(inv, [])
                    if bars_1 and len(bars_1) > 0:
                        df1 = util.df(bars_1)
                        df1['candle_begin_time'] = pd.to_datetime(df1['date'], utc=True)
                        df1['source'] = "ib_one"
                        df1 = df1[['candle_begin_time', 'open', 'high', 'low', 'close', 'volume','source']].dropna()
                        df1 = df1[df1['candle_begin_time'] >= max_time]
                        df = pd.concat([df, df1], axis=0)

                    # 【核心逻辑修正】：完美提取本地 K 线生成器生成的最新切片并执行“补漏融合”
                    if kline_generator and alias in kline_generator.current_bars:
                        local_bar = kline_generator.current_bars[alias].get(inv)
                        if local_bar is not None:
                            local_df = pd.DataFrame([{
                                'candle_begin_time': pd.to_datetime(local_bar.date, utc=True),
                                'open': local_bar.open,
                                'high': local_bar.high,
                                'low': local_bar.low,
                                'close': local_bar.close,
                                'volume': local_bar.volume,

                            }])
                            local_df['source'] = "ib_generator"
                            local_df = local_df[['candle_begin_time', 'open', 'high', 'low', 'close', 'volume', 'source']].dropna()
                            local_df = local_df[local_df['candle_begin_time'] >= max_time]

                            df = pd.concat([df, local_df], axis=0)
                        df = df.drop_duplicates(['candle_begin_time'], keep='last')
                        df.sort_values(by='candle_begin_time', ascending=True, inplace=True)

                df = df.drop_duplicates(['candle_begin_time'], keep='last')
                df.sort_values(by='candle_begin_time', ascending=True, inplace=True)
                df = trans_time_left(df, inv, time_col="candle_begin_time")
                df_json = df.to_json(orient="records", date_format="iso")
                hash_key = f"ib_kline:{inv}"
                redis_cli.hset(hash_key, ib_symbol, df_json)
                logger.success(f"K线已存入 {hash_key} => {alias}: {inv}\n{df.tail()}")

            except Exception as e:
                logger.error(f"{alias} {inv} K线融合异常: {e}\n{traceback.format_exc()}")


# ==================== 主循环 ====================
def ib_worker_rds(ib_cfg):
    global redis_cli, ibh, kline_generator

    # 从新结构提取周期集合：每个品种的 kline 列表中元组的 bar_size 经映射后汇合
    all_intervals = set()
    for alias, alias_cfg in ib_cfg.get("data_symbol_cfg", {}).items():
        kline_list = alias_cfg.get('kline') or []
        for bar_size, _duration in kline_list:
            all_intervals.add(bar_size_to_inv(bar_size))

    kline_generator = KlineGenerator(intervals=list(all_intervals))
    logger.info(f"K线本地生成器初始化完成，监控周期: {list(all_intervals)}")

    sleep_ms = ib_cfg.get("per_sleep_ms", 200)
    run_min = ib_cfg.get("per_run_min_set", 1)
    tq_s = ib_cfg.get("tq_second", 5)
    time_check_dict = build_time_check_dict(ib_cfg.get("data_symbol_cfg", {}))

    try:
        if not redis_cli.ping():
            logger.error("Redis 连接断开！")
            return
    except:
        logger.error("Redis ping 失败！")
        return

    init_symbol_queues(ib_cfg)
    is_ok, ibh = con_and_reconnect_ib(None, ib_cfg)
    if not is_ok:
        return

    df_all = ibh.get_contracts_main()
    # if redis_cli.ping():
    #     redis_cli.set(f"ib_all_contracts", df_all.to_json())

    push_tick_to_symbol_queue(ibh, ib_cfg)

    push_kline_to_redis_hash(ibh, ib_cfg)
    logger.success("IB行情服务已启动，双通道定时推送服务就绪")
    last_pushed_tick_second = -1  # 秒级锁：防止同一秒内重复推 Tick
    last_pushed_kline_minute = -1  # 分钟锁：防止同一分钟内重复推 Kline

    while True:
        # 1. 优先确保 Redis 连通性
        check_and_reconnect_redis()

        # 2. 检查并确保 IB 连通性
        is_ok, ibh = con_and_reconnect_ib(ibh, ib_cfg)
        if not is_ok:
            time.sleep(5)
            return 

        # 时钟步长微调与对齐
        ibh.ib.sleep(cal_sleep_until_next_interval(sleep_ms))

        # 【核心修正】：获取纯整数的秒数和分钟数，剔除浮点数带来的逻辑失效
        now_dt = datetime.now()
        current_minute = now_dt.minute
        current_second_int = now_dt.second  # 这是一个整型（0-59）

        # 用于窗口判定的浮点秒数（保持你原有逻辑的平滑度）
        current_second_float = time.time() % 60

        # -------------------------- 边界每秒推 Tick --------------------------
        tick_run_con = (current_second_float > (60 - tq_s + 2)) | (current_second_float < tq_s + 2)
        tick_run_con &= (current_second_int != last_pushed_tick_second)

        if tick_run_con:
            try:
                push_tick_to_symbol_queue(ibh, ib_cfg)
            except Exception as e:
                logger.error(f"推送 Tick 发生未捕获异常: {e}")
            finally:
                last_pushed_tick_second = current_second_int  # 锁死当前秒

        # -------------------------- 每 1 分钟同步推 Kline（加上分钟锁） --------------------------
        is_kline_time = check_target_time_pro(inv='min', target_minutes=list(range(0, 60, run_min)), tq_seconds=tq_s)
        # 只有到了时间，且“当前这一分钟还没推过”才允许进入
        if is_kline_time and (current_minute != last_pushed_kline_minute):
            try:
                ibh.check_kline_inv(time_check_dict)
                logger.info(f"【IB-数据端-Kline】触发双通道 K 线发布 | 当前时刻: {current_minute} 分")
                push_kline_to_redis_hash(ibh, ib_cfg)
                last_pushed_kline_minute = current_minute  # 锁死当前分钟，2秒窗口内绝不二次触发
            except Exception as e:
                logger.error(f"推送 Kline 发生未捕获异常: {e}")

        # 每小时定时更新合约信息
        if check_target_time_pro(inv='hour', target_minutes=[17], tq_seconds=tq_s * 5):
            try:
                df_all = ibh.get_contracts_main()
                # if redis_cli and redis_cli.ping():
                #     redis_cli.set(f"ib_all_contracts", df_all.to_json())
            except Exception as e:
                logger.error(f"每小时更新合约发生异常: {e}")


# ==================== 初始化 ====================
ib_cfg = init_config('ib_data_cfg.yaml')

# 日志
log_cfg = ib_cfg.get("log_cfg", {})
logger.remove()
if log_cfg.get("sink") == "log":
    log_path = log_cfg["sink"]
    os.makedirs(log_path, exist_ok=True)
    log_cfg["sink"] = os.path.join(log_path, ib_cfg.get('name') + '.log')
logger.add(**log_cfg)
logger.add(sys.stderr, level="INFO")

# Redis
risk_data_rds_cfg = ib_cfg.get('risk_data_rds_cfg')
risk_data_redis_client = redis.StrictRedis(**risk_data_rds_cfg)
redis_cli = redis.Redis(**ib_cfg.get("rds_cfg", {}))
# ==================== 入口 ====================
def run_main():
    logger.info('========== IB 行情数据服务启动 ==========')
    while True:
        try:
            ib_worker_rds(ib_cfg)
        except Exception as e:
            logger.error(f"主程序异常: {e}\n{traceback.format_exc()}")
            time.sleep(10)


if __name__ == "__main__":
    try:
        run_main()
    except KeyboardInterrupt:
        graceful_shutdown()
    except Exception as e:
        logger.error(f"程序崩溃: {e}")
        graceful_shutdown()

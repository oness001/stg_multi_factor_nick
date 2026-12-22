
import time,os
import traceback
from typing import Dict, List, Optional, Any, Callable

import pandas as pd
from loguru import logger
from dataclasses import dataclass, field
pd.set_option('mode.chained_assignment', None)  # 直接屏蔽警告（安全、不影响运行）
pd.options.mode.copy_on_write = False
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 9999)
pd.set_option('mode.chained_assignment', None)  # 禁用链式赋值警告
import warnings

warnings.filterwarnings("ignore")  # 全局屏蔽所有警告

# Tiger API检查
TIGER_AVAILABLE = False
try:
    from tigeropen.tiger_open_config import TigerOpenClientConfig
    from tigeropen.common.consts import Language, Market
    from tigeropen.quote.quote_client import QuoteClient
    from tigeropen.trade.trade_client import TradeClient
    from tigeropen.trade.domain.order import Order
    from tigeropen.push.push_client import PushClient
    from tigeropen.common.exceptions import ApiException
    TIGER_AVAILABLE = True
except ImportError:
    TIGER_AVAILABLE = False
    logger.warning("Tiger API未安装，请先安装: pip install tigeropen")


@dataclass
class QuoteData:
    """行情数据"""
    symbol: str
    price: float
    bid_price: float = 0.0
    ask_price: float = 0.0
    bid_volume: int = 0
    ask_volume: int = 0
    volume: int = 0
    high: float = 0.0
    low: float = 0.0
    open_price: float = 0.0
    timestamp: int = 0


@dataclass
class AccountInfo:
    """账户信息"""
    account_id: str
    balance: float
    available: float
    frozen: float = 0.0


@dataclass
class PositionInfo:
    """持仓信息"""
    symbol: str
    quantity: int
    market: str = "US"
    avg_price: float = 0.0
    unrealized_pnl: float = 0.0


@dataclass
class OrderInfo:
    """订单信息"""
    order_id: str
    symbol: str
    action: str  # BUY/SELL
    order_type: str  # LMT/MKT
    quantity: int
    limit_price: float = 0.0
    status: str = ""
    filled_qty: int = 0
    avg_fill_price: float = 0.0


@dataclass
class TradeSignal:
    """交易信号"""
    symbol: str
    action: str  # BUY/SELL
    quantity: int
    price: float = 0.0
    signal_type: str = "LMT"  # LMT/MKT


class TigerTradeInterface:
    """老虎证券交易接口"""

    def __init__(self, config: Dict):
        """
        初始化接口
        :param config: 配置字典
        """
        self.config = config
        self.tiger_id = config.get('tiger_id', '')
        self.account = config.get('account', '')
        self.token = config.get('token', '')
        self.private_key = config.get('private_key', '')
        self.environment = config.get('environment', 'production')
        self.token_path = config.get('token_path', '')
        self.connected = False
        self.quote_connected = False
        self.trade_connected = False
        self.push_connected = False

        # API客户端
        self.client_config = None
        self.quote_client = None
        self.trade_client = None
        self.push_client = None

        # 缓存
        self.quotes: Dict[str, QuoteData] = {}
        self.positions: Dict[str, PositionInfo] = {}
        self.orders: Dict[str, OrderInfo] = {}
        self.account_info: Optional[AccountInfo] = None

        # 回调函数
        self.quote_callback: Optional[Callable] = None
        self.order_callback: Optional[Callable] = None
        self.trade_callback: Optional[Callable] = None

        # 运行控制
        self.running = False
        self.init_client_config()



    def init_client_config(self):
        """初始化客户端配置"""
        # 新版Tiger API无sandbox_debug参数
        self.client_config = TigerOpenClientConfig(props_path=self.token_path)
        if self.token:
            self.client_config._token = self.token

        self.client_config.private_key = self.private_key
        self.client_config.tiger_id = self.tiger_id
        self.client_config.account = self.account
        self.client_config.language = "zh_CN"
        self.client_config.license = 'TBSG'

    def connect(self) -> bool:
        """连接Tiger API"""
        if not TIGER_AVAILABLE:
            logger.error("Tiger API未安装")
            return False

        try:
            # 初始化配置
            self.client_config.private_key = self.private_key
            self.client_config.tiger_id = self.tiger_id
            self.client_config.account = self.account
            self.client_config.language = Language.zh_CN
            self.client_config.license = 'TBHK'  # license info
            # 机构账户，添加用户密钥
            logger.info(f"连接Tiger API - 账户: {self.account}")

            # 连接行情
            self._connect_quote()
            #
            # # 连接交易
            # self._connect_trade()

            # # 连接推送
            # self._connect_push()

            self.connected = True
            logger.success("Tiger API连接成功")
            return True

        except Exception as e:
            logger.error(f"连接失败: {e}")
            logger.error(f"连接失败: {traceback.format_exc()}")
            return False

    def _connect_quote(self):
        """连接行情接口"""
        try:
            self.quote_client = QuoteClient(self.client_config)
            self.quote_connected = True
            logger.success("行情接口连接成功")
        except Exception as e:
            logger.error(f"行情接口连接失败: {e}")

    def _connect_trade(self):
        """连接交易接口"""
        try:
            self.trade_client = TradeClient(self.client_config)
            self.trade_connected = True
            logger.success("交易接口连接成功")

            # 初始查询
            self.query_account()
            self.query_position()

        except Exception as e:
            logger.error(f"交易接口连接失败: {e}")

    def _connect_push(self):
        """连接推送接口"""
        try:
            if not hasattr(self.client_config, 'socket_host_port'):
                logger.warning("推送配置不可用")
                return

            protocol, host, port = self.client_config.socket_host_port
            self.push_client = PushClient(host, port, protocol == "ssl")

            # 设置回调
            self.push_client.quote_changed = self._on_quote_change
            self.push_client.asset_changed = self._on_asset_change
            self.push_client.position_changed = self._on_position_change
            self.push_client.order_changed = self._on_order_change

            # 连接
            self.push_client.connect(self.tiger_id, self.private_key)
            self.push_connected = True

            # 订阅推送
            self.push_client.subscribe_asset()
            self.push_client.subscribe_position()
            self.push_client.subscribe_order()

            logger.success("推送接口连接成功")

        except Exception as e:
            logger.error(f"推送接口连接失败: {e}")

    def subscribe_quotes(self, symbols: List[str]) -> bool:
        """订阅行情"""
        if not self.quote_client:
            logger.error("行情客户端未连接")
            return False

        try:
            if self.push_client and self.push_connected:
                self.push_client.subscribe_quote(symbols)
                logger.success(f"订阅行情: {symbols}")
                return True
            else:
                logger.warning("推送未连接，使用轮询方式获取行情")
                return False
        except Exception as e:
            logger.error(f"订阅行情失败: {e}")
            return False

    def get_depth_quote(self, symbol: str) -> Optional[QuoteData]:
        """获取行情（轮询）"""
        if not self.quote_client:
            return None

        try:
            # 获取实时行情
            quotes = self.quote_client.get_depth_quote([symbol],'US')

            if quotes and len(quotes) > 0:
                q = quotes[0]
                return QuoteData(
                    symbol=symbol,
                    price=getattr(q, 'latest_price', 0),
                    bid_price=getattr(q, 'bid_price', 0),
                    ask_price=getattr(q, 'ask_price', 0),
                    bid_volume=getattr(q, 'bid_size', 0),
                    ask_volume=getattr(q, 'ask_size', 0),
                    volume=getattr(q, 'volume', 0),
                    high=getattr(q, 'high', 0),
                    low=getattr(q, 'low', 0),
                    open_price=getattr(q, 'open', 0),
                    timestamp=int(time.time() * 1000)
                )
        except Exception as e:
            logger.error(f"获取行情失败: {e}")

        return None
    def get_quote_permission(self):
        permissions = self.quote_client.grab_quote_permission()
        return permissions

        # 输出list类型的行情权限权限列表
        print(permissions)
    def send_order(self, signal: TradeSignal) -> Optional[str]:
        """发送订单"""
        if not self.trade_client:
            logger.error("交易客户端未连接")
            return None

        try:
            # 创建Tiger订单
            order = Order(
                account=self.account,
                symbol=signal.symbol,
                action=signal.action,
                order_type=signal.signal_type,
                quantity=signal.quantity
            )

            if signal.signal_type == "LMT" and signal.price > 0:
                order.limit_price = signal.price

            # 发送订单
            result = self.trade_client.place_order(order)

            if result:
                order_id = getattr(result, 'id', '')
                logger.success(f"订单发送成功: {signal.symbol} {signal.action} {signal.quantity} @ {signal.price}")

                # 缓存订单
                order_info = OrderInfo(
                    order_id=order_id,
                    symbol=signal.symbol,
                    action=signal.action,
                    order_type=signal.signal_type,
                    quantity=signal.quantity,
                    limit_price=signal.price,
                    status="PENDING"
                )
                self.orders[order_id] = order_info

                return order_id
            else:
                logger.error("订单发送失败")
                return None

        except Exception as e:
            logger.error(f"发送订单异常: {e}")
            return None

    def cancel_order(self, order_id: str) -> bool:
        """撤销订单"""
        if not self.trade_client:
            return False

        try:
            result = self.trade_client.cancel_order(order_id)

            if result:
                logger.success(f"撤单成功: {order_id}")
                return True
            else:
                logger.error(f"撤单失败: {order_id}")
                return False

        except Exception as e:
            logger.error(f"撤单异常: {e}")
            return False

    def query_account(self) -> Optional[AccountInfo]:
        """查询账户"""
        if not self.trade_client:
            return None

        try:
            assets = self.trade_client.get_assets()

            if assets and len(assets) > 0:
                asset = assets[0]
                summary = getattr(asset, 'summary', None)

                balance = 0.0
                available = 0.0

                if summary:
                    balance = float(getattr(summary, 'net_liquidation', 0))
                    available = float(getattr(summary, 'total_cash', 0))

                self.account_info = AccountInfo(
                    account_id=self.account,
                    balance=balance,
                    available=available
                )

                logger.info(f"账户: 余额=${balance:.2f}, 可用=${available:.2f}")
                return self.account_info

        except Exception as e:
            logger.error(f"查询账户失败: {traceback.format_exception(e)}")

        return None

    def query_position(self) -> List[PositionInfo]:
        """查询持仓"""
        if not self.trade_client:
            return []

        positions = []

        try:
            result = self.trade_client.get_positions()

            if result:
                for pos in result:
                    quantity = getattr(pos, 'quantity', 0)
                    if quantity == 0:
                        continue

                    pos_info = PositionInfo(
                        symbol=getattr(pos, 'symbol', ''),
                        quantity=int(quantity),
                        market=getattr(pos, 'market', 'US'),
                        avg_price=float(getattr(pos, 'average_cost', 0)),
                        unrealized_pnl=float(getattr(pos, 'unrealized_pnl', 0))
                    )
                    positions.append(pos_info)
                    self.positions[pos_info.symbol] = pos_info

                logger.info(f"持仓数量: {len(positions)}")

        except Exception as e:
            logger.error(f"查询持仓失败: {e}")

        return positions

    def query_orders(self) -> List[OrderInfo]:
        """查询订单"""
        if not self.trade_client:
            return []

        orders = []

        try:
            result = self.trade_client.get_open_orders()

            if result:
                for order in result:
                    order_info = OrderInfo(
                        order_id=getattr(order, 'id', ''),
                        symbol=getattr(order, 'symbol', ''),
                        action=getattr(order, 'action', ''),
                        order_type=getattr(order, 'order_type', ''),
                        quantity=int(getattr(order, 'total_quantity', 0)),
                        limit_price=float(getattr(order, 'limit_price', 0)),
                        status=getattr(order, 'status', ''),
                        filled_qty=int(getattr(order, 'filled_quantity', 0)),
                        avg_fill_price=float(getattr(order, 'avg_fill_price', 0))
                    )
                    orders.append(order_info)
                    self.orders[order_info.order_id] = order_info

        except Exception as e:
            logger.error(f"查询订单失败: {e}")

        return orders

    # 推送回调
    def _on_quote_change(self, symbol: str, data: list, trading: bool):
        """行情推送回调"""
        try:
            for item in data:
                if isinstance(item, dict):
                    quote = QuoteData(
                        symbol=symbol,
                        price=float(item.get('latestPrice', 0)),
                        bid_price=float(item.get('bidPrice', 0)),
                        ask_price=float(item.get('askPrice', 0)),
                        bid_volume=int(item.get('bidSize', 0)),
                        ask_volume=int(item.get('askSize', 0)),
                        volume=int(item.get('volume', 0)),
                        high=float(item.get('high', 0)),
                        low=float(item.get('low', 0)),
                        open_price=float(item.get('open', 0)),
                        timestamp=int(time.time() * 1000)
                    )
                    self.quotes[symbol] = quote

                    if self.quote_callback:
                        self.quote_callback(quote)

        except Exception as e:
            logger.error(f"行情推送处理失败: {e}")

    def _on_asset_change(self, account: str, data: list):
        """资产推送回调"""
        logger.info(f"资产变化推送: {account}")
        self.query_account()

    def _on_position_change(self, account: str, data: list):
        """持仓推送回调"""
        logger.info(f"持仓变化推送: {account}")
        self.query_position()

    def _on_order_change(self, account: str, data: list):
        """订单推送回调"""
        try:
            for order_data in data:
                if isinstance(order_data, dict):
                    order_id = order_data.get('id', '')
                    if not order_id:
                        continue

                    order_info = OrderInfo(
                        order_id=order_id,
                        symbol=order_data.get('symbol', ''),
                        action=order_data.get('action', ''),
                        order_type=order_data.get('orderType', ''),
                        quantity=int(order_data.get('totalQuantity', 0)),
                        limit_price=float(order_data.get('limitPrice', 0)),
                        status=order_data.get('status', ''),
                        filled_qty=int(order_data.get('filledQuantity', 0)),
                        avg_fill_price=float(order_data.get('avgFillPrice', 0))
                    )
                    self.orders[order_id] = order_info

                    if self.order_callback:
                        self.order_callback(order_info)

                    # 如果有成交，触发交易回调
                    if order_info.filled_qty > 0 and self.trade_callback:
                        self.trade_callback(order_info)

        except Exception as e:
            logger.error(f"订单推送处理失败: {e}")

    def set_callbacks(self, quote_callback=None, order_callback=None, trade_callback=None):
        """设置回调函数"""
        if quote_callback:
            self.quote_callback = quote_callback
        if order_callback:
            self.order_callback = order_callback
        if trade_callback:
            self.trade_callback = trade_callback

    def close(self):
        """关闭连接"""
        self.running = False

        if self.quote_client:
            try:
                self.quote_client.close()
            except:
                pass

        if self.trade_client:
            try:
                self.trade_client.close()
            except:
                pass

        if self.push_client:
            try:
                self.push_client.close()
            except:
                pass

        logger.info("Tiger接口已关闭")

    def __enter__(self):
        """上下文管理器入口"""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.close()


# 装饰器：方便调度使用
def tiger_trade(config: Dict):
    """老虎交易装饰器"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            with TigerTradeInterface(config) as tiger:
                return func(tiger, *args, **kwargs)
        return wrapper
    return decorator


import pandas as pd
from typing import Optional


def get_long_term_future_bars(quote_client, contract_code: str, period: str,
                              begin_time: str, end_time: str,
                              page_limit: int = 1000) -> pd.DataFrame:
    all_bars = []
    page_token = None
    page_num = 1

    while True:
        print(f"正在获取第 {page_num} 页数据...")

        # 关键修改：只有第一页传入时间参数，后续分页只传page_token
        if page_token is None:
            # 第一次请求：传入完整时间范围
            df = quote_client.get_future_bars(
                identifiers=contract_code,
                period=period,
                begin_time=begin_time,
                end_time=end_time,
                limit=page_limit,
                page_token=page_token
            )
        else:
            # 后续请求：只传page_token，不要传begin_time/end_time
            df = quote_client.get_future_bars(
                identifiers=contract_code,
                period=period,
                limit=page_limit,
                page_token=page_token
            )

        if df is None or df.empty:
            print("未获取到数据，停止分页")
            break

        all_bars.append(df)
        print(f"第 {page_num} 页获取到 {len(df)} 条数据")

        # 检查是否有下一页
        if 'next_page_token' in df.columns and not df.empty:
            next_token = df.iloc[0]['next_page_token']
            if next_token and pd.notna(next_token) and str(next_token).strip():
                page_token = next_token
                page_num += 1
            else:
                print("没有下一页了")
                break
        else:
            break

    if all_bars:
        result = pd.concat(all_bars, ignore_index=True)
        print(f"总计获取 {len(result)} 条K线数据，共 {page_num} 页")
        return result
    return pd.DataFrame()
# 快速测试函数
def test_tiger_interface( period = '15min', config={}):
    tiger = TigerTradeInterface(config)
    base_dir = config.get('base_dir', rf'D:\贵金属_data')
    end_date = config.get('end_date', '2028-1-1 05:00:00')
    all_code_ids = config.get('all_code_ids', [])
    print(f"开始获取数据：{end_date}")
    print(f"所有合约代码：{all_code_ids}")

    # 连接
    if not tiger.connect():
        print("连接失败")
        return

    def gethisdata(tiger,symbol="GCmain",period='15min',end_date='2026-1-1 05:00:00',start_date=None):
        import random
        if start_date :
            alldf = tiger.quote_client.get_future_bars(symbol,end_time=int(pd.to_datetime(start_date, utc=True).timestamp())*1000, period=period, limit=1000)
        else:
            alldf = tiger.quote_client.get_future_bars(symbol, period=period, limit=1000)

        alldf['candle_begin_time'] = pd.to_datetime(alldf['time'], unit='ms',utc=True)
        et = alldf['time'].iloc[-1]

        while True:
            df = tiger.quote_client.get_future_bars(symbol,end_time=int(et), period=period, limit=1000)
            df['candle_begin_time'] = pd.to_datetime(df['time'], unit='ms',utc=True)
            print(df.head(2))
            print(df.tail(2))

            alldf  =  pd.concat([alldf,df])
            time.sleep(random.randint(10, 35)/10)
            et = df['time'].iloc[-2]
            if df['candle_begin_time'].iloc[-2] <= pd.to_datetime(end_date, utc=True):
                break

        alldf = alldf[~alldf['open'].isna()]
        alldf = alldf[~alldf['volume'].isna()]
        alldf.drop_duplicates(subset='candle_begin_time',keep='last', inplace=True)
        alldf.sort_values('candle_begin_time', inplace=True)
        alldf['bj_time'] = alldf['candle_begin_time'] + pd.Timedelta(hours=8)
        alldf['bj_time'] = alldf['bj_time'].dt.strftime('%Y-%m-%d %H:%M:%S')
        alldf = alldf[['candle_begin_time','open','high','low','close','volume','bj_time']]
        alldf.reset_index(drop=True, inplace=True)



        return alldf


    for symbol in all_code_ids:

        print(symbol,period)
        os.makedirs(fr"{base_dir}\comex_{period}", exist_ok=True)
        save_path = rf"{base_dir}\comex_{period}\comex_{symbol}_{period}.csv"
        continue
        # 从现在开始
        alldf00 = gethisdata(tiger, symbol, period, end_date,None)

        alldf00.reset_index(drop=True, inplace=True)
        alldf00.to_csv(save_path,mode='a')

        alldf_local = pd.read_csv(save_path,usecols=['candle_begin_time', 'open', 'high', 'low', 'close', 'volume'])
        alldf_local = alldf_local[alldf_local['open'] != "open"]
        alldf_local = alldf_local[alldf_local['candle_begin_time'] != "candle_begin_time"]
        alldf_local['candle_begin_time'] = pd.to_datetime(alldf_local['candle_begin_time'], utc=True)


        alldf_local = alldf_local[alldf_local['open'] != "open"]
        alldf_local = alldf_local[alldf_local['candle_begin_time'] != "candle_begin_time"]
        alldf_local['candle_begin_time'] = pd.to_datetime(alldf_local['candle_begin_time'], utc=True)
        alldf_local['bj_time'] = alldf_local['candle_begin_time'] + pd.Timedelta(hours=8)
        alldf_local['bj_time'] = alldf_local['bj_time'].dt.strftime('%Y-%m-%d %H:%M:%S')
        alldf_local = alldf_local[['candle_begin_time', 'open', 'high', 'low', 'close', 'volume', 'bj_time']]
        alldf_local = alldf_local.drop_duplicates(subset='candle_begin_time',keep='last')
        alldf_local.sort_values('candle_begin_time', inplace=True)
        alldf_local = alldf_local[['candle_begin_time','open','high','low','close','volume','bj_time']]
        alldf_local.reset_index(drop=True, inplace=True)
        print(alldf_local.head(3))
        print(alldf_local.tail(3))
        alldf_local.to_csv(save_path,mode='w')
    else:
        # save_path = rf"{base_dir}\comex_{period}\comex_{symbol}_{period}.csv"

        alldf_local = pd.read_csv(save_path)
        alldf_local = alldf_local[alldf_local['open'] != "open"]
        alldf_local = alldf_local[alldf_local['candle_begin_time'] != "candle_begin_time"]

        alldf_local['candle_begin_time'] = pd.to_datetime(alldf_local['candle_begin_time'], utc=True)
        alldf_local.sort_values('candle_begin_time', inplace=True)

        alldf_local = alldf_local.resample(rule=period, on='candle_begin_time', label='left').agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        ).reset_index(drop=False)
        alldf_local.dropna(subset=["close"], inplace=True)
        alldf_local.sort_values('candle_begin_time', inplace=True)

        alldf_local.reset_index(drop=True, inplace=True)
        print(alldf_local.head(3))
        print(alldf_local.tail(3))
        alldf_local.to_csv(save_path,mode='w')





if __name__ == "__main__":
    config = {"download_name": "nick",
              "tiger_id": "20158212",
              "account": "21813030645894205",
              "token_path": "",
              "private_key": "MIICXgIBAAKBgQChcFaKPxbIrvkZdzipASWahzZT9ujrVFMOR1d52BIQuUvBeFmo4vSbFwxvI/BpNwdKn7P20HJp+CLxsmSFw5i/gqshlZUG5iwx3iD7mhXgZRhXTqQOoAW4pqY4ZUxd0ouJsFD5ZCOM9nl2K2soTc+4ABkHrKJUGaI1mbhtKd6ltwIDAQABAoGAEqjgZ9RI9uM6iZX9J5OpXAYa4nOckm7JttHKK5ws4l/4gKE/g8TPzwlH96SoyhCBOD/jVjjbsKHssBEVi1yDUBgtWZp/r5jArPczm/xwGYX+X8TfShvTfuVX0NE3Q0xv34OW6gf3WyTsbKtrDi6VKC0m9tTAtINj5A8wwTNxDaECQQDio6TJsLrl3ZVmxb7RuY2iitbJB5hdwqY7YZ0pTigV1vkZ8TaReOkKOfJ+ABI7aZzuIcrTfEwgtaUGeYtFeJ6RAkEAtlpcdZo21Jm2zAc3PRZEStpcWj/uS85ALvP3FtC83HeZfmYPTk+O2982FqqZ630pjtW/PYlYxh2wIycTxHyzxwJBAN3W2lUFpVuc0kF/q/EzVBzXE7hAs/aKshYLzT8CHqCKBNhM0GICXPFCmUaWIUKAdThuYU8zKn0V78tvq1A76dECQQCxPpGCSbwj16kjFZxuhvcoXqjHnD5udnJScRXpmkkIbkPG5ULZVmFAe+yiCX8EsyqyyDZThO3B29d5w6DmKmO/AkEAq5e9+mWt5+4KjcN5yAWfap5P+NcrHB7pJhftsQ/KIWePtr7csRfr3QClOVaMaxwDLFz2Mh8ZaZK4mscInGjzkg==",
              "token": "MTc5NTYwMjEyNDE3MiwxNzk4MTk0MTI0MTcybtqdnfKlH2d+11Byi7Tp2A==",
              "environment": "sandbox",
              "base_dir": r"D:\贵金属_data",
              "all_code_ids": ["SImain", "CLmain","GCmain",  "HGmain", "ZCmain", "ZSmain", "ZLmain", "ZMmain", "ZWmain"][:2],
              # "all_code_ids": ["GC2702", "GC2704"][1:],
              "end_date": '2026-01-01'
              }
    config = {"download_name": "zy",
              "tiger_id": "20158223",
              "account": "21227528568613620",
              "private_key": "MIICXQIBAAKBgQDBRZhUE9CCUvNLp96BE237cwcpMyEnr5L6vtgDMvJo4/0NMoshNPPCFFqj4WxN/qBrO4AUQ34hF/cX5pZTE0MeRwuHflUbFwXDYkK3XZ2oW+KytCcd/3vPMqQVyFq1/JF72BdbcaoXgQjugb7K66CKODQd2Dh7AK6F3UOYzsrbpwIDAQABAoGBALm2pB72Qz9Xcc1a6yVghChAabsfFFbMERG8XFkGlYRQvxH1ZVdtSGVPpaEftTBk4cTokbPm/sXR/28J9ZyyP6Si25tsedPBD4naDwDbyPEapUC3BdDUV8FQQLE6yO/DSqPpqIHpfbh6Qzf+oQJGQhl6quXGkae1gwpLS9fa8KpxAkEA/z7Avh/FgXBhl/eQSePYiR9GoAaRAjHCEmUKw+RVomG9PgR50XCDvSDYs+BA9ZEt4SAVcKvkm6BI4fwnjH8ESwJBAMHX7AMGyYTzpDVmML+7awI+O8qaMo4UgZnmh7buSdzjYSaII4vzB8by1RqCilq6dOYW4oDFlHzNIZjimN3mlJUCQBB8dCSTlsUyhgszwU0Ue2L38y7Y3brfjeJ0Rkq6z9EqMPf1gAzIEKpBmd2caXWzB9yXnurlH2Hx62M1TzSi65sCQBzlvY9t8ZjaYX58b4QFwpwg/vTjK+o2cGOrFExXFbfSRedioDn6zwv/o3lCQLHp3gd3Hekoi0xXoEyUa0mZWEkCQQC0BBfq3WRjDljCd9M/Zya/o9M2x5ECLNs5i9ygW4Gt+CmuDnHdd+h+SpIWzN3xXWErb/u2+L+7U/LqlRzUtNUS",
              "token": "MTc5NzU5OTU5MDM0MCwxODAwMTkxNTkwMzQwzTXlKAIxOjUhZS8PY5lBCA==",
              "environment": "sandbox",
              "base_dir": r"D:\贵金属_data",
              # "all_code_ids": ["GCmain", "SImain", "CLmain", "HGmain", "ZCmain", "ZSmain", "ZLmain", "ZMmain", "ZWmain"][:],
              "all_code_ids": ["UCmain","GC2608","GC2612","GC2702", "GC2704"][:1],
              "end_date": '2026-01-01'
              }



    for inv in ["5min","15min", "30min", "60min",  "1min", ][2:4]:
        test_tiger_interface(period=inv, config=config)

    exit()
    config = {"download_name": "nick",
              "tiger_id": "20158212",
              "account": "21813030645894205",
              "token_path": "",
              "private_key": "MIICXgIBAAKBgQChcFaKPxbIrvkZdzipASWahzZT9ujrVFMOR1d52BIQuUvBeFmo4vSbFwxvI/BpNwdKn7P20HJp+CLxsmSFw5i/gqshlZUG5iwx3iD7mhXgZRhXTqQOoAW4pqY4ZUxd0ouJsFD5ZCOM9nl2K2soTc+4ABkHrKJUGaI1mbhtKd6ltwIDAQABAoGAEqjgZ9RI9uM6iZX9J5OpXAYa4nOckm7JttHKK5ws4l/4gKE/g8TPzwlH96SoyhCBOD/jVjjbsKHssBEVi1yDUBgtWZp/r5jArPczm/xwGYX+X8TfShvTfuVX0NE3Q0xv34OW6gf3WyTsbKtrDi6VKC0m9tTAtINj5A8wwTNxDaECQQDio6TJsLrl3ZVmxb7RuY2iitbJB5hdwqY7YZ0pTigV1vkZ8TaReOkKOfJ+ABI7aZzuIcrTfEwgtaUGeYtFeJ6RAkEAtlpcdZo21Jm2zAc3PRZEStpcWj/uS85ALvP3FtC83HeZfmYPTk+O2982FqqZ630pjtW/PYlYxh2wIycTxHyzxwJBAN3W2lUFpVuc0kF/q/EzVBzXE7hAs/aKshYLzT8CHqCKBNhM0GICXPFCmUaWIUKAdThuYU8zKn0V78tvq1A76dECQQCxPpGCSbwj16kjFZxuhvcoXqjHnD5udnJScRXpmkkIbkPG5ULZVmFAe+yiCX8EsyqyyDZThO3B29d5w6DmKmO/AkEAq5e9+mWt5+4KjcN5yAWfap5P+NcrHB7pJhftsQ/KIWePtr7csRfr3QClOVaMaxwDLFz2Mh8ZaZK4mscInGjzkg==",
              "token": "MTc5NTYwMjEyNDE3MiwxNzk4MTk0MTI0MTcybtqdnfKlH2d+11Byi7Tp2A==",
              "environment": "sandbox",
              "base_dir": r"D:\贵金属_data",
              "all_code_ids": ["GCmain", "SImain", "CLmain", "HGmain", "ZCmain", "ZSmain", "ZLmain", "ZMmain", "ZWmain"][:],
              "end_date": '2026-11-25'
              }


    for inv in ["15min",  "30min", "60min","5min",][:]:
        test_tiger_interface(period = inv,config=config)

    exit()


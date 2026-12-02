import os, sys

import json
import orjson
import requests
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
# from loguru import logger
from logust import logger
from typing import Dict, Union, List, Tuple, Any
from importlib import import_module
os.chdir(os.path.dirname(os.path.abspath(__file__)))

pd.options.mode.copy_on_write = False
pd.set_option('mode.chained_assignment', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 9999)

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=FutureWarning, message="DataFrame.sum")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Degrees of freedom <= 0")
# sys.path.append(os.path.dirname(__file__))
global stg_cfg, data_redis_client, notify_queues, risk_data_rds_client
global all_df_pos, cfg_path
all_df_pos = {}
cfg_path = f'{os.path.dirname(__file__)}/stg_run_cfg_new.yaml'
pos_change_map = {
    'HGmain': 2,
    "CLmain": 2,
    "GCmain": 1,
    "SImain": 1,
    "NQmain": 1,
    "ESmain": 1,
    "ZSmain": 1,
    "ZLmain": 1,
    "ZWmain": 1,
    "ZMmain": 1,
}


# ==================== STG_Config 配置类 ====================
class STG_Config:

    def __init__(self):
        # 基础配置
        self.name = None
        self.TEST_KEY = None
        self.per_sleep_ms = None
        self.per_run_min_set = None
        self.tq_second = None
        self.kline_source = None
        self.tj_start_time = None
        # 飞书通知
        self.feishu_url = None
        self.feishu_url_err = None
        # 策略配置文件路径
        self.cl_cfg_path = None
        self.cl_opt_cfg_path = None
        # Redis 配置
        self.data_rds_cfg = None
        self.risk_data_rds_cfg = None

        # 通道名称
        self.broker_id_name = None
        self.channel_signal_name = None
        self.channel_tick_name = None
        self.cta_log_queue = None
        self.cta_error_log_queue = None
        self.cta_aim_position_name = None
        self.cta_signal_name = None
        self.cl_control_cfg_name = None
        self.cl_signal_order_name = None
        self.cal_pool_dir_path = ""
        self.html_dir = rf'html_save'
        # 日志配置

        self.log_cfg = None
        # 数据配置
        self.trade_symbol_cfg = None
        self.symbol_list = []
        self.symbol_invs = {}
        self.price_ratio_mapping = {}
        self.pos_change_map = {}
        self.timecheck_in_mapping = {}
        self.trade_symbol_mapping = {}
        self.tiger_symbol_mapping = {}
        self.ib_symbol_mapping = {}

        # 交易参数（默认值，可被 YAML 覆盖）
        self.FEES = 0.0004
        self.QUEUE_MAX_LENGTH = 1000
        self.CONTROL_SECONDS = 3
        self.TIME_OFFSET_SECONDS = 2

    @classmethod
    def load_from_yaml(cls, config_path: str = ''):
        """
        从 YAML 文件加载配置
        :param config_path: YAML 配置文件路径
        :return: STG_Config 实例
        """
        import yaml
        import os

        config = cls()
        abs_config_path = os.path.abspath(config_path)
        if not os.path.exists(abs_config_path):
            raise FileNotFoundError(f"配置文件不存在：{abs_config_path}")

        with open(abs_config_path, "r", encoding="utf-8") as f:
            yaml_data = yaml.safe_load(f)

        # 获取 cfgs 部分
        cfgs = yaml_data.copy()
        cfgs0 = cfgs['base_cfgs']

        # 基础配置项目
        config.name = cfgs0.get('name')
        config.TEST_KEY = cfgs0.get('test_mode')
        config.per_sleep_ms = cfgs0.get('per_sleep_ms')
        config.per_run_min_set = cfgs0.get('per_run_min_set')
        config.tq_second = cfgs0.get('tq_second', 5)
        config.kline_source = cfgs0.get('kline_source', 'ib')
        config.tj_start_time = cfgs0.get('tj_start_time')
        config.feishu_url = cfgs0.get('feishu_url')
        config.feishu_url_err = cfgs0.get('feishu_url_err')
        config.cl_cfg_path = cfgs0.get('cl_cfg_path')
        config.cl_opt_cfg_path = cfgs0.get('cl_opt_cfg_path')
        config.cal_pool_dir_path = cfgs0.get('cal_pool_dir_path')
        config.html_dir = cfgs0.get('html_dir',rf'.\html_save')

        # redis-channel-数据同步
        config.broker_id_name = cfgs0.get('broker_id_name')
        config.channel_signal_name = cfgs0.get('channel_signal_name')
        config.channel_tick_name = cfgs0.get('channel_tick_name')
        config.cta_log_queue = cfgs0.get('cta_log_queue')
        config.cta_error_log_queue = cfgs0.get('cta_error_log_queue')
        config.cta_aim_position_name = cfgs0.get('cta_aim_position_name')
        config.cta_signal_name = cfgs0.get('cta_signal_name')
        config.cl_control_cfg_name = cfgs0.get('cl_control_cfg_name')
        config.cl_signal_order_name = cfgs0.get('cl_signal_order_name')

        # 数据端redis配置
        config.data_rds_cfg = cfgs.get('data_rds_cfg', {})
        # 风控数据redis服务
        config.risk_data_rds_cfg = cfgs.get('risk_data_rds_cfg', {})
        # 日志配置
        config.log_cfg = cfgs.get('log_cfg', {})
        # 交易配置项目
        config.trade_symbol_cfg = cfgs.get('trade_symbol_cfg', {})

        config.symbol_list = list(config.trade_symbol_cfg.keys())
        config.symbol_invs = {k: v['kline'] for k, v in config.trade_symbol_cfg.items()}
        config.price_ratio_mapping = {k: v['price_ratio_mapping'] for k, v in config.trade_symbol_cfg.items()}
        config.pos_change_map = {k: v['pos_change_map'] for k, v in config.trade_symbol_cfg.items()}
        config.trade_symbol_mapping = {k: v['trade_symbol_mapping'] for k, v in config.trade_symbol_cfg.items()}
        config.timecheck_in_mapping = {k: v['timecheck_in'] for k, v in config.trade_symbol_cfg.items()}
        config.tiger_symbol_mapping = {k: v['tiger_symbol_mapping'] for k, v in config.trade_symbol_cfg.items()}
        config.ib_symbol_mapping = {k: v['ib_symbol_mapping'] for k, v in config.trade_symbol_cfg.items()}

        return config

    def update(self):
        """重新从 YAML 加载配置并更新当前实例"""
        new_config = self.__class__.load_from_yaml(cfg_path)
        for key, value in new_config.__dict__.items():
            setattr(self, key, value)
        return self

    def to_dict(self):
        """转换为字典格式"""
        return {
            'name': self.name,
            'broker_id_name': self.broker_id_name,
            'tq_second': self.tq_second,
            'per_run_min_set': self.per_run_min_set,
            'kline_source': self.kline_source,
            'ct_symbols': list(self.data_cfg.keys()) if self.data_cfg else []
        }


#
stg_cfg: STG_Config = None
stg_cfg = STG_Config.load_from_yaml(cfg_path)
cal_pool_dir_path = stg_cfg.cal_pool_dir_path
sys.path.append(cal_pool_dir_path)
from all_cal_pool.single_run import *
from all_cal_pool.echarts_render_pool import render_jz_pos


# 策略计算部分
if True:

    def simple_signal(df, params=[200, 0.5, 0.3]):
        """一个简单的示例信号函数，根据参数生成一个布尔数组"""
        N1, N2, N3 = params
        df['pos'] = df['pos'].ffill().fillna(0)
        df['close'] = df['close'].ffill()
        df['yz'] = df['pos']
        df['up'], df['dn'] = N2, N3

        me = df['yz'].rolling(N1, min_periods=1).mean()
        std0 = df['yz'].rolling(N1, min_periods=2).std()
        max_range = me + 3 * std0
        min_range = me - 3 * std0
        df.loc[df['yz'] < min_range, 'yz'] = min_range
        df.loc[df['yz'] > max_range, 'yz'] = max_range

        df['yz'] = (df['yz'] - me) / std0
        yz_pos = f'pos0'

        df.loc[(df['yz'] >= df['up']), yz_pos] = 1
        df.loc[(df['yz'] < df['dn']), yz_pos] = 0
        df['pos'] = df[yz_pos].ffill().fillna(0)
        df.loc[df["pos"] > 0, "pos"] = 1
        df.loc[df["pos"] <= 0, "pos"] = -1

        return df

    def mean_signal(df, params=[1, 1]):
        """一个简单的示例信号函数，根据参数生成一个布尔数组"""
        if 'pos_sum' in df.columns:
            df['pos'] = df["pos_sum"]
        else:
            strategy_name_list = [i for i in df.columns if ("|" in i) or ("&" in i)]
            df[strategy_name_list] = df[strategy_name_list].map(lambda x: 1 if x > 0 else -1)
            df['pos'] = df[strategy_name_list].mean(axis=1)

        N1 = params[0]
        if len(params) == 1:
            N2 = 1
        else:
            N2 = params[1]

        if N1 > 0:
            df['pos'] = df['pos'].apply(lambda x: np.where(x > 0, 1 * N2, np.where(x < 0, 0, 0)))

        if N1 < 0:
            df['pos'] = df['pos'].apply(lambda x: np.where(x > 0, 1 * N2, np.where(x < 0, -1 * N2, 0)))

        return df

    def raw_signal(df, params=[1, 1]):
        """一个简单的示例信号函数，根据参数生成一个布尔数组"""
        if 'pos_sum' in df.columns:
            df['pos'] = df["pos_sum"]
        else:
            strategy_name_list = [i for i in df.columns if ("|" in i) or ("&" in i)]
            df['pos'] = df[strategy_name_list].sum(axis=1)

        N1 = params[0]

        if len(params) == 1:
            N2 = 1
        else:
            N2 = 1 if params[1] > 0 else -1

        if N1 > 0:
            df['pos'] = df['pos'].apply(lambda x: np.where(x > 0, x * N2, np.where(x < 0, 0, 0)))

        if N1 < 0:
            df['pos'] = df['pos'].apply(lambda x: np.where(x > 0, x * N2, np.where(x < 0, -1 * int(x * N2), 0)))

        return df

    def simple_signal_raw(df, params=[200, 0.5, 0.3]):
        """一个简单的示例信号函数，根据参数生成一个布尔数组"""
        N1, N2, N3 = params
        df['pos'] = df['pos'].ffill().fillna(0)
        df['close'] = df['close'].ffill()
        df['yz'] = df['pos']
        df['up'], df['dn'] = N2, N3

        yz_pos = f'pos0'
        df.loc[(df['yz'] >= df['up']), yz_pos] = 1
        df.loc[(df['yz'] < df['dn']), yz_pos] = 0
        df['pos'] = df[yz_pos].ffill().fillna(0)
        df.loc[df["pos"] > 0, "pos"] = 1
        df.loc[df["pos"] <= 0, "pos"] = -1

        return df



    def run_once_mutil_stgs_pro(data_inv, cl_group,stg_cfg):

        def one_cl_run0(data_inv, s_cl_group):
            order = ["1min", "3min", "5min", "10min", "15min", "30min", "1h", "2h", "4h", "6h", "8h", "12h", "1d"]
            order_map = {v: i for i, v in enumerate(order)}

            now_symbol, cl_group = s_cl_group

            # 规整数据
            df_invs = data_inv

            # 规整多周期策略
            all_run_cl_group00 = {}
            all_cl_cfg ={}
            for k,v in cl_group.items():
                all_run_cl_group00.setdefault(v['inv0'],[]).append(v)
                all_cl_cfg[v['cl_name']] = v
            all_run_cl_group = sorted(all_run_cl_group00.items(), key=lambda item: order_map.get(item[0], len(order) + 1))

            aim_time = None
            base_time = None
            all_pos_df_dict ={}
            all_jz_df_dict ={}
            mk_dict = {}
            all_metrics_dict ={}

            for ixx, (aim_inv0,strategy_name_map) in enumerate(all_run_cl_group):
                print(all_run_cl_group)


                backtest_res_dict, precomputed_data_full_all = run_single_stg_to_pos(df_invs, strategy_name_map,base_inv=aim_inv0)
                mkdata = backtest_res_dict.pop("market_data")['market_data']
                mkdata_dict = mkdata.to_dict('list')

                pos_df_dict = {}
                jz_df_dict = {}
                for stg_name, stg_result in backtest_res_dict.items():

                    all_metrics_dict[stg_name] = {"symbol": now_symbol,"inv0": aim_inv0, **stg_result.get('metrics', {})}
                    pos_df_dict[stg_name] = stg_result.get('position')
                    jz_df_dict[stg_name] = stg_result.get('jz')


                if aim_inv0 in ["15min"]:
                    mk_dict = {k:v for k,v in mkdata_dict.items() if k in ['candle_begin_time','open', 'high', 'low', 'close', 'volume']}
                    base_time = mkdata_dict['candle_begin_time']
                    all_pos_df_dict['candle_begin_time'] = base_time

                elif aim_inv0 in ["30min", "1h","2h","4h","6h","8h","12h","1D"]:
                    inv_num = int(pd.Timedelta(aim_inv0) / pd.Timedelta("15min"))
                    aim_time = mkdata_dict['candle_begin_time']
                    if (aim_inv0 is None) or (base_time is None) :
                        raise "aim_inv0 is None  or  aim_inv0 is None"
                    pos_df_dict = trans_data_to_base_time(pos_df_dict, inv_num, aim_time, base_time, time_name="candle_begin_time")
                    jz_df_dict = trans_data_to_base_time(jz_df_dict, inv_num, aim_time, base_time, time_name="candle_begin_time")

                all_pos_df_dict.update(pos_df_dict)
                all_jz_df_dict.update(jz_df_dict)

            all_cl_cfg = {k:v for k,v in all_cl_cfg.items() if k in all_metrics_dict.keys() }
            all_jz_df_dict.update(mk_dict)

            return all_pos_df_dict, all_jz_df_dict, all_metrics_dict, all_cl_cfg

        os.makedirs(os.path.join(os.path.dirname(__file__), 'html_save'), exist_ok=True)

        all_pos_dfs = {}
        all_jz_dfs = {}
        all_metrics_dict = {}
        signal_list = []
        symbols = set([v.get('coin_name') for k, v in cl_group.items()])
        cl_symbol_group = {s: {} for s in symbols}
        for s in symbols:
            for k1, v1 in cl_group.items():
                if s == v1['coin_name']:
                    cl_symbol_group[s][k1] = v1

        pos_cl_df = []
        all_metrics_mean_list = []
        cols = ['symbol','inv0',  '策略名称', '开始时间', '结束时间', '累计收益率%', '年化收益率%', '最大回撤%','sharpe比率',  'calmar比率',
                '交易胜率%', '盈亏比','交易次数', '最大连续盈利次数', '最大连续亏损次数',
                'sortino比率',  '年化波动率%', '日波动率%','均持bars',  '均持天数',  '交易成本占比%']
        for s in symbols:
            try:
                cl_group0 = cl_symbol_group.get(s,None)
                if cl_group0 is None:
                    logger.warning(f"{cl_group0}  is none")
                    continue
                else:
                    df_inv = data_inv.get(s,None)
                    if df_inv is None:
                        logger.warning(f"{s} none")
                        continue

                    all_pos_df_dict, all_jz_df_dict, all_stg_metrics_dict, all_cl_cfg = one_cl_run0(df_inv, [s, cl_group0])
                    cl_ids  = list(all_stg_metrics_dict.keys())

                    pos_df = pd.DataFrame(all_pos_df_dict)
                    jz_df = pd.DataFrame(all_jz_df_dict)
                    mk_dict = {k:v for k,v in all_jz_df_dict.items() if k in ['candle_begin_time','open', 'high', 'low', 'close', 'volume']}
                    all_jz_dfs[s] = jz_df
                    all_pos_dfs[s] = pos_df

                all_stg_metrics_dict = list(all_stg_metrics_dict.values())
                res_mec_df = pd.DataFrame(all_stg_metrics_dict)
                res_mec_df.loc['mean', :] = res_mec_df.iloc[:, :].mean(numeric_only=True).round(5)
                res_mec_df.loc['mean', '策略名称'] = "Mean"
                res_mec_df = res_mec_df.ffill()
                logger.info(f"one_cl_run0{s} done\n{res_mec_df[cols]}")
                all_metrics_mean_list.append(res_mec_df[cols].loc['mean'].to_dict())

                all_metrics_dict[s] = res_mec_df

                for stg0 in cl_ids:
                    cl_cfg0 = all_cl_cfg.get(stg0,{})
                    time_now = pos_df['candle_begin_time'].iloc[-1]
                    aim_pos = pos_df.iloc[-1][stg0]
                    aim_pos_1 = pos_df.iloc[-2][stg0]
                    instrument_id = stg_cfg.trade_symbol_mapping.get(s, "")
                    curr_df0 = {
                        "now_ms": int(time.time() * 1000),
                        "time_now": str(time_now),
                        'coin_name': s,
                        'symbol': s,
                        'instrument_id': instrument_id,
                        "cl_id": stg0,
                        "cl_name": stg0,
                        "cl_canshu": cl_cfg0.get('cl_canshu',[]),
                        "inv0": cl_cfg0.get('inv0',[]),
                        'order_id': str(int(time.time() * 1000))[-12:],
                        "ex_size": aim_pos,
                        "pos": aim_pos,
                        "pos_raw": aim_pos_1,
                        'trade_type': 1,
                        'close': mk_dict['close'][-1],
                    }
                    pos_cl_df.append(curr_df0)

            except Exception as e:
                ex = traceback.format_exc()
                logger.error(ex)

        else:
            mec_dfstr = pd.DataFrame(all_metrics_mean_list).iloc[:, :-1].to_string()
            logger.success(f"all_metrics_list\n{mec_dfstr}")

            all_signal_dfs = pd.DataFrame(pos_cl_df)
            all_signal_dfs['cl_name'] = [f"cl_{i}" for i in all_signal_dfs.index]
            pos_df = all_signal_dfs.groupby('symbol').agg({
                "time_now": 'last',
                "now_ms": 'last',
                'coin_name': 'first',
                'instrument_id': 'first',
                "cl_id": "count",
                "cl_name": "first",
                "inv0": "first",
                "cl_canshu": "first",
                'order_id': "first",
                "ex_size": "sum",
                "pos": "sum",
                "pos_raw": "sum",
                'trade_type': 'first',
                'close': 'last',

            }).reset_index(drop=False)

            for ix, s0 in enumerate(pos_df.to_dict('records')):
                ex_r = stg_cfg.pos_change_map.get(s0['symbol'], 10)
                fx1 = np.sign(s0['pos'])
                fx2 = np.sign(s0['pos_raw'])
                s0['r_pos'] = int(fx1 * abs(s0['pos']))
                s0['r_pos_raw'] = int(fx2 * abs(s0['pos_raw']))

                s0['pos'] = int(fx1 * int(abs(s0['pos']) // ex_r))
                s0['pos_raw'] = int(fx2 * int(abs(s0['pos_raw']) // ex_r))
                s0['ex_size'] = int(fx1 * int(abs(s0['ex_size']) // ex_r))
                s0['pos_change_map'] = ex_r

                signal_info = s0
                signal_list.append(signal_info)
                logger.info(signal_info)

        return signal_list, all_signal_dfs, all_pos_dfs, all_jz_dfs, all_metrics_dict

# ==================== 不需要更改 ====================
if True:

    import redis

    class RdsQueue:
        def __init__(self, name, max_length, redis):
            self.redis = redis
            self.queue_key = f"{name}"
            self.max_length = max_length

        def push(self, item):
            current_len = self.redis.rpush(self.queue_key, item)
            if current_len > self.max_length:
                self.redis.ltrim(self.queue_key, current_len - self.max_length, -1)

        def batch_push(self, items):
            with self.redis.pipeline() as pipe:
                for item in items:
                    pipe.rpush(self.queue_key, item)
                pipe.ltrim(self.queue_key, -self.max_length, -1)
                pipe.execute()

        def update_tail(self, new_value):
            self.redis.lset(self.queue_key, -1, new_value)

        def safe_update_tail(self, new_value):
            with self.redis.pipeline() as pipe:
                while True:
                    try:
                        pipe.watch(self.queue_key)
                        if pipe.llen(self.queue_key) == 0:
                            break
                        pipe.multi()
                        pipe.lset(self.queue_key, -1, new_value)
                        pipe.execute()
                        break
                    except redis.WatchError:
                        continue

        def get_all(self):
            return self.redis.lrange(self.queue_key, 0, -1)

        def get_last_element_via_range(self):
            elements = self.redis.lrange(self.queue_key, -1, -1)
            return elements[0] if elements else None

        def get_len(self):
            return self.redis.llen(self.queue_key)

        def blocking_pop(self, timeout=0):
            return self.redis.blpop(self.queue_key, timeout=timeout)

        def resize(self, new_max_length):
            self.max_length = new_max_length
            self.redis.ltrim(self.queue_key, -new_max_length, -1)

        def get_element_at(self, reverse_index):
            elements = self.redis.lrange(self.queue_key, -reverse_index, -reverse_index)
            return elements[0] if elements else None

        def get_range(self, start_reverse_index, end_reverse_index):
            start_index = start_reverse_index
            end_index = end_reverse_index
            return self.redis.lrange(self.queue_key, start_index, end_index)

    # ==================== 基础功能函数 ====================
    if True:
        # 安全函数白名单
        ALLOWED_STRATEGY_FUNCTIONS = {}


        def dynamic_import_all(module_path: str, allowed_dict: dict = None):
            """
            动态导入模块中所有公开成员
            :param module_path: 模块完整路径
            :param allowed_dict: 允许的函数字典（用于更新白名单）
            """
            if allowed_dict is None:
                allowed_dict = ALLOWED_STRATEGY_FUNCTIONS

            try:
                module = import_module(module_path)
                attrs = [attr for attr in dir(module) if not attr.startswith('_')]
                globals().update({name: getattr(module, name) for name in attrs})

                # 更新函数白名单
                for attr in attrs:
                    if callable(getattr(module, attr)):
                        allowed_dict[attr] = getattr(module, attr)

            except Exception as e:
                ex_info = traceback.format_exc()
                logger.error(f"动态导入模块出错-退出\n{e}\n{ex_info}")


        def get_last_week_monday(dt=None):
            """获取上一周的周一 00:00:00"""
            from datetime import datetime, timedelta

            if dt is None:
                dt = datetime.now()

            # weekday(): 0=周一, 6=周日
            # 上周一 = 当前日期 - (本周已过天数 + 7)
            days_since_monday = dt.weekday()
            last_monday = dt - timedelta(days=days_since_monday + 7)

            # 重置时间为 00:00:00
            return last_monday.replace(hour=6, minute=0, second=0, microsecond=0)


        def graceful_shutdown():
            global data_redis_client, risk_data_rds_client
            logger.warning("收到退出信号，正在清理资源...")
            for rds in [data_redis_client, risk_data_rds_client]:
                if rds:
                    try:
                        rds.close()
                    except:
                        pass
            logger.info("资源清理完成，程序退出")
            sys.exit(0)

        def get_ib_ticks(symbol_list):
            global data_redis_client, stg_cfg
            ticks_map = {}
            for symbol_name in symbol_list:
                ib_symbol = stg_cfg.ib_symbol_mapping.get(symbol_name)
                try:
                    tick_data = data_redis_client.lrange(f"ib_tick:{ib_symbol}", -1, -1)[-1]
                    tick_data0 = orjson.loads(tick_data)
                    ticks_map[symbol_name] = tick_data0
                except Exception as e:
                    logger.error(f"get_ib_ticks: ib_tick:{ib_symbol} - {e}")

            else:
                logger.info(f"get_ib_ticks: ib_tick:{ib_symbol}-done！")
                logger.info(ticks_map)

            return ticks_map


        def get_ib_sub_klines_with_newtick(tq_second=None, run_keys={}):
            global data_redis_client
            if tq_second is None:
                tq_second = stg_cfg.tq_second

            tiger_symbol_mapping = stg_cfg.tiger_symbol_mapping
            ib_symbol_mapping = stg_cfg.ib_symbol_mapping
            symbol_list = stg_cfg.symbol_list

            ticks_data_map = get_ib_ticks(symbol_list)
            dfs_inv_all = {}
            for s0, invs in stg_cfg.symbol_invs.items():
                if run_keys.get(s0, 0) == 1:
                    pass
                else:
                    logger.info(f"{s0}: 不在运行时间范围内。")
                    continue
                symbol_ib = ib_symbol_mapping.get(s0)
                dfs_inv_all[s0] = {}
                tick0 = ticks_data_map.get(s0)
                tick_close = float(tick0.get('bid', -1))

                for inv0 in invs:
                    try:
                        if stg_cfg.kline_source == "test":
                            data_redis_client0 = redis.StrictRedis(host='47.239.69.67', port=6379, db=0, password='e7LpFUoMwBzjfPBvJW')
                            kline_ = data_redis_client0.lrange(f"tiger_his_kline_list:{inv0}:{tiger_symbol_mapping.get(s0)}", -5000, -1)
                            df0 = pd.DataFrame(orjson.loads(kline0) for kline0 in kline_)

                            df0['candle_begin_time'] = pd.to_datetime(df0['candle_begin_time'], utc=True)
                            max_time = df0['candle_begin_time'].max()

                            df0['candle_now_time'] = pd.to_datetime(time.time(), unit='s', utc=True)
                            df0['is_over'] = (df0['candle_now_time'] + pd.Timedelta(seconds=tq_second * 3) > df0['candle_begin_time'] + pd.Timedelta(inv0)).astype(int)
                            df0['source'] = "tiger-test"

                        elif stg_cfg.kline_source == "ib":
                            kline_ = data_redis_client.hget(f"ib_kline:{inv0}", symbol_ib)
                            df0 = pd.read_json(kline_)
                            df0['candle_begin_time'] = pd.to_datetime(df0['candle_begin_time'], utc=True)
                            df0['candle_now_time'] = pd.to_datetime(time.time(), unit='s', utc=True)
                            df0['is_over'] = (df0['candle_now_time'] + pd.Timedelta(seconds=tq_second * 3) > df0['candle_begin_time'] + pd.Timedelta(inv0)).astype(int)
                            df0['source'] = "ib"

                            max_time = df0['candle_begin_time'].max()
                            is_out = (pd.to_datetime(time.time(), unit='s', utc=True) - max_time) > (pd.Timedelta(inv0) + pd.Timedelta(seconds=60 * 3))

                            if is_out & (not stg_cfg.TEST_KEY):
                                if "main" in tiger_symbol_mapping.get(s0):
                                    logger.warning(f"{inv0} {s0} :Ib 数据已过期max_time: {max_time}, 切换到 Tiger 数据源")
                                    kline_ = data_redis_client.hget(f"tiger_kline:{inv0}", tiger_symbol_mapping.get(s0))

                                    df1 = pd.read_json(kline_)
                                    df1['candle_begin_time'] = pd.to_datetime(df1['candle_begin_time'], utc=True)
                                    df1['candle_now_time'] = pd.to_datetime(time.time(), unit='s', utc=True)
                                    df1['is_over'] = (df1['candle_now_time'] + pd.Timedelta(seconds=tq_second * 3) > df1['candle_begin_time'] + pd.Timedelta(inv0)).astype(int)
                                    df1['source'] = "tiger"
                                    df1 = df1[df1['candle_begin_time'] > max_time]
                                    if not df1.empty:

                                        df1 = df1.sort_values('candle_begin_time')
                                        df0 = pd.concat([df0[['candle_begin_time', 'open', "high", 'low', 'close', 'volume', 'is_over', 'source']],
                                                         df1[['candle_begin_time', 'open', "high", 'low', 'close', 'volume', 'is_over', 'source']]], axis=0)
                                        df0.drop_duplicates(subset='candle_begin_time', keep='last', inplace=True)
                                        df0 = df0.sort_values('candle_begin_time')
                                        df0 = df0.reset_index(drop=True)

                                        is_out2 = (pd.to_datetime(time.time(), unit='s', utc=True) - df0['candle_begin_time'].max()) > (pd.Timedelta(inv0) + pd.Timedelta(seconds=60 * 3))
                                        if is_out2:
                                            logger.error(f"{inv0} {s0} :Ib Tiger Ib Tiger 数据同时 已过期, 检查交易所是否不交易、数据无交易量导致不更新 或者合约过期。 解决、排查不出问题，通知管理员！")
                                            feishu_info_to_show(f"{inv0} {s0} :Ib Tiger 数据同时 已过期, 检查交易所是否不交易、数据无交易量导致不更新 或者合约过期。 解决、排查不出问题，通知管理员！", True)
                                            df0['candle_begin_time_BJ'] = pd.to_datetime(df0['candle_begin_time'], utc=True) + pd.Timedelta(hours=8)
                                            df0 = df0.sort_values('candle_begin_time')
                                            df0 = df0[['candle_begin_time_BJ', 'candle_begin_time', 'open', "high", 'low', 'close', 'volume', 'is_over', 'source']]
                                            logger.info(f"{s0}-{inv0}-数量：{df0.shape}，最后：is_over过滤：\n{df0.tail(3).to_string()}\n")
                                            df0 = df0[df0['is_over'] == 1].reset_index(drop=True)
                                            continue
                                else:
                                    logger.error(f"{inv0}-{s0}-{symbol_ib} :Ib 数据已过期max_time: {max_time}, 更新最新tick代替")


                        elif stg_cfg.kline_source == "tiger":
                            kline_ = data_redis_client.hget(f"tiger_kline:{inv0}", tiger_symbol_mapping.get(s0))
                            df0 = pd.read_json(kline_)
                            df0['candle_begin_time'] = pd.to_datetime(df0['candle_begin_time'], utc=True)
                            df0['candle_now_time'] = pd.to_datetime(time.time(), unit='s', utc=True)
                            df0['is_over'] = (df0['candle_now_time'] + pd.Timedelta(seconds=tq_second * 3) > df0['candle_begin_time'] + pd.Timedelta(inv0)).astype(int)
                            df0['source'] = "tiger"

                            max_time = df0['candle_begin_time'].max()
                            is_out = (pd.to_datetime(time.time(), unit='s', utc=True) - max_time) > (pd.Timedelta(inv0) + pd.Timedelta(seconds=60 * 3))
                            if is_out:
                                logger.warning(f"{inv0} {symbol_ib} :Tiger 数据已过期, 切换到 ib 数据源")

                                kline_ = data_redis_client.hget(f"ib_kline:{inv0}", symbol_ib)

                                df1 = pd.read_json(kline_)

                                df1['candle_begin_time'] = pd.to_datetime(df1['candle_begin_time'], utc=True)
                                df1['candle_now_time'] = pd.to_datetime(time.time(), unit='s', utc=True)
                                df1['is_over'] = (df1['candle_now_time'] + pd.Timedelta(seconds=tq_second * 3) > df1['candle_begin_time'] + pd.Timedelta(inv0)).astype(int)
                                df1['source'] = "tiger"
                                df1 = df1[df1['candle_begin_time'] > max_time]
                                if not df1.empty:

                                    df1 = df1.sort_values('candle_begin_time')
                                    df0 = pd.concat([df0[['candle_begin_time', 'open', "high", 'low', 'close', 'volume', 'is_over', 'source']],
                                                     df1[['candle_begin_time', 'open', "high", 'low', 'close', 'volume', 'is_over', 'source']]], axis=0)
                                    df0.drop_duplicates(subset='candle_begin_time', keep='last', inplace=True)
                                    df0 = df0.sort_values('candle_begin_time')
                                    df0 = df0.reset_index(drop=True)

                                    is_out2 = (pd.to_datetime(time.time(), unit='s', utc=True) - df0['candle_begin_time'].max()) > (pd.Timedelta(inv0) + pd.Timedelta(seconds=60 * 3))
                                    if is_out2:
                                        logger.error(f"{inv0} {s0} :Ib Tiger Ib Tiger 数据同时 已过期, 检查交易所是否不交易、数据无交易量导致不更新 或者合约过期。 解决、排查不出问题，通知管理员！")
                                        feishu_info_to_show(f"{inv0} {s0} :Ib Tiger 数据同时 已过期, 检查交易所是否不交易、数据无交易量导致不更新 或者合约过期。 解决、排查不出问题，通知管理员！", True)
                                        df0['candle_begin_time_BJ'] = pd.to_datetime(df0['candle_begin_time'], utc=True) + pd.Timedelta(hours=8)
                                        df0 = df0.sort_values('candle_begin_time')
                                        df0 = df0[['candle_begin_time_BJ', 'candle_begin_time', 'open', "high", 'low', 'close', 'volume', 'is_over', 'source']].reset_index(drop=True)
                                        logger.info(f"{s0}-{inv0}-数量：{df0.shape}，最后：is_over过滤：\n{df0.tail(3).to_string()}\n")
                                        df0 = df0[df0['is_over'] == 1].reset_index(drop=True)
                                        continue

                        if tick_close > 0:
                            df0.loc[df0['candle_begin_time'] == df0['candle_begin_time'].max(), 'close'] = tick_close
                            df0.loc[df0['candle_begin_time'] == max_time, 'source'] = "ib_tick"

                        df0 = df0.drop_duplicates(subset='candle_begin_time', keep='last')
                        df0['candle_begin_time_BJ'] = pd.to_datetime(df0['candle_begin_time'], utc=True) + pd.Timedelta(hours=8)
                        df0 = df0.sort_values('candle_begin_time')
                        df0 = df0[['candle_begin_time_BJ', 'candle_begin_time', 'open', "high", 'low', 'close', 'volume', 'is_over', 'source']]
                        logger.info(f"{s0}-{inv0}-数量：{df0.shape}，最后：is_over过滤：\n{df0.tail(5).to_string()}\n")
                        df0 = df0[df0['is_over'] == 1].reset_index(drop=True)
                        dfs_inv_all[s0][inv0] = df0

                    except Exception as e:
                        exc_info = traceback.format_exc()
                        logger.error(f"{s0}-{inv0}-df = None\n{e} \n{exc_info}")

            return dfs_inv_all


        def cal_sleep_until_next_interval(interval_ms=200, err_slp_ms=15):
            if not interval_ms:
                return err_slp_ms
            now = datetime.now()
            interval_sec = interval_ms / 1000.0
            next_time = now - timedelta(microseconds=now.microsecond % (interval_ms * 1000)) + timedelta(seconds=interval_sec)
            tsl = max((next_time - now).total_seconds() - err_slp_ms / 1000, err_slp_ms / 1000)
            return tsl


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


        def check_target_time_pro(control_seconds=2, tq_seconds=0, target_minutes=[i for i in range(0, 60, 1)],
                                  target_hours=[i for i in range(0, 24, 1)], inv='min'):
            utc_timestamp = int(time.time()) + tq_seconds
            total_minutes = utc_timestamp // 60
            current_hour = (utc_timestamp // 3600) % 24
            current_minute = int(total_minutes % 60)
            current_second = utc_timestamp % 60

            if inv == "second":
                is_target = (current_second < control_seconds)
                return is_target
            elif inv == "min":
                is_target = (current_minute in target_minutes) and (current_second < control_seconds)
                return is_target
            elif inv == "hour":
                is_target = (current_hour in target_hours) and (current_minute in target_minutes) and (current_second < control_seconds)
                return is_target


        def to_send_redis_message(channel, message):
            global data_redis_client, stg_cfg
            n = 1
            while True:
                try:
                    if not data_redis_client.ping():
                        data_redis_client = redis.Redis(**stg_cfg.data_rds_cfg)
                        logger.info("Redis 连接失败，尝试重新连接...")
                        time.sleep(3)
                        n += 1
                        if n > 5:
                            logger.error(f"Redis 连接失败，尝试重新连接{n}次 最多5次...3s 后重试")
                            time.sleep(3)
                            n = 1
                        else:
                            logger.error(f"Redis 连接失败，尝试重新连接{n}次 最多5次... 后重试")

                            break

                    else:
                        data_redis_client.publish(channel, orjson.dumps(message, option=orjson.OPT_SERIALIZE_NUMPY).decode('utf-8'))
                        logger.debug(f"已发送消息到--{channel}: {message.get('type')}")
                        return
                except Exception as e:
                    logger.error(f"发送消息到--{channel} 失败: {e}")
                    logger.info("Redis 连接失败，尝试重新连接...3s 后重试")
                    data_redis_client = redis.Redis(**stg_cfg.data_rds_cfg)
                    time.sleep(3)


        def get_rds_cl_control(rds_clt, key):
            try:
                ctl_cfg = rds_clt.get(key)
                cl_opt_group_rds = orjson.loads(ctl_cfg)
                logger.info(f"读取策略控制信息：成功:{key}")
            except Exception as e:
                logger.error(r'读取rds{key},失败：{e}')
                cl_opt_group_rds = {}
            return cl_opt_group_rds


        def set_rds_cl_control(rds_clt, key, value):
            # 1. 类型检查
            key_type = rds_clt.type(key)
            if key_type != 'hash':
                if key_type != 'none':
                    logger.warning(f'键 {key} 类型为 {key_type}，执行删除并重建为 hash')
                    rds_clt.delete(key)
                # 如果 key 不存在，自然跳过

            # 2. 构建数据
            cl_symbol_group = {}
            for cl_index, item in value.items():
                symbol = item['coin_name']
                cl_symbol_group.setdefault(symbol, []).append(item)

            # 3. 写入 hash
            try:
                rds_clt.hset(name=key, mapping={s: orjson.dumps(v) for s, v in cl_symbol_group.items()})
                logger.success(f'当前策略信息成功更新到rds:{key}')
            except Exception as e:
                # 如果仍然出错（极少数情况），则删除键并抛出异常，让上层重试
                logger.error(f'HSET 失败，尝试删除键 {key} 并重新抛出: {e}')
                rds_clt.delete(key)


        def feishu_info_to_show(send_text="我是信号机器人", err_info=False):
            if err_info:
                feishu_url = stg_cfg.feishu_url_err
            else:
                feishu_url = stg_cfg.feishu_url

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
            return response.text


        def feishu_info_to_show_diy(send_text="我是信号机器人", feishu_url=''):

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
            return response.text


        def send_to_rds_queue(log_level="success", log_context=""):
            global notify_queues, risk_data_rds_client

            log_message = {
                "server": "cta_server",
                "level": log_level,
                "timestamp": int(time.time()),
                "message": log_context
            }

            server_queue = stg_cfg.cta_error_log_queue if log_level == "error" else stg_cfg.cta_log_queue

            if server_queue not in notify_queues:
                notify_queues[server_queue] = RdsQueue(server_queue, stg_cfg.QUEUE_MAX_LENGTH, risk_data_rds_client)

            try:
                if log_level == "error":
                    feishu_info_to_show(log_message, err_info=True)
                notify_queues[server_queue].push(orjson.dumps(log_message))
            except Exception as e:
                print(f"send_to_rds_queue 推送失败: {e}")


        def log_sink(message):
            try:
                record = orjson.loads(message)
                level = record["level"]
                text = record["message"]
                send_to_rds_queue(log_level=level.lower(), log_context=str(text))
            except Exception as e:
                print("cta server log_sink exception", e)
                print(traceback.format_exc())


        def get_cl_cfg(cl_cfg_path):
            logger.info(f"get_cl_cfg! {cl_cfg_path}")
            if not os.path.exists(cl_cfg_path):
                cl_cfg_path = os.path.join(os.path.dirname(__file__), cl_cfg_path)
            try:
                if '.json' in cl_cfg_path:
                    with open(cl_cfg_path, 'r') as file:
                        cl_group = json.load(file)
                        return cl_group

                df = pd.read_csv(cl_cfg_path)

                if 'group' not in df.columns:
                    df['group'] = '1'
                if 'account_id' not in df.columns:
                    df['account_id'] = '03'
                if 'is_run' not in df.columns:
                    df['is_run'] = 1
                if 'cl_canshu' not in df.columns:
                    df['cl_canshu'] = 0
                else:
                    df['cl_canshu'] = df['cl_canshu'].apply(lambda x: list(eval(x)) if not isinstance(x, int) else x)

                # s_col = ['account_id', 'group', 'cl_canshu', 'coin_name', 'inv0', 'is_run', 'cl_name']
                # df = df[s_col]

                df['cl_id'] = df[['coin_name', 'inv0', 'cl_name', 'cl_canshu', 'group', 'account_id']].apply(
                    lambda v: "+".join([str(i) for i in v.values]), axis=1)

                df.reset_index(drop=True, inplace=True)
                df['cl_index'] = [f"cl_{ix + 1}" for ix in range(len(df))]
                df = df.iloc[:]
                # df.to_csv(cl_cfg_path)
                logger.info(f"get_cl_cfg---save  cl_cfg! {cl_cfg_path}")
                logger.info(f"get_cl_cfg---save  cl_cfg! \n{df.tail()}")
                cl_group00 = df.to_dict('records')

                cl_group = {}
                for item in cl_group00:
                    cl_index = item['cl_index']
                    cl_group[cl_index] = item
            except Exception as e:
                exc_info = traceback.format_exc()
                logger.error(f"get_cl_cfg error! {e}\n{exc_info}")
                cl_group = {}
            finally:
                if not cl_group:
                    logger.error(f"get_cl_cfg error! cl_group is empty!")
            return cl_group


        def get_cl_opt_cfg(cl_opt_cfg_path):
            try:
                if not os.path.exists(cl_opt_cfg_path):
                    cl_opt_cfg_path = os.path.join(os.path.dirname(__file__), cl_opt_cfg_path)

                usecols = ['cl_func_name', 'cl_params', 'inv0', "coin_name", 'is_run', 'group']
                df = pd.read_csv(cl_opt_cfg_path, usecols=usecols, index_col=None)
                df = df[['cl_func_name', 'cl_params', 'inv0', 'coin_name', 'is_run', 'group']].reset_index(drop=True)

                if 'is_run' not in df.columns:
                    df['is_run'] = 1
                if 'group' not in df.columns:
                    df['group'] = '1'
                df = df[usecols]
                # print(df.tail())
                df['cl_id'] = df['cl_func_name'] + df['cl_params'].astype(str) + df['coin_name'] + df['inv0'] + df['group']
                df.reset_index(drop=True, inplace=True)
                df['cl_index'] = [f"cl_{ix + 1}" for ix in df.index]
                df.to_csv(cl_opt_cfg_path)
                cl_group = {v.get('cl_index', f"cl_{ix + 1}"): v for ix, v in enumerate(df.to_dict('records'))}
                return cl_group
            except Exception as e:
                logger.error(f"get_cl_opt_cfg error! {e}\n{traceback.format_exc()}")
                return {}

        # ==================== 基础功能函数 ====================
        def trans_time(df, inv, time_col="candle_begin_time"):
            df[time_col] = pd.to_datetime(df[time_col], utc=True)
            df = df.resample(rule=inv, on=time_col, label='left', closed='left').agg({
                'open': 'first',
                'high': 'max',
                'low': 'min',
                'close': 'last',
                'volume': 'sum',
            }).reset_index(drop=False)
            df = df.dropna(subset=['open'])
            return df


        def pos_2_zjjz(df, long_rate=1, short_rate=1, open_p_col="open", close_p_col="close", pos_col="pos", fees=None):
            """将持仓转化为资金净值"""
            if fees is None:
                fees = stg_cfg.FEES

            df0 = df.copy()

            def cal_jz_with_pos(df, open_p_col, close_p_col, fees):
                trans_pos_con = (df[pos_col] != df[pos_col].shift(1))
                trans_signal_con = df[pos_col] != df[pos_col].shift(-1)
                close_pos_con = (df[pos_col] != df[pos_col].shift(-1)) & (df[pos_col].shift(-1) == 0)

                df['signal'] = np.nan
                df.loc[trans_signal_con, 'signal'] = df[pos_col].shift(-1)

                df["fees"] = 0.0
                df.loc[trans_pos_con, "fees"] += fees * df["pos"].diff().abs()
                df.loc[trans_signal_con, "fees"] += fees * df["pos"].diff().abs()
                df["fees"] = df["fees"].fillna(0.0)

                df.loc[trans_pos_con, 'open_p'] = df[open_p_col]
                df.loc[trans_pos_con, 'open_time'] = df['candle_begin_time']
                df['open_p'] = df['open_p'].ffill()
                df['open_time'] = df['open_time'].ffill()

                df["per_开仓累计资金率"] = (df[close_p_col] / df['open_p'] - 1) * df[pos_col] + 1
                df["per_资金变化率"] = df["per_开仓累计资金率"].pct_change(1, fill_method=None)
                df.loc[trans_pos_con, "per_资金变化率"] = df["per_开仓累计资金率"] - 1
                df.loc[df["pos"] == 0, "per_资金变化率"] = 0
                df["资金净值"] = (df["per_资金变化率"].fillna(0) + 1 - df["fees"]).cumprod()
                df['资金净值_nofee'] = (df["per_资金变化率"].fillna(0) + 1).cumprod()

                df["per_pos_pnl"] = df["per_开仓累计资金率"] - 1 - 2 * fees * df["pos"].abs()
                df.loc[trans_signal_con, "每笔盈亏"] = df["per_pos_pnl"]
                df['资金净值(单利)'] = (df['每笔盈亏'].cumsum() + 1).ffill().fillna(1)
                return df

            df0.loc[df0.index[0], "pos"] = 0
            df0.loc[df0.index[-1], "pos"] = 0
            df0.loc[df0["pos"] > 0, "pos"] = df0["pos"] * long_rate
            df0.loc[df0["pos"] < 0, "pos"] = df0["pos"] * short_rate
            df0 = cal_jz_with_pos(df0, open_p_col, close_p_col, fees=fees)

            del df0['fees']
            del df0['per_开仓累计资金率']
            del df0['per_资金变化率']
            del df0['per_pos_pnl']

            return df0

# ==================== 不需要更改 ====================

def update_config():
    """更新配置"""
    global stg_cfg
    try:
        stg_cfg.update()
        logger.info(f"重新加载配置成功！")
    except Exception as e:
        exc_info = traceback.format_exc()
        logger.error(f"重新加载配置异常！{e}\n{exc_info}")
        time.sleep(3)
    return stg_cfg


def init_log():
    """初始化日志"""
    global stg_cfg
    logger.remove()
    log_cfg0 = {'sink': sys.stderr, 'colorize': True, "enqueue": True}
    log_cfg0.update(stg_cfg.log_cfg)
    log_cfg0["format"] = '\x1b[32m{time}\x1b[0m | \x1b[1m{level}\x1b[0m | \x1b[36m{name}\x1b[0m:\x1b[36m{function}\x1b[0m:\x1b[36m{line}\x1b[0m - {message}'

    if log_cfg0["sink"] != sys.stderr:
        log_path = os.path.join(os.path.dirname(__file__), log_cfg0["sink"])
        if not os.path.exists(log_path):
            os.makedirs(log_path)
        logger.info(f"init_log! {log_path}")
        log_cfg0["sink"] = os.path.join(log_path, stg_cfg.name + '.log')

    logger.add(**log_cfg0)

    log_cfg1 = {'sink': sys.stderr, 'level': 'INFO', "enqueue": True, "colorize": True}
    log_cfg1["format"] = '\x1b[32m{time}\x1b[0m | \x1b[1m{level}\x1b[0m | \x1b[36m{name}\x1b[0m:\x1b[36m{function}\x1b[0m:\x1b[36m{line}\x1b[0m - {message}'

    logger.add(**log_cfg1)
    # logger.add(log_sink, level="SUCCESS", enqueue=True,serialize =True)


def mul_stg_run_in():
    global data_redis_client, all_df_pos
    global stg_cfg

    cl_cfg_path = os.path.join(os.path.dirname(__file__), stg_cfg.cl_cfg_path)
    cl_group = get_cl_cfg(cl_cfg_path)
    if not cl_group:
        logger.error(f"cl_group error! 策略配置失败!,停止程序")
        return
    set_rds_cl_control(data_redis_client, stg_cfg.cl_control_cfg_name, cl_group)
    set_rds_cl_control(risk_data_rds_client, stg_cfg.cl_control_cfg_name, cl_group)

    symbol_list = list(stg_cfg.trade_symbol_cfg.keys())

    time_s = datetime.now().minute
    run_cl_now_key = 0
    while True:
        run_keys = check_time_in(stg_cfg.timecheck_in_mapping.keys(), stg_cfg.timecheck_in_mapping)

        # 发送tick 和 更新网页策略配置
        if int(time.time()) % 60 in [20, 35, 47]:
            time.sleep(1)
            logger.success(rf'发送-ping--当前pid:{os.getpid()}-更新配置')

            try:
                to_send_redis_message(channel=stg_cfg.channel_signal_name,
                                      message={'type': "ping_signal", "data": {}, "now_ms": int(time.time() * 1000)})
            except Exception as e:
                exc_info = traceback.format_exc()
                logger.error(f"发送-ping异常！{e}\n{exc_info}")
                time.sleep(5)
                continue

            try:
                stg_cfg = update_config()

            except Exception as e:
                exc_info = traceback.format_exc()
                logger.error(f"重新加载配置异常！{e}\n{exc_info}")
                time.sleep(3)
                continue

            if True == 0:
                time_s0 = datetime.now().minute

                if time_s == time_s0:
                    time_s = time_s0
                    continue
                else:
                    time_s = time_s0
                try:
                    data = get_ib_ticks(symbol_list)
                    ticker_dict = {
                        'type': 'tick_data',
                        'now_ms': int(time.time() * 1000),
                        "data": data
                    }
                    tick_map = {}
                    for s0, tick0 in data.items():
                        mut_num = stg_cfg.price_ratio_mapping.get(s0, 1)
                        if mut_num is None:
                            raise ValueError(f"{s0}-tick-mut_num is None")

                        tick0['bid'] = float(tick0.get('bid', 0)) / mut_num
                        tick0['ask'] = float(tick0.get('ask', 0)) / mut_num
                        tick_map[s0] = tick0
                    ticker_dict['data'] = tick_map
                    to_send_redis_message(channel=stg_cfg.channel_tick_name, message=ticker_dict)
                    datastr = [f"{n}:{v}" for n, v in data.items()]
                    datastr = '\n'.join(datastr)
                    logger.info(f"发送-tick_data ：\n {datastr}")
                except Exception as e:
                    exc_info = traceback.format_exc()
                    logger.error(f"get_ib_sub_klines_with_newtick异常！{e}\n{exc_info}")
                    time.sleep(3)
                    continue

        # 运行策略
        if stg_cfg.TEST_KEY | run_cl_now_key | check_target_time_pro(inv='min', control_seconds=stg_cfg.CONTROL_SECONDS, tq_seconds=stg_cfg.tq_second,
                                                                     target_minutes=[i for i in range(0, 60, stg_cfg.per_run_min_set)],
                                                                     target_hours=[i for i in range(0, 24, 1)]):

            try:
                logger.info(f"1.开始获取kline数据---")
                dfs_inv = get_ib_sub_klines_with_newtick(stg_cfg.tq_second, run_keys)
                if not dfs_inv:
                    logger.warning(f"dfs_inv:{dfs_inv} 为空")
                    time.sleep(1)
                    continue
                logger.info(f"获取kline,Done")
                time.sleep(0.01)
                logger.info(f"2.运行策略---")
                try:

                    signal_list, now_cl_df_pos, local_df_pos_list, local_df_jz_list, all_metrics_dict = run_once_mutil_stgs_pro(dfs_inv, cl_group,stg_cfg)

                except Exception as e:
                    exc_info = traceback.format_exc()
                    logger.error(f"get_cls_and_run异常！{e}\n{exc_info}")
                    time.sleep(10)
                    continue

            except Exception as e:
                exc_info = traceback.format_exc()
                logger.error(f"get_ib_sub_klines_with_newtick异常！{e}\n{exc_info}")
                time.sleep(10)
                continue
            finally:
                if dfs_inv == {}:
                    logger.warning(f"dfs_inv:{dfs_inv} 为空")
                    time.sleep(1)
                    continue

            if True == 0:
                try:
                    data = get_ib_ticks(symbol_list)
                    ticker_dict = {
                        'type': 'tick_data',
                        'now_ms': int(time.time() * 1000),
                        "data": data
                    }
                    tick_map = {}
                    for s0, tick0 in data.items():
                        mut_num = stg_cfg.price_ratio_mapping.get(s0, 1)
                        if mut_num is None:
                            raise ValueError(f"{s0}-tick-mut_num is None")
                        tick0['bid'] = float(tick0.get('bid', 0)) / mut_num
                        tick0['ask'] = float(tick0.get('ask', 0)) / mut_num
                        tick_map[s0] = tick0
                    ticker_dict['data'] = tick_map
                    logger.info(f"3.发送-tick_data：{data}")
                    if not stg_cfg.TEST_KEY:
                        to_send_redis_message(channel=stg_cfg.channel_tick_name, message=ticker_dict)
                        feishu_info_to_show(f"发送-tick_data ：{data}")
                except Exception as e:
                    exc_info = traceback.format_exc()
                    logger.error(f"get_ib_sub_klines_with_newtick异常！{e}\n{exc_info}")
                    time.sleep(10)
                    continue

            logger.info(f"4.发送策略信号--")
            try:
                logger.info(f"{stg_cfg.name}{signal_list}-done")
                for signal_msg in signal_list:
                    s0 = signal_msg['coin_name']
                    signal_msg0 = {'type': "cta_signal", "now_ms": int(time.time() * 1000), "data": signal_msg}
                    if run_keys.get(s0, 0) == 1:
                        pass
                    else:
                        logger.info(f"策略信号： 不在运行时间范围内:{signal_msg0}")
                        continue

                    if not stg_cfg.TEST_KEY:
                        to_send_redis_message(channel=stg_cfg.channel_signal_name, message=signal_msg0)
                        logger.success(rf"发送信号：{signal_msg0}")
                        feishu_info_to_show(f"{stg_cfg.name}发送策略信号：{signal_msg0}")
                    else:
                        logger.success(rf"测试环境不发送：发送信号：{signal_msg0}")

                    signal_diff = signal_msg['pos'] - signal_msg['pos_raw']

                    if signal_diff != 0:
                        # if 1:
                        coin_name = signal_msg['coin_name']
                        price_ratio_mapping = stg_cfg.price_ratio_mapping.get(coin_name, 1)
                        signal_msg0 = {
                            'instrument_id': signal_msg['instrument_id'],
                            'trade_time': pd.to_datetime(signal_msg['time_now'], utc=True).strftime('%Y-%m-%d %H:%M:%S'),
                            "trade_time_now_ms": pd.to_datetime(signal_msg['now_ms'], unit='ms', utc=True).strftime('%Y-%m-%d %H:%M:%S'),
                            'volume_traded': signal_diff,
                            'trade_price': signal_msg['close'] / price_ratio_mapping,
                            'aim_pos': signal_msg['pos'],
                            'trade_direction': 'buy' if signal_diff > 0 else 'sell'
                        }
                        signal_msg0 = orjson.dumps(signal_msg0)
                        data_redis_client.rpush(f"{stg_cfg.cl_signal_order_name}:{coin_name}", signal_msg0)
                        feishu_info_to_show_diy(f"策略订单信号：{signal_diff}:{signal_msg}", feishu_url='https://open.larksuite.com/open-apis/bot/v2/hook/7062e115-7542-42f1-8649-426e1237aa78')

                if len(signal_list) == 0:
                    logger.error(f"策略运行失败，没有持仓信息")

                else:
                    signal_df = pd.DataFrame(signal_list)
                    signal_df['price_map'] = signal_df['coin_name'].map(lambda v: stg_cfg.price_ratio_mapping.get(v, 1))
                    signal_df['trade_time'] = pd.to_datetime(signal_df['now_ms'], unit='ms', utc=True).dt.strftime('%Y-%m-%d %H:%M:%S')
                    signal_df['volume_traded'] = signal_df['pos'] - signal_df['pos_raw']
                    signal_df['trade_price'] = signal_df['close'] / signal_df['price_map']
                    logger.info(f"策略运行完成：\n{signal_df}")
            except Exception as e:
                exc_info = traceback.format_exc()
                logger.error(f"to_send_redis_message异常！{e}\n{exc_info}")
                time.sleep(10)
                continue

            logger.info(f"5.发送策略和持仓情况-to-redis-")
            try:
                aim_pos_dict = pd.DataFrame(signal_list).to_dict(orient='records')
                aim_pos_dict = {v0['symbol']: orjson.dumps(v0) for v0 in aim_pos_dict}
                data_redis_client.hset(stg_cfg.cta_aim_position_name, mapping=aim_pos_dict)
                risk_data_rds_client.hset(stg_cfg.cta_aim_position_name, mapping=aim_pos_dict)
                logger.warning(f"to rds:key:{stg_cfg.cta_aim_position_name} symbol:aim_pos_dict")

            except Exception as e:
                exc_info = traceback.format_exc()
                logger.error(f"发送策略和持仓情况：to_send_redis_message异常！{e}\n{exc_info}")
                time.sleep(7)
                continue
            try:

                symbol_pos = {}
                for pos0 in now_cl_df_pos.to_dict('records'):
                    symbol = pos0['symbol']
                    symbol_pos.setdefault(symbol, []).append(pos0)

                data_redis_client.hset(stg_cfg.cta_signal_name, mapping={s0: orjson.dumps(v0) for s0, v0 in symbol_pos.items()})
                risk_data_rds_client.hset(stg_cfg.cta_signal_name, mapping={s0: orjson.dumps(v0) for s0, v0 in symbol_pos.items()})

                logger.warning(f"to rds:key:{stg_cfg.cta_signal_name} symbol:poslist")


            except Exception as e:
                exc_info = traceback.format_exc()
                logger.error(f"发送策略和持仓情况：to_send_redis_message异常！{e}\n{exc_info}")
                time.sleep(7)
                continue

            logger.info(f"6.更新策略统计-to-redis-")
            try:
                for code_id in local_df_jz_list.keys():
                    html_dir = stg_cfg.html_dir
                    df_jz0 = local_df_jz_list.get(code_id, pd.DataFrame())
                    df_pos0 = local_df_pos_list.get(code_id, pd.DataFrame())
                    df_res0 = pd.DataFrame(all_metrics_dict.get(code_id, pd.DataFrame()))

                    candle_begin_time_max = df_jz0['candle_begin_time'].max()
                    df_jz0['candle_begin_time'] = pd.to_datetime(df_jz0['candle_begin_time'],utc=True)
                    df_jz0 = df_jz0[df_jz0['candle_begin_time'] <= candle_begin_time_max]
                    # df_jz0.set_index('candle_begin_time', inplace=True)

                    df_pos0['candle_begin_time'] = pd.to_datetime(df_pos0['candle_begin_time'],utc=True)
                    df_pos0 = df_pos0[df_pos0['candle_begin_time'] <= candle_begin_time_max]
                    print(os.path.join(fr"{html_dir}",rf"{code_id}_pool_jz_pos.html"))
                    # print(df_jz0.tail())
                    # print(df_jz0.dtypes)
                    # print(df_pos0.tail())
                    # print(df_pos0.dtypes)
                    # exit()

                    render_jz_pos(df_jz0, df_pos0, df_res0, title_name=f"{code_id}", out_path=os.path.join(fr"{html_dir}",rf"{code_id}_pool_jz_pos.html"))

                # input()

            except Exception as e:
                exc_info = traceback.format_exc()
                logger.error(f"发送策略和持仓情况：to_send_redis_message异常！{e}\n{exc_info}")


            finally:

                next_time = pd.to_datetime(int(time.time()), unit='s', utc=True) + timedelta(minutes=1)
                logger.info(f"下次获取数据时间点:{(next_time).strftime('%Y-%m-%d %H:%M')}:00")
                time.sleep(7)
                continue

        run_cl_now_key = 0
        # 发送ping
        if int(time.time()) % 60 in [i for i in range(0, 60, 30)]:
            logger.info(f"发送-ping ")

            try:
                to_send_redis_message(channel=stg_cfg.channel_signal_name,
                                      message={'type': "ping_signal", "data": {}, "now_ms": int(time.time() * 1000)})
                time.sleep(0.5)
            except Exception as e:
                exc_info = traceback.format_exc()
                logger.error(f"发送-ping异常！{e}\n{exc_info}")
                time.sleep(10)
                continue

        time.sleep(1)


def run_main():
    global stg_cfg, data_redis_client, notify_queues, risk_data_rds_client
    notify_queues = {}
    # 加载配置
    stg_cfg = STG_Config.load_from_yaml(cfg_path)

    logger.info(f'策略 {stg_cfg.name} 开始运行！')

    while True:
        try:
            # 初始化日志
            init_log()

            risk_data_rds_client = redis.Redis(**stg_cfg.risk_data_rds_cfg)
            # 初始化数据数据库连接
            data_redis_client = redis.Redis(**stg_cfg.data_rds_cfg)
            if data_redis_client.ping():
                mul_stg_run_in()
        except Exception as e:
            ex_info = traceback.format_exc()
            logger.error(f"程序出错-退出\n{e}\n{ex_info}")
            time.sleep(10)


if __name__ == "__main__":

    try:
        run_main()
    except KeyboardInterrupt:
        logger.warning("检测到 Ctrl+C，准备退出...")
        graceful_shutdown()
    except Exception as e:
        ex_info = traceback.format_exc()
        logger.error(f"程序出错-退出\n{e}\n{ex_info}")
        sys.exit(1)
    finally:
        sys.exit(0)



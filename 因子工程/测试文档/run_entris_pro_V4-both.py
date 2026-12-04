from typing import Dict, List, Tuple, Set, Union, Any, Optional
import os
import sys
import traceback
import numpy as np
import pandas as pd
import talib
from datetime import datetime
from loguru import logger


# ==================== 必须放在所有 import 前面，强制单线程防止死锁 ====================
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

# from filter_pool import *
from factor_pool_channel_V2_raw import *

# ==================== 全局参数字典 ====================
all_params_entry_filters = {}
all_params_exit_signals = {}
all_params_exit_positions = {}

# 配置日志
logger.remove()
logger.add(sys.stderr, level="INFO")

# Pandas 显示配置
pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 10000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)

from exit_pool_2 import *
from exit_pool_2 import all_params_exit as all_params_exit_positions

from 因子工程.全流程运行文档.优化回测_V500_new import run_batch_single_stg


# ==================== 策略回测 ====================
if True:

    def get_market_data_path(code_id: str, frequency: str):
        MARKET_DATA_PATHS = {
            "BTCmain": rf"D:\贵金属_data\comex_{frequency}\BTCmain_{frequency}.csv",
            "ETHmain": rf"D:\贵金属_data\comex_{frequency}\ETHmain_{frequency}.csv",
            "DOGEmain": rf"D:\贵金属_data\comex_{frequency}\DOGEmain_{frequency}.csv",
            "GCmain": rf"D:\贵金属_data\comex_{frequency}\comex_GCmain_{frequency}.csv",
            "SImain": rf"D:\贵金属_data\comex_{frequency}\comex_SImain_{frequency}.csv",
            "CLmain": rf"D:\贵金属_data\comex_{frequency}\comex_CLmain_{frequency}.csv",
            "HGmain": rf"D:\贵金属_data\comex_{frequency}\comex_HGmain_{frequency}.csv",
            "ZSmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZSmain_{frequency}.csv",
            "ZLmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZLmain_{frequency}.csv",
            "ZMmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZMmain_{frequency}.csv",
            "ZWmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZWmain_{frequency}.csv",
            "ZRmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZRmain_{frequency}.csv",
            "ZCmain": rf"D:\贵金属_data\comex_{frequency}\comex_ZCmain_{frequency}.csv",
            "HSImain": rf"D:\贵金属_data\comex_{frequency}\comex_HSImain_{frequency}.csv",
            "HTImain": rf"D:\贵金属_data\comex_{frequency}\comex_HTImain_{frequency}.csv",
            "ESmain": rf"D:\贵金属_data\comex_{frequency}\comex_ESmain_{frequency}.csv",
            "NQmain": rf"D:\贵金属_data\comex_{frequency}\comex_NQmain_{frequency}.csv",
        }
        return MARKET_DATA_PATHS[code_id]


    def load_market_data(start: datetime, end: datetime, market_path: str, buffer_days: int) -> pd.DataFrame:
        market_df = pd.read_csv(market_path)
        if "volume" not in market_df.columns:
            market_df["volume"] = 0.0
        if np.any(np.isnan(market_df["close"])):
            raise ValueError("close 存在空值")
        for col in ['open', 'high', 'low']:
            market_df[col] = np.where(market_df[col].isna(), market_df['close'], market_df[col])
        for col in ['volume']:
            market_df[col] = np.where(market_df[col].isna(), 0, market_df[col])
        # market_df["datetime"] = pd.to_datetime(market_df["candle_begin_time"]).dt.tz_localize(None)
        market_df["datetime"] = pd.to_datetime(market_df["candle_begin_time"], utc=True)
        market_df['volume'] = market_df['volume'].astype('float')
        market_df = market_df[["datetime", "open", "high", "low", "close", "volume"]].copy()
        buffer_start = start - pd.Timedelta(days=buffer_days)
        market_df = market_df[(market_df["datetime"] >= pd.to_datetime(buffer_start, utc=True)) & (market_df["datetime"] <= pd.to_datetime(end, utc=True))].reset_index(drop=True)
        return market_df


    def split_signal_name(signal_name: str) -> Tuple[str, Union[str, int, float, bool]]:
        func_name, *_func_params = signal_name.split("^")
        func_params = []
        for param in _func_params:
            if param in ("True", "False"):
                func_params.append(param == "True")
            elif "." in param:
                func_params.append(round(float(param), 5))
            elif param.isdigit() or ("-" in param and param.replace("-", "").isdigit()):
                func_params.append(int(param))
            else:
                func_params.append(param)
        return func_name, *func_params


    def parse_and_collect_from_decoded_params(decoded_params: List[Dict | str]) -> Tuple[List[Dict], Dict[str, Set[str]]]:
        all_stg_params = []
        signals_to_precompute = {"filters": set(), "entries": set(), "exits": set()}
        for p in decoded_params:
            if isinstance(p, str):
                enf, ens, exs, exp, direction = p.split('&')
                enf = [i for i in enf.split('|') if i != ""]
                ens = [i for i in ens.split('|') if i != ""]
                exs = [i for i in exs.split('|') if i != ""]
                exp = [i for i in exp.split('|') if i != ""]
                s_name = p
            else:
                enf = p.get("EntryFilters", [])
                ens = p.get("EntrySignals", [])
                exs = p.get("ExitSignals", [])
                exp = p.get("ExitPositions", [])
                direction = p.get("Direction")
                s_name = f"{'|'.join(enf)}&{'|'.join(ens)}&{'|'.join(exs)}&{'|'.join(exp)}&{direction}"
            if direction not in ["long", "short","both"]:

                raise ValueError("direction 必须为 long 或 short")

            all_stg_params.append({"StrategyName": s_name, "EntryFilters": enf, "EntrySignals": ens, "ExitSignals": exs, "ExitPositions": exp, "Direction": direction})
            signals_to_precompute["filters"].update(enf)
            signals_to_precompute["entries"].update(ens)
            signals_to_precompute["exits"].update(exs)
        return all_stg_params, signals_to_precompute


    def resample_market_data(
            market_df: pd.DataFrame,
            inv: str
    ) -> Tuple[pd.DataFrame, pd.Series]:
        if inv == "15min":
            market_df_new = market_df
        else:
            market_df_new = market_df.resample(rule=inv, on="datetime", label='left', closed='left').agg(
                {
                    'open': 'first',
                    'high': 'max',
                    'low': 'min',
                    'close': 'last',
                    'volume': 'sum',
                })
            market_df_new.dropna(subset=["close"], inplace=True)
            market_df_new.reset_index(drop=False, inplace=True)

        return market_df_new


    def trans_data_to_base_time(
            signal_dict: Dict,
            inv_num: int,
            datetime_series: pd.Series,
            datetime_series_15: pd.Series,
            time_name="datetime",
            base_rule = '15min',
    ) -> Dict:
        if inv_num == 1:
            signal_dict_new = signal_dict
        else:
            _inv_num = inv_num - 1
            signal_df = pd.DataFrame({**{time_name: datetime_series}, **signal_dict}).set_index(time_name)

            signal_df_new = signal_df.resample(rule=base_rule).ffill(limit=_inv_num)
            signal_df_new = signal_df_new.reindex(datetime_series_15).shift(_inv_num)
            signal_dict_new = {}
            for col in signal_df_new.columns:
                a = signal_df_new[col].values
                if None in a :
                    ao = a.astype(object)
                    ao[pd.isna(ao)] = False
                    signal_dict_new[col] = ao.astype(bool)
                else:
                    signal_dict_new[col] = a

        return signal_dict_new


    def winsorize(data, qrange=(0.01, 0.99)):
        data = np.asarray(data)
        data_clean = np.where(np.isinf(data), np.nan, data)
        lower = np.nanpercentile(data_clean, qrange[0] * 100, axis=0)
        upper = np.nanpercentile(data_clean, qrange[1] * 100, axis=0)
        return np.clip(data, lower, upper)

    def standardize(data):
        data = np.asarray(data)
        mean = np.nanmean(data, axis=0)
        std = np.nanstd(data, axis=0)
        if isinstance(std, np.ndarray):
            std = np.where(std < 1e-12, 1, std)
        elif std < 1e-12:
            std = 1
        return (data - mean) / std

    from sklearn.cluster import KMeans

    def force_evaluate_signals(results_df, constraint_config, score_config):
        cond_list = [pd.Series([True] * len(results_df), index=results_df.index, name=0)]
        for obj_config in constraint_config:
            column_name = obj_config['name']
            column_threshold = obj_config["threshold"]
            column_direction = obj_config["direction"]
            if column_direction == -1:
                cond_series = results_df[column_name] <= column_threshold
            elif column_direction == 1:
                cond_series = results_df[column_name] >= column_threshold
            else:
                raise ValueError("direction 必须为 1 或 -1")
            cond_list.append(cond_series)
        filter_cond = pd.DataFrame(cond_list).all(axis=0)
        _results_df = results_df[filter_cond].reset_index(drop=True)
        if _results_df.empty:
            return _results_df
        rank_list = [pd.Series([0] * len(_results_df), index=_results_df.index, name=0)]
        for column_name, column_weight in score_config.items():
            if column_name.endswith("交易次数"):
                ori_series = np.sqrt(_results_df[column_name])
            else:
                ori_series = _results_df[column_name]
            rank_values = standardize(winsorize(ori_series.values, qrange=(0.001, 0.999)))
            rank_series = pd.Series(rank_values, index=ori_series.index, name=ori_series.name) * column_weight
            rank_list.append(rank_series)
        _results_df['score'] = pd.DataFrame(rank_list).sum(axis=0)
        return _results_df


    def find_cluster_structure(metrics_df, n_clusters, max_clusters, n_per_cluster, col_clusters, is_plot=False):
        _metrics_df = metrics_df.copy()
        _df = _metrics_df[col_clusters]
        _col_clusters = _df.columns[np.all(np.isfinite(_df), axis=0)]
        _df = _metrics_df[_col_clusters]
        _n_clusters = min(len(np.unique(_df, axis=0)), n_clusters)
        scaled_features = standardize(_df.values)
        kmeans = KMeans(n_clusters=_n_clusters, random_state=42)
        clusters = kmeans.fit_predict(scaled_features)
        _metrics_df['cluster'] = clusters
        clusters_list = (_metrics_df.groupby('cluster')['score'].mean().nlargest(max_clusters).index.tolist())
        results_df = (_metrics_df[_metrics_df['cluster'].isin(clusters_list)].sort_values(['score'], ascending=False).groupby('cluster').head(n_per_cluster))
        return results_df

# ==================== 辅助函数 ====================
def run_main_entry_long_or_short_or_both(filter_config):
    cpu_n = filter_config.get("mp_num_workers")
    m_list =  filter_config.get("m_list")
    cluster_config =  filter_config.get("cluster_config")
    score_config =  filter_config.get("score_config")
    constraint_config =  filter_config.get("constraint_config")
    backtest_config =  filter_config.get("backtest_config")
    inv_list = filter_config["inv_list"]
    test_num = filter_config["test_num"]
    if inv_list:
        TEST_SIGNALS = {
            _d: {k : [inv0+"+"+i for i in generate_signal_ids(k, v) for inv0 in inv_list  ] for k, v in _srcs.items()}
            for _d, _srcs in filter_config["test_signals"].items()
        }
    else:
        TEST_SIGNALS = {
            _direction: { s_func_name : [i for i in generate_signal_ids(s_func_name, s_func_cfg) ]  for s_func_name, s_func_cfg in signal_srcs.items()}
            for _direction, signal_srcs in filter_config["test_signals"].items()
        }

    _trail_exit = []
    for func_name in filter_config["trail_exit"]:
        if func_name in all_params_exit_positions.keys():
            _trail_exit.extend(generate_signal_ids(func_name, all_params_exit_positions[func_name]))
        else:
            _trail_exit.append(func_name)
    stg_signal_dict = {}
    for direction, test_signals_dict in TEST_SIGNALS.items():
        for signal_name, signal_id_list in test_signals_dict.items():
            stg_signal_dict[(direction,signal_name)] = []
            cl_list = []
            for entry_signal in signal_id_list:
                for exit_trail_func in _trail_exit:
                    if direction == "both":
                        if "long" in entry_signal:
                            cl_str0 = "&".join(['is_true_signal',
                             entry_signal,
                             entry_signal.replace("long","short"),
                             exit_trail_func,
                             direction
                             ])
                        elif "short" in entry_signal:
                            cl_str0 = "&".join(['is_true_signal',
                             entry_signal,
                             entry_signal.replace("short","long"),
                             exit_trail_func,
                             direction
                             ])
                    elif direction in ["long","short"]:
                        cl_str0 = "&".join([
                                            'is_true_signal',
                                            entry_signal,
                                            'is_false_signal',
                                            exit_trail_func,
                                            direction
                                            ])
                    else:
                        raise "direction -err!"

                    cl_list.append(cl_str0)
            else:
                stg_signal_dict[(direction, signal_name)] = cl_list
    save_dir = filter_config.get('save_dir')
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir,"raw_base_ft",), exist_ok=True)
    os.makedirs(os.path.join(save_dir,"ft_pool",), exist_ok=True)
    for code_id in filter_config.get("code_ids"):
        for frequency0 in filter_config.get("frequencys"):
            save_csv_path = os.path.join(save_dir,"raw_base_ft", f"{code_id}_{frequency0}.csv")
            save_ft_csv_path = os.path.join(save_dir,"ft_pool", f"过滤结果_{code_id}_{frequency0}.csv")
            for (dr,s_name) ,cl_list in stg_signal_dict.items():
                logger.info(rf"{code_id},{frequency0},{dr},{s_name},=={len(cl_list)}")
                data_path = get_market_data_path(code_id,frequency0)
                (_, _, _), all_metrics = run_batch_single_stg(
                    code_id,
                    {code_id:data_path},
                    cl_list[int(-1*test_num):],
                    backtest_config,
                    m_list,
                    cpu_n
                    )
                metrics_df_all =  pd.DataFrame(all_metrics)
                metrics_df = force_evaluate_signals(metrics_df_all, constraint_config, score_config)
                metrics_df.to_csv(save_csv_path,mode="a",header= False if  os.path.exists(save_csv_path) else True ,index=False)
                if metrics_df.empty:
                    continue
                _col_clusters = []
                for col in cluster_config.get("col_clusters"):
                    for df_col in  metrics_df.keys():
                        if col in df_col:
                            _col_clusters.append(df_col)

                group_best = find_cluster_structure(
                    metrics_df=metrics_df,
                    n_clusters=cluster_config.get('n_clusters'),
                    max_clusters=cluster_config.get('max_clusters'),
                    n_per_cluster=cluster_config.get('n_per_cluster'),
                    col_clusters=_col_clusters,
                    is_plot=False
                )
                if group_best.empty:
                    continue
                # print(group_best)
                group_best.to_csv(save_ft_csv_path,mode="a",header= False if  os.path.exists(save_ft_csv_path) else True ,index=False)
                # signal_window_metrics.append(group_best)
                # input()
                import gc
                gc.collect()
                logger.info(f"objects={len(gc.get_objects())}")


def run_main_filter_long_or_short_or_both(filter_config):
    cpu_n = filter_config.get("mp_num_workers")
    m_list =  filter_config.get("m_list")
    score_config =  filter_config.get("score_config")
    constraint_config =  filter_config.get("constraint_config")

    NS0 = 5
    NS = 5

    backtest_config =  filter_config.get("backtest_config")
    inv_list = filter_config["inv_list"]
    if inv_list:

        TEST_SIGNALS = {
            _d: {k : [inv0+"+"+i for i in generate_signal_ids(k, v) for inv0 in inv_list  ] for k, v in _srcs.items()}
            for _d, _srcs in filter_config["test_signals"].items()
        }

    else:
        TEST_SIGNALS = {
            _direction: { s_func_name : [i for i in generate_signal_ids(s_func_name, s_func_cfg) ]  for s_func_name, s_func_cfg in signal_srcs.items()}
            for _direction, signal_srcs in filter_config["test_signals"].items()
        }

    _trail_exit = []
    # for func_name in filter_config["trail_exit"]:
    #     if func_name in all_params_exit_positions.keys():
    #         _trail_exit.extend(generate_signal_ids(func_name, all_params_exit_positions[func_name]))
    #     else:
    #         _trail_exit.append(func_name)
    stg_signal_dict = {}
    for direction, test_signals_dict in TEST_SIGNALS.items():
        for signal_name, signal_id_list in test_signals_dict.items():
            stg_signal_dict[(direction,signal_name)] = []
            cl_list = []
            for _signal in signal_id_list:
                if len(_trail_exit):
                    for exit_trail_func in _trail_exit:
                        if direction == "both":
                            cl_str0 = "&".join(
                                [_signal,
                                 "is_true_signal",
                                 'is_false_signal',
                                 exit_trail_func,
                             direction
                             ])

                        elif direction in ["long","short"]:
                            cl_str0 = "&".join(
                                [_signal,
                                 "is_true_signal",
                                 'is_false_signal',
                                 exit_trail_func,
                             direction
                             ])
                        else:
                            raise "direction -err!"
                    cl_list.append(cl_str0)

                else:
                    if direction == "both":
                        cl_str0 = "&".join(
                            [_signal,
                             "is_true_signal",
                             'is_false_signal',
                             "",
                             direction
                             ])

                    elif direction in ["long", "short"]:
                        cl_str0 = "&".join(
                            [_signal,
                             "is_true_signal",
                             'is_false_signal',
                             "",
                             direction
                             ])
                    else:
                        raise "direction -err!"
                cl_list.append(cl_str0)

            else:
                stg_signal_dict[(direction, signal_name)] = cl_list

    save_dir = filter_config.get('save_dir')
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir,"raw_base_ft",), exist_ok=True)
    os.makedirs(os.path.join(save_dir,"ft_pool",), exist_ok=True)
    os.makedirs(os.path.join(save_dir,"ft_pool_end",), exist_ok=True)
    for code_id in filter_config.get("code_ids"):
        save_ftend_csv_path = os.path.join(save_dir,"ft_pool_end", f"过滤结果_{code_id}.csv")
        for frequency0 in filter_config.get("frequencys"):
            save_csv_path = os.path.join(save_dir, "raw_base_ft", f"{code_id}_{frequency0}.csv")
            save_ft_csv_path = os.path.join(save_dir, "ft_pool", f"过滤结果_{code_id}_{frequency0}.csv")

            for (dr,s_name) ,cl_list in stg_signal_dict.items():
                logger.info(rf"{code_id},{frequency0},{dr},{s_name},=={len(cl_list)}")
                data_path = get_market_data_path(code_id,frequency0)
                (_, _, _), all_metrics = run_batch_single_stg(
                    code_id,
                    {code_id:data_path},
                    cl_list[:],
                    backtest_config,
                    m_list,
                    cpu_n
                    )
                df_metrics = pd.DataFrame(all_metrics)
                df = force_evaluate_signals(df_metrics, constraint_config, score_config)
                df.to_csv(save_csv_path, mode="a", header=False if os.path.exists(save_csv_path) else True, index=False)
                if df.empty:
                    continue
                df['策略名称'] = df['策略名称'].fillna('')
                df = df[df['策略名称'] != ""].copy()

                df["策略名称_raw"] = df['策略名称'].copy()
                df['direction'] = df['策略名称_raw'].apply(lambda x: x.split("&")[-1]) if "direction" not in df.columns else df['direction']
                df['f_name0'] = df['策略名称_raw'].apply(lambda x: (x.split("&")[0]).split("^")[0]) if "f_name0" not in df.columns else df['f_name0']
                df['f_name_period'] = df['f_name0'].apply(lambda x: x.split("+")[0]) if "f_name_period" not in df.columns else df['f_name_period']
                df['f_name_func'] = df['f_name0'].apply(lambda x: x.split("+")[1]) if "f_name_func" not in df.columns else df['f_name_func']

                df = df.sort_values(['累计收益率%', 'f_name_period'], ascending=True)
                all_df_list = []

                for dr, df0 in df.groupby([ 'f_name_period', 'f_name0']):
                    df00 = df0.tail(NS0)
                    all_df_list.append(df00)

                else:

                    dfall = pd.concat(all_df_list)
                    dfall = dfall.reset_index(drop=True)
                    dfall['symbol'] = code_id
                    dfall.to_csv(save_ft_csv_path, mode="a", header=False if os.path.exists(save_ft_csv_path) else True, index=False)
                import gc
                gc.collect()
                logger.info(f"objects={len(gc.get_objects())}")
        else:
            dfall = pd.read_csv(save_ft_csv_path)

            print("*" * 100)
            print(rf"精细过滤！！！")
            ls_list_all = []
            for gg, df00 in dfall.groupby(['direction', 'f_name_period']):

                print(df00.describe())
                df = df.sort_values(['累计收益率%', 'calmar比率'], ascending=True)

                con1 = df00['交易胜率%'] > df00['交易胜率%'].quantile(0.5)
                con2 = df00['交易次数'] > df00['交易次数'].quantile(0.5)
                ls_list = []
                ls_list.append(df00[con1 & con2].tail(NS * 2))
                ls_list.append(df00[con1 & ~con2].tail(NS))
                ls_list.append(df00[~con1 & con2].tail(NS))

                dfall0 = pd.concat(ls_list)
                ls_list_all.append(dfall0)
                print(dfall0.describe())
            else:
                dfall = pd.concat(ls_list_all)
                print(dfall.describe())
                print(save_ftend_csv_path, "done!")
                dfall.to_csv(save_ftend_csv_path, mode="a", header=False if os.path.exists(save_ftend_csv_path) else True, index=False)



if __name__ == "__main__":


    test_signals = {
    "both": {
        **right_direct_long,
        **right_2madiff_long,
        },
        # "long": {
        #
        # # **right_direct_long,
        # # **right_2madiff_long,
        #
        #
        # },
        # "short": {
        #
        #     # **right_direct_short,
        #     # **right_2madiff_short,
        #
        #
        # },
    }

    test_signals0 = {
        "both": {
            # **MOM_long_dict,
            # **MOM_right_direct_long,
            # **MOM_left_direct_long,
        },
        # "long": {
        #     # **MOM_long_dict,
        #     # **MOM_right_direct_long,
        #     # **MOM_left_direct_long,
        #     # **{k:v for k,v in MOM_right_direct_long.items() if "_SMI_K" in k},
        #     # **{k:v for k,v in MOM_left_direct_long.items() if "_SMI_K" in k}
        #
        # },
        # "short": {
        #     # **MOM_short_dict,
        #     # **MOM_right_direct_short,
        #     # **MOM_left_direct_short,
        #     # **{k: v for k, v in MOM_right_direct_short.items() if "_SMI_K" in k},
        #     # **{k: v for k, v in MOM_left_direct_short.items() if "_SMI_K" in k}
        #
        # },
    }
    code_ids = ["BTCmain","ETHmain","DOGEmain","GCmain","CLmain", "SImain",  "HGmain", "NQmain", "ZSmain", "ZMmain", "ZLmain", "ZWmain"][:3]#"ESmain",
    time_range = ("2026-7-01", "2026-11-25")

    WINDOWS_LABEL = f"{pd.to_datetime(time_range[0],utc =True):%Y%m%d}_{pd.to_datetime(time_range[1],utc =True):%Y%m%d}"
    sys.path.append(rf'D:\stg_multi_factor_nick\因子工程')
    r_dir = r'因子工程.测试文档.'
    m_list = [f"{r_dir}filter_pool", f"{r_dir}factor_pool_channel_V2_raw", f"{r_dir}exit_pool_2"]
# ("    策略名称, 开始时间, 结束时间, 累计收益率 %, 年化收益率 %, 最大回撤 %, 最大回撤持续天数, 最大回撤修复天数, sharpe比率, sortino比率, calmar比率, 年化波动率 %, 日波动率 %, 持仓比率 %, 均持bars, "
#  "交易次数, 均持天数, 分段corr一阶, 分段corr方向, max_period_sum_rate, 交易胜率 %, 盈亏比, ln盈亏比, 分段胜率 %, bar胜率 %, 最大连续盈利次数, 最大连续亏损次数, 交易成本占比 %,)
# "
    if 1:
        filter_config = {
            "backtest_config": {"fees": 0.0008, "transaction_cost": 0.0008, "rf": 0.00, "jz_mode": "d",
                                "base_time_inv": "15min", "resample_rule": "1MS", "his_buff_days": 30,
                                "start": time_range[0], "end": time_range[1]},
            "mp_num_workers": 3,
            "test_num": 3000,
            "m_list": m_list,
            "code_ids": code_ids,
            "frequencys": ["15min"],
            "inv_list": ["15min", "30min", "1h"][:1],
            "entry_filters": [],
            "entry_signals": [],
            "exit_signals": [],
            "trail_exit": ["trailing_stop"],
            "test_signals": test_signals,

            "constraint_config": [
                {"name": "calmar比率", "threshold": 1, "direction": 1},
                {"name": "交易次数", "threshold": 20, "direction": 1},
                # {"name": "最大连续盈利次数", "threshold": 4, "direction": 1},
                {"name": "最大连续亏损次数", "threshold": 10, "direction": -1},
                {"name": "最大回撤%", "threshold": 15, "direction": -1},
                {"name": "交易成本占比%", "threshold": 40, "direction": -1},
                {"name": "max_period_sum_rate", "threshold": 75, "direction": -1},
            ],
            "score_config": {"sortino比率": 1 / 6,
                             "calmar比率": 1 / 6,
                             "分段胜率%": 1 / 3,
                             "最大回撤修复天数": -1 / 3},
            "cluster_config": {"n_clusters": 8,
                               "max_clusters": 8,
                               "n_per_cluster": 3,
                               "col_clusters": ["分段corr一阶", "交易次数", "均持天数", "交易胜率%", "ln盈亏比", "分段胜率%", "calmar比率", "最大连续盈利次数", "最大连续亏损次数",
                                                "max_period_sum_rate"]},
        }

        filter_config.update({"mp_num_workers": 5,})
        save_dir = r"D:\stg_multi_factor_nick\run_data_result\signal-V3-11month-trailing_stop-crypto"
        os.makedirs(save_dir, exist_ok=True)
        filter_config.update({"save_dir": save_dir})
        run_main_entry_long_or_short_or_both(filter_config)

    if 0*1:
        filter_config = {
            "backtest_config": {"fees": 0.0008, "transaction_cost": 0.0008, "rf": 0.00, "jz_mode": "d",
                                "base_time_inv": "15min", "resample_rule": "1MS", "his_buff_days": 30,
                                "start": time_range[0], "end": time_range[1]},
            "mp_num_workers": 3,
            "test_num": 100,
            "m_list": m_list,
            "code_ids": code_ids,
            "frequencys": ["15min"],
            "inv_list": ["15min", "30min", "1h"][:],
            "entry_filters": [],
            "entry_signals": [],
            "exit_signals": [],
            "trail_exit": [],
            "test_signals": test_signals,

            "constraint_config": [
                {"name": "calmar比率", "threshold": 1, "direction": 1},
                {"name": "交易次数", "threshold": 20, "direction": 1},
                # {"name": "最大连续盈利次数", "threshold": 4, "direction": 1},
                {"name": "最大连续亏损次数", "threshold": 10, "direction": -1},
                {"name": "最大回撤%", "threshold": 15, "direction": -1},
                {"name": "交易成本占比%", "threshold": 40, "direction": -1},
                {"name": "max_period_sum_rate", "threshold": 75, "direction": -1},
            ],
            "score_config": {"sortino比率": 1 / 6,
                             "calmar比率": 1 / 6,
                             "分段胜率%": 1 / 3,
                             "最大回撤修复天数": -1 / 3},
            "cluster_config": {"n_clusters": 8,
                               "max_clusters": 8,
                               "n_per_cluster": 3,
                               "col_clusters": ["分段corr一阶", "交易次数", "均持天数", "交易胜率%", "ln盈亏比", "分段胜率%", "calmar比率", "最大连续盈利次数", "最大连续亏损次数",
                                                "max_period_sum_rate"]},
        }

        filter_config.update({"mp_num_workers": 8,})

        save_dir = r"D:\stg_multi_factor_nick\run_data_result\filter-V3-11month-trailing_stop-crypto"
        os.makedirs(save_dir, exist_ok=True)
        filter_config.update({"save_dir": save_dir})
        run_main_filter_long_or_short_or_both(filter_config)

"""
rolling_jz_func
================

滚动净值持仓排名 - 锚点计算 + 全 bar 广播

业务逻辑
--------
1. 每日 anchor_time (默认 22:00) 计算各策略过去 rolling_n 天的相对净值变化, 横向排名
2. 排名结果在该日 22:00 -> 次日 22:00 之间的所有 bar 上保持不变 (forward-fill)
3. 每个 bar 都输出排名 + 对应排名位置策略的"该 bar 实际净值"

适用: 输入 15min/1h/任意频率 K线, 输出与输入行数相同, 每行带当时排名与对应策略净值。
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import talib


def rolling_jz_func0(
    mk_data: pd.DataFrame,
    stg_names: Optional[List[str]] = None,
    anchor_time: str = '22:00:00',
    rolling_n: int = 10,
    ascending: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    if stg_names is None:
        stg_names = ['stgname_1', 'stgname_2', 'stgname_3', 'stgname_4']

    anchor_ts = pd.to_datetime(anchor_time).time()
    n_stg = len(stg_names)

    # 1) 全量数据 (所有 bar) + 仅锚点数据 (每日 anchor_time 那根)
    full = (
        mk_data
        .assign(candle_begin_time=lambda x: pd.to_datetime(x['candle_begin_time']))
        .set_index('candle_begin_time')
        .sort_index()
    )
    jz_full = full[stg_names]
    jz_anchor = jz_full.loc[jz_full.index.time == anchor_ts]

    # 2) 在锚点上计算 pct_change (rolling_n 个 anchor = rolling_n 天) + 横向排名
    ranks_anchor = (
        jz_anchor
        .pct_change(rolling_n)
        .rank(axis=1, ascending=ascending, method='first')
    )

    # 3) 锚点上 rank_k -> 策略名 (按 rank 升序重排列)
    #    warmup 行 (前 rolling_n 个锚点, pct_change=NaN) 整行置 pd.NA, 避免错误广播
    order = np.argsort(ranks_anchor.values, axis=1)
    stg_arr = np.array(stg_names)
    rank_at_anchor_df = pd.DataFrame(
        stg_arr[order],
        index=jz_anchor.index,
        columns=[f'rank_{k}' for k in range(1, n_stg + 1)],
    )
    warmup_mask = ranks_anchor.isna().any(axis=1)
    rank_at_anchor_df[warmup_mask] = pd.NA

    # 4) 广播: reindex 到全量时间轴 + forward-fill
    #    每个 22:00 的排名生效到次日 22:00 之前的所有 bar
    rank_df = rank_at_anchor_df.reindex(jz_full.index).ffill()

    # 5) 每个 bar 的 jz_rank_k = 该 bar 时刻 rank_k 策略的实际净值 (逐 bar 变化)
    stg_to_col = {s: i for i, s in enumerate(stg_names)}
    jz_arr = jz_full.values
    rank_jz_data = {}
    for k in range(1, n_stg + 1):
        col_idx = rank_df[f'rank_{k}'].map(stg_to_col).fillna(-1).astype(int).values
        valid = col_idx >= 0
        values = np.full(len(jz_full), np.nan)
        if valid.any():
            row_arr = np.arange(len(jz_full))[valid]
            values[valid] = jz_arr[row_arr, col_idx[valid]]
        rank_jz_data[f'jz_rank_{k}'] = values

    rank_jz_df = pd.DataFrame(
        rank_jz_data,
        index=jz_full.index,
        columns=[f'jz_rank_{k}' for k in range(1, n_stg + 1)],
    )

    return rank_df, rank_jz_df


def rolling_jz_func(
    mk_data: pd.DataFrame,
    stg_names: Optional[List[str]] = None,
    anchor_time: str = '22:00:00',
    rolling_n: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    if stg_names is None:
        stg_names = ['stgname_1', 'stgname_2', 'stgname_3', 'stgname_4']

    mk_data = mk_data[['candle_begin_time',"close","open"]+stg_names].copy()
    mk_data['candle_begin_time'] = pd.to_datetime(mk_data['candle_begin_time'])

    anchor_ts = pd.to_datetime(anchor_time,utc=True).time()

    # con = (mk_data['candle_begin_time'].dt.weekday == 0) & (mk_data['candle_begin_time'].dt.time == anchor_ts)
    con = (mk_data['candle_begin_time'].dt.time == anchor_ts)

    n_stg = len(stg_names)
    rank_cols = [f'rank_{k}' for k in range(1, n_stg + 1)]
    jz_cols = [f'jz_rank_{k}' for k in range(1, n_stg + 1)]

    # 1) 全量数据 + 策略列重命名为 cl_0..N (统一处理)
    full = mk_data.sort_values('candle_begin_time').reset_index(drop=True)
    cols_map = {s: f"cl_{ix}" for ix, s in enumerate(stg_names)}
    full = full.rename(columns=cols_map)
    cl_names = list(cols_map.values())

    # 2) time_anchor: 每个 bar 所属的"最近 anchor_time 时段"时间戳

    full.loc[con,'time_anchor'] = full['candle_begin_time']

    full['time_anchor'] = full['time_anchor'] .ffill()

    # 第一个 anchor 之前的 bar 没有"所属时段", 丢弃
    full = full.dropna(subset=['time_anchor']).reset_index(drop=True)

    # 3) yz = 过去 rolling_n 个 bar 的 pct_change + shift(1) 防未来函数
    #    保留 NaN 用于 warmup 检测 (前 rolling_n+1 个 bar 全 NaN)
    yz_full = full.copy()
    yz_full[cl_names] = yz_full[cl_names].pct_change(rolling_n)/yz_full[cl_names].rolling(rolling_n,min_periods=2).std()
    # yz_full[cl_names] = yz_full[cl_names].rolling(rolling_n,min_periods=2).std()
    yz_full[cl_names] = yz_full[cl_names].shift(1).fillna(0)
    yz_pct_full = full.copy()
    yz_pct_full[cl_names] = yz_pct_full[cl_names].pct_change(1).fillna(0)

    # 4) 按 time_anchor 分组: 锚点 bar 处用 yz 排名, 组内所有 bar 输出
    rank_name_df = pd.DataFrame(index=full.index, columns=rank_cols, dtype=object)
    rank_jz_df = pd.DataFrame(index=full.index, columns=jz_cols, dtype=float)

    for a_t, v0 in yz_pct_full.groupby('time_anchor', sort=False):
        # 4.1 锚点 bar (组第一行) 的 yz 值
        yz_at_anchor = yz_full.loc[v0.index[0], cl_names]
        # warmup: yz 含 NaN (历史不足 rolling_n+1), 跳过该时段, 输出保持 NaN
        if yz_at_anchor.isna().any():
            continue
        ranked_cl = yz_at_anchor.sort_values(ascending=True).index.tolist()
        # 4.2 按 yz 排名: ascending=False (默认) -> pct_change 最大排第 1 (动量)

        # 4.3 组内所有 bar: 按排名顺序填入策略名 + 该 bar 该策略的实际净值
        for k, cl in enumerate(ranked_cl, start=1):
            rank_name_df.loc[v0.index, f'rank_{k}'] = cl
            rank_jz_df.loc[v0.index, f'jz_rank_{k}'] = v0[cl].values

    # 5) 用 candle_begin_time 作 index 输出
    out_index = pd.Index(full['candle_begin_time'].values, name='candle_begin_time')
    rank_name_df.index = out_index
    rank_jz_df.index = out_index
    rank_jz_df =( rank_jz_df+1).cumprod()

    return rank_name_df, rank_jz_df

def rolling_jz_func(
    mk_data: pd.DataFrame,
    stg_names: Optional[List[str]] = None,
    anchor_time: str = '22:00:00',
    rolling_n: int = 10,
    group_N: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    if stg_names is None:
        stg_names = ['stgname_1', 'stgname_2', 'stgname_3', 'stgname_4']

    mk_data = mk_data[['candle_begin_time',"close","open"]+stg_names].copy()
    # mk_data = mk_data[['candle_begin_time']+stg_names].copy()
    mk_data['candle_begin_time'] = pd.to_datetime(mk_data['candle_begin_time'])


    anchor_ts = pd.to_datetime(anchor_time,utc=True).time()

    # con = (mk_data['candle_begin_time'].dt.weekday == 0) & (mk_data['candle_begin_time'].dt.time == anchor_ts)
    con = (mk_data['candle_begin_time'].dt.time == anchor_ts)


    # 1) 全量数据 + 策略列重命名为 cl_0..N (统一处理)
    full = mk_data.sort_values('candle_begin_time').reset_index(drop=True)
    cols_map = {s: f"cl_{ix}" for ix, s in enumerate(stg_names)}
    full = full.rename(columns=cols_map)
    cl_names = list(cols_map.values())

    # 2) time_anchor: 每个 bar 所属的"最近 anchor_time 时段"时间戳

    full.loc[con,'time_anchor'] = full['candle_begin_time']

    full['time_anchor'] = full['time_anchor'] .ffill()

    full['std'] = talib.STDDEV(full['close'],rolling_n)
    # 第一个 anchor 之前的 bar 没有"所属时段", 丢弃
    full = full.dropna(subset=['time_anchor']).reset_index(drop=True)

    # 3) yz = 过去 rolling_n 个 bar 的 pct_change + shift(1) 防未来函数
    #    保留 NaN 用于 warmup 检测 (前 rolling_n+1 个 bar 全 NaN)
    # yz_full[cl_names] = yz_full[cl_names].pct_change(rolling_n)/yz_full[cl_names].rolling(rolling_n,min_periods=2).std()
    # yz_full[cl_names] = yz_full[cl_names].pct_change(1).rolling(rolling_n,min_periods=2).mean()
    # yz_full[cl_names] = yz_full[cl_names].apply(lambda v: talib.MA(v.pct_change(1),rolling_n)/talib.STDDEV(v.pct_change(1),rolling_n))
    # yz_full[cl_names] = yz_full[cl_names].apply(lambda v: talib.MA(v.pct_change(1),rolling_n)/talib.STDDEV(v.pct_change(1),rolling_n))
    yz_full = full.copy()
    # yz_full[cl_names] = yz_full[cl_names].apply(lambda v: talib.ROC(v,rolling_n))

    eps = 1e-9  # 近似0阈值，按需调整
    roc1 = yz_full[cl_names].apply(lambda v: talib.ROC(v, rolling_n))
    roc2 = yz_full[cl_names].apply(lambda v: talib.ROC(v, rolling_n * 20))
    keep = roc1.abs().ge(eps) | roc1.isna()  # NaN不借，|roc1|>=eps 保留roc1
    yz_full[cl_names] = roc1.where(keep, roc2)
    # yz_full[cl_names] = yz_full[cl_names].apply(lambda v: v.replace(0,np.nan).ffill() )
    yz_full[cl_names] = yz_full[cl_names].shift(1).fillna(0)
    yz_pct_full = full.copy()
    yz_pct_full[cl_names] = yz_pct_full[cl_names].pct_change(1).fillna(0)

    # 4) 按 time_anchor 分组: 锚点 bar 处用 yz 排名, 组内所有 bar 输出
    rank_name_df = pd.DataFrame(index=full.index)
    rank_jz_df = pd.DataFrame(index=full.index )

    for a_t, v0 in yz_pct_full.groupby('time_anchor', sort=False):
        # print(v0.head())
        # print(v0.tail())
        # print(v0.index[:5])
        # print(v0.index[-5:])
        st_index = v0.index[0]

        yz_at_anchor = yz_full.loc[v0.index[0], cl_names]
        if yz_at_anchor.isna().any():
            continue
        ranked_yz_df0 = yz_at_anchor.sort_values(ascending=True)

        for ix,cls0 in enumerate(np.array_split(ranked_yz_df0.index.tolist(), group_N)):
            gjz = v0[cls0].mean(axis=1)
            if gjz[st_index] ==0:
                gjz = gjz
            rank_name_df.loc[v0.index, f'rank_{ix+1}'] = str(cls0)
            rank_jz_df.loc[v0.index, f'jz_rank_{ix+1}'] = gjz*0.9995

    # 5) 用 candle_begin_time 作 index 输出
    out_index = pd.Index(full['candle_begin_time'].values, name='candle_begin_time')
    rank_name_df.index = out_index
    rank_jz_df.index = out_index
    rank_jz_df =( rank_jz_df+1).cumprod()

    return rank_name_df, rank_jz_df



# ==============================================================
#                           Demo
# ==============================================================

def _make_demo_data(n_days: int = 30, seed: int = 42) -> pd.DataFrame:
    """构造 demo 数据: n_days 天的 15min K线 + 4 条策略净值曲线"""
    rng = np.random.default_rng(seed)
    bars_per_day = 96  # 15min freq
    times = pd.date_range('2026-01-01 00:00', periods=n_days * bars_per_day, freq='15min')

    return pd.DataFrame({
        'candle_begin_time': times,
        'open': 1.0,
        'close': 1.0,
        'stgname_1': np.cumprod(1 + rng.normal(0.0010, 0.003, len(times))),
        'stgname_2': np.cumprod(1 + rng.normal(0.0005, 0.003, len(times))),
        'stgname_3': np.cumprod(1 + rng.normal(0.0008, 0.003, len(times))),
        'stgname_4': np.cumprod(1 + rng.normal(0.0012, 0.003, len(times))),
    })


if __name__ == '__main__':
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 9999)
    pd.set_option('mode.chained_assignment', None)

    mk_data = _make_demo_data(n_days=15, seed=42)

    print('=' * 80)
    print(f'输入 mk_data: {len(mk_data)} 行 ({mk_data.index.size} 个 15min bar)')
    print('=' * 80)
    print(mk_data.head(3))
    print('    ...')
    print(mk_data.tail(3))

    rank_df, rank_jz_df = rolling_jz_func(mk_data, rolling_n=5)

    print('\n' + '=' * 80)
    print(f'rank_df: {len(rank_df)} 行 (与输入行数一致)')
    print('rank_1 在每个 bar 的取值 (= 该 bar 时刻应持有的策略, 在 22:00 刷新):')
    print('=' * 80)
    # 抽样查看: 跨越一个 22:00 锚点
    sample_times = pd.date_range('2026-01-06 21:45', periods=6, freq='15min')
    print(rank_df.loc[sample_times])

    print('\n' + '=' * 80)
    print('rank_jz_df: 对应排名位置上的策略净值 (逐 bar 变化)')
    print('=' * 80)
    print(rank_jz_df.loc[sample_times])

    print('\n' + '=' * 80)
    print('业务解读: 在锚点之间 rank 不变, jz 逐 bar 跟随策略实际净值')
    print('=' * 80)
    print(f'\n[2026-01-06 22:00 锚点] 当日排名:')
    anchor_ts = pd.Timestamp('2026-01-06 22:00:00')
    if anchor_ts in rank_df.index:
        for k in range(1, 5):
            stg = rank_df.at[anchor_ts, f'rank_{k}']
            jz = rank_jz_df.at[anchor_ts, f'jz_rank_{k}']
            print(f'    rank_{k}: {stg}  (净值 {jz:.4f})')
        print(f'    -> 下个时段(到次日 22:00 前)应持有: {rank_df.at[anchor_ts, "rank_1"]}')

        print(f'\n[2026-01-06 22:15 (锚点后第 1 个 bar)] 排名不变, 净值已变化:')
        next_ts = anchor_ts + pd.Timedelta('15min')
        if next_ts in rank_df.index:
            for k in range(1, 5):
                stg = rank_df.at[next_ts, f'rank_{k}']
                jz = rank_jz_df.at[next_ts, f'jz_rank_{k}']
                print(f'    rank_{k}: {stg}  (净值 {jz:.4f})')

import numpy as np
import talib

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

def cross_ls(yz1, yz2):
    con = cross_long(yz1, yz2)
    con &= cross_short(yz1, yz2)
    return con

def cumsum_tp_ql(df,cal_yz,n1,n2):
    df["up"] = df[cal_yz].rolling(n1).quantile(1 - n2)
    df["dn"] = df[cal_yz].rolling(n1).quantile(n2)

    df['JC'] = np.where(cross_long(df[cal_yz], df["up"]), 1, 0)
    df['SC'] = np.where(cross_short(df[cal_yz], df["dn"]), 1, 0)

    df['JC_SUM'] = df['JC'].rolling(int(n1 * 1.5)).sum()
    df['SC_SUM'] = df['SC'].rolling(int(n1 * 1.5)).sum()
    del df['JC'], df['SC']
    return df['JC_SUM'] ,df['SC_SUM']


def open_stop_long_func01(df0,n1=5,fx = "long"):
    if fx == "long":
        df0.loc[(df0["pos"] >0), "_op"] = df0["close"]*(1-n1/100)
        df0["opl"] = df0["_op"].ffill().fillna(0)
        del df0["_op"]
        return df0["opl"]

def open_stop_long_func01_pro(df, n1=2, fx="long"):
    up_pct = n1 / 100
    pct_n = n1 / 100
    if fx == "long":
        df.loc[(df["pos"] > 0), "_op"] = df["close"]
        df["__op"] = df["_op"].ffill().fillna(0)
        df.loc[(df["pos"] > 0), "opl"] = df["close"] * (1 - pct_n)
        df.loc[(df['close']  > df['__op']*(1+up_pct)), "opl"] = df["__op"]
        del df["__op"]
        del df["_op"]

        return df["opl"]

def open_stop_long_func01_pro1(df, n1=2, fx="long"):
    up_pct = n1 / 100
    pct_n = n1 / 100
    if fx == "long":
        df.loc[(df["pos"] > 0), "_op"] = df["close"]
        df["__op"] = df["_op"].ffill().fillna(0)
        df.loc[(df["pos"] > 0), "opl"] = df["close"] * (1 - pct_n)
        df.loc[(df['close']  > df['__op']*(1+up_pct)), "opl"] = df["__op"]
        df["opl"] = df["opl"].ffill()

        del df["__op"]
        del df["_op"]

        return df["opl"]


def stc_rsi_tp_long_pro(df, m=[450, 14, 70, 2, 1]):

    c1, c2, c3, c4, c5 = m
    df['pos'] = np.nan

    df["yz0"],_ = talib.STOCHRSI(df["close"], timeperiod=int(c1),fastk_period=5,fastd_period=3)
    df["yz1"],_ = talib.STOCHRSI(df["close"], timeperiod=int(c1*2),fastk_period=5,fastd_period=3)
    df["yz2"] = talib.WMA(df["yz1"]-df['yz0'], 3)


    df['JC_SUM1'], df['SC_SUM1'] = cumsum_tp_ql(df, 'yz0', int(c2), c3/100)
    df['JC_SUM2'], df['SC_SUM2'] = cumsum_tp_ql(df, 'yz1', int(c2), c3/100)
    df['JC_SUM3'], df['SC_SUM3'] = cumsum_tp_ql(df, 'yz2', int(c2), c3/100)

    df['JC_SUM'] = df['JC_SUM1']+df['JC_SUM2']+df['JC_SUM3']#+df['JC_SUM4']
    df['SC_SUM'] = df['SC_SUM1']+df['SC_SUM2']+df['SC_SUM3']#+df['SC_SUM4']

    df.loc[(df['JC_SUM'] >= int(c4)) & (df['JC_SUM'].diff(1) > 0), f'pos'] = 1
    df.loc[(df['SC_SUM'] >= int(c4)) & (df['SC_SUM'].diff(1) > 0), f'pos'] = 0
    df["op"] = open_stop_long_func01(df, c5)
    df.loc[cross_short(df['close'], df["op"]), "pos"] = 0  # 优化项

    df["op1"] = open_stop_long_func01_pro(df, c5)
    df.loc[cross_short(df['close'], df["op1"]), "pos"] = 0  # 优化项
    return df

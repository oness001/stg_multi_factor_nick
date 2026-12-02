import numpy as np
import pandas as pd


fastperiod_list = [round(i) for i in np.arange(6,20,2)] + [round(i) for i in np.arange(20,60,5)] + [round(i) for i in np.arange(60,240,10)]
slowperiod_list = [round(i, 1) for i in np.arange(1.4,3,0.2)]
signalperiod_list = [round(i, 1) for i in np.arange(0.6,1.5,0.1)]
macd_list = []
for i in fastperiod_list:
    for j in slowperiod_list:
        for k in signalperiod_list:
            macd_list.append([i, round(i*j), round(i*k)])
macd_array = np.unique(np.array(macd_list), axis=0)
fast_slow_array = np.unique(macd_array[:, :2], axis=0)
timeperiod_array = np.unique(macd_array[:, :1], axis=0)
time_signal_array = np.unique(macd_array[:, [0,2]], axis=0)

timeperiod_list = [round(i) for i in np.arange(6,20,2)] + [round(i) for i in np.arange(20,60,5)] + [round(i) for i in np.arange(60,240,10)]
atrperiod_list = [round(i, 1) for i in np.arange(0.4,1.3,0.2)]
multiplier_list = [round(i, 1) for i in np.arange(1.5,4,0.2)]
threshold_list = [round(i, 1) for i in np.arange(1,3,0.2)]
timeperiod_mul_list = []
for i in timeperiod_list:
    for j in atrperiod_list:
        for k in multiplier_list:
            for l in threshold_list:
                timeperiod_mul_list.append([i, round(i*j), k, l])
timeperiod_mul_array = np.unique(np.array(timeperiod_mul_list), axis=0)
ma_atr_array = np.unique(timeperiod_mul_array[:, [0,1,3]], axis=0)
kc_array = np.unique(timeperiod_mul_array[:, :3], axis=0)
bb_array = np.unique(timeperiod_mul_array[:, [0,2]], axis=0)
trix_signal_array = np.unique(timeperiod_mul_array[:, :2], axis=0)

column_dtype = {'firstperiod': 'int64', 'secondperiod': 'int64', 'signalperiod': 'int64', 'upper': 'float64', 'lower': 'float64', 'mid': 'float64', 'ma_type': 'object'}
firstperiod_list = [round(i) for i in np.arange(6,20,2)] + [round(i) for i in np.arange(20,60,5)] + [round(i) for i in np.arange(60,240,10)]
secondperiod_list = [round(i, 1) for i in np.arange(0.3,1.0,0.1)]
signalperiod_list = [round(i, 1) for i in np.arange(0.3,1.0,0.1)]
threshold_list = [round(i, 1) for i in np.arange(0,50,5)]
ma_type_list = ["SMA", "EMA"]
tsi_list = []
for i in firstperiod_list:
    for j in secondperiod_list:
        for k in signalperiod_list:
            for l in threshold_list:
                for m in ma_type_list:
                    tsi_list.append([i, round(i*j), round(i*k), l, - l, 0, m])
tsi_df = pd.DataFrame(tsi_list, columns=column_dtype.keys()).astype(column_dtype).drop_duplicates()
tsi_signal_df = tsi_df[['firstperiod', 'secondperiod', 'signalperiod', 'ma_type']].drop_duplicates()
tsi_neutral_df = tsi_df[['firstperiod', 'secondperiod', 'upper', 'lower', 'ma_type']].drop_duplicates()
tsi_over_df = tsi_df[['firstperiod', 'secondperiod', 'mid', 'ma_type']].drop_duplicates()
first_second_df = tsi_df[['firstperiod', 'secondperiod']].drop_duplicates()
adx_threshold_df = tsi_df[['firstperiod', 'upper']].drop_duplicates()

column_dtype = {'fastkperiod': 'int64', 'slowkperiod': 'int64', 'slowdperiod': 'int64', 'upper': 'float64', 'lower': 'float64', 'mid': 'float64', 'ma_type': 'object'}
fastkperiod_list = [round(i) for i in np.arange(8,30,3)] + [round(i) for i in np.arange(30,260,10)]
slowkperiod_list = [round(i, 1) for i in np.arange(0.3,1.0,0.1)]
slowdperiod_list = [round(i, 1) for i in np.arange(0.3,1.0,0.2)]
threshold_list1 = [round(i, 1) for i in np.arange(55,90,5)]
threshold_list2 = [round(i, 1) for i in np.arange(0,50,5)]
ma_type_list = ["SMA", "EMA"]
kdj_list = []
smi_list = []
for i in fastkperiod_list:
    for j in slowkperiod_list:
        for k in slowdperiod_list:
            for l in threshold_list1:
                kdj_list.append([i, round(i*j), round(i*k), l, 100 - l, 50])
            for l in threshold_list2:
                for m in ma_type_list:
                    smi_list.append([i, round(i*j), round(i*k), l, - l, 0, m])
kdj_array = np.unique(np.array(kdj_list), axis=0)
rsi_neutral_array = np.unique(kdj_array[:, [0,3,4]], axis=0)
rsi_over_array = np.unique(kdj_array[:, [0,5]], axis=0)
kdj_k_neutral_array = np.unique(kdj_array[:, [0,1,3,4]], axis=0)
kdj_k_over_array = np.unique(kdj_array[:, [0,1,5]], axis=0)
kdj_d_neutral_array = np.unique(kdj_array[:, [0,1,2,3,4]], axis=0)
kdj_d_over_array = np.unique(kdj_array[:, [0,1,2,5]], axis=0)
kdj_d_array = np.unique(kdj_array[:, :3], axis=0)
smi_df = pd.DataFrame(smi_list, columns=column_dtype.keys()).astype(column_dtype).drop_duplicates()
smi_neutral_df = smi_df[['fastkperiod', 'slowkperiod', 'upper', 'lower', 'ma_type']].drop_duplicates()
smi_over_df = smi_df[['fastkperiod', 'slowkperiod', 'mid', 'ma_type']].drop_duplicates()
smi_d_neutral_df = smi_df[['fastkperiod', 'slowkperiod', 'slowdperiod', 'upper', 'lower', 'ma_type']].drop_duplicates()
smi_d_over_df = smi_df[['fastkperiod', 'slowkperiod', 'slowdperiod', 'mid', 'ma_type']].drop_duplicates()
rvi_neutral_df = smi_df[['fastkperiod', 'upper', 'lower', 'ma_type']].drop_duplicates()
rvi_over_df = smi_df[['fastkperiod', 'mid', 'ma_type']].drop_duplicates()

timeperiod_list = [round(i) for i in np.arange(6,20,2)] + [round(i) for i in np.arange(20,60,5)] + [round(i) for i in np.arange(60,240,10)]
ma_type_list = ["SMA", "EMA"]
timeperiod_ma_list = []
for i in timeperiod_list:
    for j in ma_type_list:
        timeperiod_ma_list.append([i, j])




test_filters_long = {
    # 多头趋势
    'roc_higher0': timeperiod_array,
    'aroon_diff_higher0': timeperiod_array,
    'price_higher_sma': timeperiod_array,
    # 'price_higher_sma_and_increase': timeperiod_array,
    # 'price_higher_sma_or_increase': timeperiod_array,
    'price_higher_ema': timeperiod_array,
    'sma_fast_higher_slow': fast_slow_array,
    # 'sma_fast_higher_slow_and_increase': fast_slow_array,
    # 'sma_fast_higher_slow_or_increase': fast_slow_array,
    'ema_fast_higher_slow': fast_slow_array,
    # 'ema_fast_higher_slow_and_increase': fast_slow_array,
    # 'ema_fast_higher_slow_or_increase': fast_slow_array,
    'smacd_increase': fast_slow_array,
    'emacd_increase': fast_slow_array,
    'smacd_histogram_increase': macd_array,
    'emacd_histogram_increase': macd_array,
    'smacd_higher_signal': macd_array,
    # 'smacd_higher_signal_and_increase': macd_array,
    # 'smacd_higher_signal_or_increase': macd_array,
    'emacd_higher_signal': macd_array,
    # 'emacd_higher_signal_and_increase': macd_array,
    # 'emacd_higher_signal_or_increase': macd_array,
    'trix_higher0': timeperiod_array,
    'trix_increase': timeperiod_array,
    'trix_higher_signal': trix_signal_array,
    # 'trix_higher_signal_and_increase': trix_signal_array,
    # 'trix_higher_signal_or_increase': trix_signal_array,
    'adx_plus_higher_minus': timeperiod_array,
    'tsi_higher_signal': tsi_signal_df.values,
    'rsi_fast_higher_slow': fast_slow_array,
    'supertrend_long_period': bb_array,
    'ma_atr_long_period': ma_atr_array,
    'stoch_k_higher_d': kdj_d_array,
    'kdj_k_higher_d': kdj_d_array,
    'smi_k_higher_d': kdj_d_array,
    'rvi_higher_signal': first_second_df.values,
    'tsi_overbought': tsi_over_df.values,
    'rsi_overbought': rsi_over_array,
    'stoch_k_overbought': kdj_k_over_array,
    'stoch_d_overbought': kdj_d_over_array,
    'kdj_k_overbought': kdj_k_over_array,
    'kdj_d_overbought': kdj_d_over_array,
    'smi_overbought': smi_over_df.values,
    'smi_d_overbought': smi_d_over_df.values,
    'rvi_overbought': rvi_over_df.values,
    'rvi_signal_overbought': smi_over_df.values,
}
test_filters_short = {
    # 空头趋势
    'roc_lower0': timeperiod_array,
    'aroon_diff_lower0': timeperiod_array,
    'price_lower_sma': timeperiod_array,
    # 'price_lower_sma_and_decrease': timeperiod_array,
    # 'price_lower_sma_or_decrease': timeperiod_array,
    'price_lower_ema': timeperiod_array,
    'sma_fast_lower_slow': fast_slow_array,
    # 'sma_fast_lower_slow_and_decrease': fast_slow_array,
    # 'sma_fast_lower_slow_or_decrease': fast_slow_array,
    'ema_fast_lower_slow': fast_slow_array,
    # 'ema_fast_lower_slow_and_decrease': fast_slow_array,
    # 'ema_fast_lower_slow_or_decrease': fast_slow_array,
    'smacd_decrease': fast_slow_array,
    'emacd_decrease': fast_slow_array,
    'smacd_histogram_decrease': macd_array,
    'emacd_histogram_decrease': macd_array,
    'smacd_lower_signal': macd_array,
    # 'smacd_lower_signal_and_decrease': macd_array,
    # 'smacd_lower_signal_or_decrease': macd_array,
    'emacd_lower_signal': macd_array,
    # 'emacd_lower_signal_and_decrease': macd_array,
    # 'emacd_lower_signal_or_decrease': macd_array,
    'trix_lower0': timeperiod_array,
    'trix_decrease': timeperiod_array,
    'trix_lower_signal': trix_signal_array,
    # 'trix_lower_signal_and_decrease': trix_signal_array,
    # 'trix_lower_signal_or_decrease': trix_signal_array,
    'adx_plus_lower_minus': timeperiod_array,
    'tsi_lower_signal': tsi_signal_df.values,
    'rsi_fast_lower_slow': fast_slow_array,
    'supertrend_short_period': bb_array,
    'ma_atr_short_period': ma_atr_array,
    'stoch_k_lower_d': kdj_d_array,
    'kdj_k_lower_d': kdj_d_array,
    'smi_k_lower_d': kdj_d_array,
    'rvi_lower_signal': first_second_df.values,
    'tsi_oversold': tsi_over_df.values,
    'rsi_oversold': rsi_over_array,
    'stoch_k_oversold': kdj_k_over_array,
    'stoch_d_oversold': kdj_d_over_array,
    'kdj_k_oversold': kdj_k_over_array,
    'kdj_d_oversold': kdj_d_over_array,
    'smi_oversold': smi_over_df.values,
    'smi_d_oversold': smi_d_over_df.values,
    'rvi_oversold': rvi_over_df.values,
    'rvi_signal_oversold': smi_over_df.values,
}
test_filters_vol = {
    # 超买超卖
    'bb_neutral': bb_array,
    'kc_neutral': kc_array,
    'tsi_neutral': tsi_neutral_df.values,
    'rsi_neutral': rsi_neutral_array,
    'stoch_k_neutral': kdj_k_neutral_array,
    'stoch_d_neutral': kdj_d_neutral_array,
    'kdj_k_neutral': kdj_k_neutral_array,
    'kdj_d_neutral': kdj_d_neutral_array,
    'smi_neutral': smi_neutral_df.values,
    'smi_d_neutral': smi_d_neutral_df.values,
    'rvi_neutral': rvi_neutral_df.values,
    'rvi_signal_neutral': smi_neutral_df.values,

    # 波动大小
    'mass_higher1': first_second_df.values,
    'mass_lower1': first_second_df.values,
    'adx_higher_threshold': adx_threshold_df.values,
    'adx_lower_threshold': adx_threshold_df.values,
    'atr_fast_higher_slow': fast_slow_array,
    'atr_fast_lower_slow': fast_slow_array,
    'skew_positive': timeperiod_ma_list,
    'skew_negative': timeperiod_ma_list,
    'convexity_higher1': timeperiod_ma_list,
    'convexity_lower1': timeperiod_ma_list,
}

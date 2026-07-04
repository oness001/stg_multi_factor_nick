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

timeperiod_list = [round(i) for i in np.arange(8,20,2)] + [round(i) for i in np.arange(20,60,5)] + [round(i) for i in np.arange(60,240,10)]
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

column_dtype = {'firstperiod': 'int64', 'secondperiod': 'int64', 'signalperiod': 'int64', 'upper': 'float64', 'lower': 'float64', 'mid': 'float64', 'ma_type': 'object'}
firstperiod_list = [round(i) for i in np.arange(8,20,2)] + [round(i) for i in np.arange(20,60,5)] + [round(i) for i in np.arange(60,240,10)]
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
tsi_over_df = tsi_df[['firstperiod', 'secondperiod', 'ma_type']].drop_duplicates()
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
rsi_over_array = np.unique(kdj_array[:, [0]], axis=0)
kdj_k_over_array = np.unique(kdj_array[:, [0,1]], axis=0)
kdj_d_array = np.unique(kdj_array[:, :3], axis=0)
kdj_crossover_array = np.unique(kdj_array[:, [0,1,2,4]], axis=0)
kdj_crossunder_array = np.unique(kdj_array[:, [0,1,2,3]], axis=0)
smi_df = pd.DataFrame(smi_list, columns=column_dtype.keys()).astype(column_dtype).drop_duplicates()
smi_over_df = smi_df[['fastkperiod', 'slowkperiod', 'ma_type']].drop_duplicates()
smi_slowd_over_df = smi_df[['fastkperiod', 'slowkperiod', 'slowdperiod', 'ma_type']].drop_duplicates()
rvi_over_df = smi_df[['fastkperiod', 'ma_type']].drop_duplicates()

timeperiod_list = [round(i) for i in np.arange(6,20,2)] + [round(i) for i in np.arange(20,60,5)] + [round(i) for i in np.arange(60,240,10)]
ma_type_list = ["SMA", "EMA"]
timeperiod_ma_list = []
for i in timeperiod_list:
    for j in ma_type_list:
        timeperiod_ma_list.append([i, j])




test_entries_long = {
    # 多头趋势
    'roc_crossover0': timeperiod_array,
    'aroon_diff_crossover0': timeperiod_array,
    'price_crossover_sma': timeperiod_array,
    'price_crossover_sma_2': timeperiod_array,
    'price_crossover_ema': timeperiod_array,
    'sma_fast_crossover_slow': fast_slow_array,
    'sma_fast_crossover_slow_2': fast_slow_array,
    'sma_fast_crossover_slow_3': fast_slow_array,
    'ema_fast_crossover_slow': fast_slow_array,
    'smacd_start_increase': fast_slow_array,
    'emacd_start_increase': fast_slow_array,
    'smacd_histogram_start_increase': macd_array,
    'smacd_histogram_start_increase_2': macd_array,
    'emacd_histogram_start_increase': macd_array,
    'emacd_histogram_start_increase_2': macd_array,
    'smacd_crossover_signal': macd_array,
    'smacd_crossover_signal_2': macd_array,
    'smacd_crossover_signal_3': macd_array,
    'emacd_crossover_signal': macd_array,
    'emacd_crossover_signal_2': macd_array,
    'emacd_crossover_signal_3': macd_array,
    'trix_crossover0': timeperiod_array,
    'trix_start_increase': timeperiod_array,
    'trix_crossover_signal': time_signal_array,
    'adx_plus_crossover_minus': timeperiod_array,
    'tsi_crossover_signal': tsi_signal_df.values,
    'rsi_fast_crossover_slow': fast_slow_array,
    'supertrend_long_signal': bb_array,
    'ma_atr_long_signal': ma_atr_array,
    'second_wave_trend_1': timeperiod_array,
    'second_wave_trend_2': timeperiod_array,
    'bb_price_crossover_low': bb_array,
    'bb_price_crossover_low_2': bb_array,
    'bb_price_crossover_high': bb_array,
    'bb_price_crossover_high_2': bb_array,
    'kc_price_crossover_low': kc_array,
    'kc_price_crossover_low_2': kc_array,
    'kc_price_crossover_high': kc_array,
    'kc_price_crossover_high_2': kc_array,
    'stoch_k_crossover_d': kdj_d_array,
    'stoch_k_crossover_d_2': kdj_crossover_array,
    'kdj_k_crossover_d': kdj_d_array,
    'kdj_k_crossover_d_2': kdj_crossover_array,
    'smi_k_crossover_d': kdj_d_array,
    'smi_k_crossover_d_2': kdj_crossover_array,
    'rvi_crossover_signal': first_second_df.values,
    'tsi_crossover0': tsi_over_df.values,
    'rsi_crossover50': rsi_over_array,
    'stoch_k_crossover50': kdj_k_over_array,
    'stoch_d_crossover50': kdj_d_array,
    'kdj_k_crossover50': kdj_k_over_array,
    'kdj_d_crossover50': kdj_d_array,
    'smi_k_crossover0': smi_over_df.values,
    'smi_d_crossover0': smi_slowd_over_df.values,
    'rvi_crossover0': rvi_over_df.values,
    'rvi_signal_crossover0': smi_over_df.values,
}
test_entries_short = {
    # 空头趋势
    'roc_crossunder0': timeperiod_array,
    'aroon_diff_crossunder0': timeperiod_array,
    'price_crossunder_sma': timeperiod_array,
    'price_crossunder_sma_2': timeperiod_array,
    'price_crossunder_ema': timeperiod_array,
    'sma_fast_crossunder_slow': fast_slow_array,
    'sma_fast_crossunder_slow_2': fast_slow_array,
    'sma_fast_crossunder_slow_3': fast_slow_array,
    'ema_fast_crossunder_slow': fast_slow_array,
    'smacd_start_decrease': fast_slow_array,
    'emacd_start_decrease': fast_slow_array,
    'smacd_histogram_start_decrease': macd_array,
    'smacd_histogram_start_decrease_2': macd_array,
    'emacd_histogram_start_decrease': macd_array,
    'emacd_histogram_start_decrease_2': macd_array,
    'smacd_crossunder_signal': macd_array,
    'smacd_crossunder_signal_2': macd_array,
    'smacd_crossunder_signal_3': macd_array,
    'emacd_crossunder_signal': macd_array,
    'emacd_crossunder_signal_2': macd_array,
    'emacd_crossunder_signal_3': macd_array,
    'trix_crossunder0': timeperiod_array,
    'trix_start_decrease': timeperiod_array,
    'trix_crossunder_signal': time_signal_array,
    'adx_plus_crossunder_minus': timeperiod_array,
    'tsi_crossunder_signal': tsi_signal_df.values,
    'rsi_fast_crossunder_slow': fast_slow_array,
    'supertrend_short_signal': bb_array,
    'ma_atr_short_signal': ma_atr_array,
    'bb_price_crossunder_low': bb_array,
    'bb_price_crossunder_low_2': bb_array,
    'bb_price_crossunder_high': bb_array,
    'bb_price_crossunder_high_2': bb_array,
    'kc_price_crossunder_low': kc_array,
    'kc_price_crossunder_low_2': kc_array,
    'kc_price_crossunder_high': kc_array,
    'kc_price_crossunder_high_2': kc_array,
    'stoch_k_crossunder_d': kdj_d_array,
    'stoch_k_crossunder_d_2': kdj_crossunder_array,
    'kdj_k_crossunder_d': kdj_d_array,
    'kdj_k_crossunder_d_2': kdj_crossunder_array,
    'smi_k_crossunder_d': kdj_d_array,
    'smi_k_crossunder_d_2': kdj_crossunder_array,
    'rvi_crossunder_signal': first_second_df.values,
    'tsi_crossunder0': tsi_over_df.values,
    'rsi_crossunder50': rsi_over_array,
    'stoch_k_crossunder50': kdj_k_over_array,
    'stoch_d_crossunder50': kdj_d_array,
    'kdj_k_crossunder50': kdj_k_over_array,
    'kdj_d_crossunder50': kdj_d_array,
    'smi_k_crossunder0': smi_over_df.values,
    'smi_d_crossunder0': smi_slowd_over_df.values,
    'rvi_crossunder0': rvi_over_df.values,
    'rvi_signal_crossunder0': smi_over_df.values,
}
test_entries_vol = {
    # 波动大小
    'mass_crossover1': first_second_df.values,
    'mass_crossunder1': first_second_df.values,
    'adx_crossover_threshold': adx_threshold_df.values,
    'adx_crossunder_threshold': adx_threshold_df.values,
}

"""
IB数据获取系统 - 主合约数据处理模块

该模块用于处理从IB接口获取的期货和现货数据，包括：
1. 生成主合约数据（主力合约连续数据）
2. 生成复权数据（前复权）
3. 生成多周期K线数据（1分钟、5分钟、15分钟、30分钟）
"""

import numpy as np
import pandas as pd
import os
import warnings
from loguru import logger

# 设置pandas显示选项
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 9999)

# 忽略警告信息
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def generate_main_contract_data():
    """
    生成主力合约连续数据

    功能说明：
    1. 遍历指定目录下的所有CSV文件
    2. 读取每个合约的分钟级数据
    3. 计算每个交易日的总成交量（60*12=720根K线，相当于12小时成交量）
    4. 找出每天成交量最大的合约作为主力合约
    5. 生成主力合约连续数据
    """
    logger.info("开始生成主力合约连续数据...")

    # 定义处理的数据目录
    data_dir = rf"D:\贵金属_data\xau2023-2025"

    # 存储所有合约的数据
    all_contracts_data = {}

    # 遍历目录下的所有CSV文件
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.csv'):
                print(f"处理文件: {file}")
                file_path = os.path.join(root, file)

                try:
                    # 读取CSV文件
                    df = pd.read_csv(file_path, encoding='gbk')

                    # 转换时间为UTC并去除时区
                    df["candle_begin_time"] = pd.to_datetime(df['date'], utc=True)
                    df['candle_begin_time'] = df['candle_begin_time'].dt.tz_convert(None)

                    # 筛选每天0点的K线（交易日开盘）
                    df['is_00'] = (df['candle_begin_time'].dt.hour == 0) & (df['candle_begin_time'].dt.minute == 0)

                    # 计算720根K线的累计成交量（约12小时）
                    df["sum_vol"] = df['volume'].rolling(60 * 12).sum()

                    # 保留每天开盘的数据
                    daily_data = df[df['is_00']].copy()

                    if not daily_data.empty:
                        # 提取需要的列
                        daily_data = daily_data[['candle_begin_time', 'open', 'high', 'low', 'close', 'volume', 'sum_vol']]
                        daily_data = daily_data.sort_values('candle_begin_time').reset_index(drop=True)

                        # 将该合约每天的累计成交量存储，键名为合约名（去除.csv后缀）
                        contract_name = file[:-4]
                        daily_data[contract_name] = daily_data["sum_vol"]

                        # 添加到所有合约数据中
                        if all_contracts_data:
                            # 合并到现有数据
                            for key, contract_df in all_contracts_data.items():
                                merged_df = pd.merge(contract_df, daily_data[['candle_begin_time', contract_name]],
                                                   on='candle_begin_time', how='outer')
                                all_contracts_data[key] = merged_df
                            break  # 只需要一个合并后的数据
                        else:
                            all_contracts_data[contract_name] = daily_data

                except Exception as e:
                    logger.error(f"处理文件 {file} 时出错: {str(e)}")
                    continue

    # 生成主力合约数据
    if all_contracts_data:
        # 合并所有合约数据
        main_contract_df = None
        for df in all_contracts_data.values():
            if main_contract_df is None:
                main_contract_df = df[['candle_begin_time']]
            contract_cols = [col for col in df.columns if col != 'candle_begin_time' and col not in ['sum_vol']]
            main_contract_df = pd.merge(main_contract_df, df[['candle_begin_time'] + contract_cols],
                                      on='candle_begin_time', how='outer')

        # 找出每天成交量最大的合约作为主力合约
        volume_cols = [col for col in main_contract_df.columns if col != 'candle_begin_time']
        main_contract_df['_main_name'] = main_contract_df[volume_cols].idxmax(axis=1)

        # 填充主力合约名称（保持连续性）
        main_contract_df['main_name'] = main_contract_df['_main_name'].ffill()

        # 记录主力合约变更的时间点
        contract_changes = main_contract_df[main_contract_df['main_name'] != main_contract_df['main_name'].shift()]
        print("主力合约变更时间点:")
        print(contract_changes[['candle_begin_time', 'main_name']])

        # 保存主力合约变更数据供后续使用
        global df_cahnge
        df_cahnge = contract_changes[['candle_begin_time', 'main_name']].copy()

        logger.info("主力合约连续数据生成完成")

    return main_contract_df


def generate_spot_data():
    """
    生成现货复权数据

    功能说明：
    1. 遍历目录下的所有CSV文件
    2. 合并所有合约的分钟级数据
    3. 计算复权系数（前复权）
    4. 对价格数据进行复权处理
    5. 生成多周期K线数据
    """
    logger.info("开始生成现货复权数据...")

    # 定义处理的数据目录
    data_dir = rf"D:\贵金属_data\xau2023-2025"

    # 存储所有数据的DataFrame
    all_data = pd.DataFrame()

    # 遍历目录下的所有CSV文件
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.csv'):
                print(f"处理文件: {file}")
                file_path = os.path.join(root, file)

                try:
                    # 读取CSV文件
                    df = pd.read_csv(file_path, encoding='gbk')

                    # 转换时间为UTC并去除时区
                    df["candle_begin_time"] = pd.to_datetime(df['date'], utc=True)
                    df['candle_begin_time'] = df['candle_begin_time'].dt.tz_convert(None)

                    # 提取需要的列并添加到总数据中
                    df_0 = df[['candle_begin_time', 'open', 'high', 'low', 'close', 'volume']].copy()
                    all_data = pd.concat([all_data, df_0], axis=0)

                except Exception as e:
                    logger.error(f"处理文件 {file} 时出错: {str(e)}")
                    continue

    # 处理合并后的数据
    if not all_data.empty:
        # 按时间排序并去重
        all_data = all_data.sort_values('candle_begin_time')
        all_data = all_data.drop_duplicates(subset=['candle_begin_time'], keep='first')
        all_data = all_data.reset_index(drop=True)
        all_data = all_data.sort_values('candle_begin_time')

        # 添加end_time列（最后一根K线的结束时间）
        all_data.loc[~all_data['end_time'].isna(), 'end_time'] = all_data['candle_begin_time']

        print("合并后的数据预览:")
        print(all_data.head())
        print(all_data.tail())

        # 计算复权系数
        calculate_adjustment_factors(all_data)

        # 保存1分钟数据
        output_file = rf"{data_dir}_1min.csv"
        all_data.to_csv(output_file, index=False, mode='w', encoding='utf8')
        logger.info(f"1分钟数据已保存到: {output_file}")

        # 生成多周期K线数据
        generate_resampled_data(all_data, data_dir)

    else:
        logger.warning("没有找到有效数据")

    return all_data


def calculate_adjustment_factors(df):
    """
    计算前复权系数

    参数:
    df: 包含价格数据的DataFrame，需要有'open'列和'end_time'列
    """
    # 计算复权值：下一个交易日的开盘价 / 当前交易日的收盘价
    df.loc[~df['end_time'].isna(), '复权值'] = df['open'].shift(-1) / df['close']

    # 填充缺失值为1（无复权）
    df['复权值'] = df['复权值'].fillna(1).astype(float)

    # 计算前复权系数（从后往前累乘）
    reverse_cumprod = df['复权值'].iloc[::-1].cumprod()
    df['前复权系数'] = reverse_cumprod.iloc[::-1]

    # 应用复权系数到价格数据
    for col in ['open', 'high', 'low', 'close']:
        df[col] = df[col].astype(float)
        df[col] = df[col] * df['前复权系数']

    # 删除开盘价为NaN的行
    df = df.dropna(subset=['open'])

    print("复权处理后的数据预览:")
    print(df.head())
    print(df.tail())


def generate_resampled_data(df, data_dir):
    """
    生成多周期K线数据

    参数:
    df: 原始1分钟数据DataFrame
    data_dir: 输出目录前缀
    """
    # 定义要生成的周期
    timeframes = ['30min', '15min', '5min']

    for timeframe in timeframes:
        logger.info(f"生成{timeframe}周期数据...")

        # 复制原始数据
        resampled_df = df.copy()

        # 重新采样生成指定周期K线
        resampled_df = resampled_df.resample(
            on="candle_begin_time",
            rule=timeframe,
            label='left',
            closed='left'
        ).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
            'end_time': 'first',
            '前复权系数': 'last'
        }).reset_index()

        # 删除开盘价为NaN的行
        resampled_df = resampled_df.dropna(subset=['open'])

        # 保存数据
        output_file = rf"{data_dir}_{timeframe}.csv"
        resampled_df.to_csv(output_file, index=False, encoding='utf8', mode='w')

        logger.info(f"{timeframe}数据已保存到: {output_file}")

        # 打印数据预览
        print(f"{timeframe}数据预览:")
        print(resampled_df.head())
        print(resampled_df.tail())
        print(f"列名: {resampled_df.columns.tolist()}")


def generate_futures_data():
    """
    生成期货复权数据（使用主力合约信息）

    功能说明：
    1. 使用主力合约数据过滤出对应合约的数据
    2. 计算复权系数
    3. 生成多周期K线数据
    """
    logger.info("开始生成期货复权数据...")

    # 定义处理的数据目录
    data_dir = rf"D:\贵金属_data\xau2023-2025"

    # 存储所有数据的DataFrame
    all_data = pd.DataFrame()

    # 遍历目录下的所有CSV文件
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.csv'):
                print(f"处理文件: {file}")
                file_path = os.path.join(root, file)

                try:
                    # 读取CSV文件
                    df = pd.read_csv(file_path, encoding='gbk')

                    # 转换时间为UTC并去除时区
                    df["candle_begin_time"] = pd.to_datetime(df['date'], utc=True)
                    df['candle_begin_time'] = df['candle_begin_time'].dt.tz_convert(None)

                    # 提取需要的列
                    df_0 = df[['candle_begin_time', 'open', 'high', 'low', 'close', 'volume']].copy()

                    # 添加合约名称
                    contract_name = file[:-4]
                    df_0['name'] = contract_name

                    # 使用主力合约信息过滤数据
                    if 'df_cahnge' in globals() and not df_cahnge.empty:
                        # 合并主力合约信息
                        df_0 = pd.merge(df_0, df_cahnge, on='candle_begin_time', how='left')
                        df_0['main_name'] = df_0['main_name'].ffill()

                        # 只保留该合约作为主力合约的时间段数据
                        df_0 = df_0[df_0['main_name'] == df_0['name']].copy()

                        # 添加end_time列
                        df_0.loc[df_0['candle_begin_time'] == df_0.iloc[-1]['candle_begin_time'], 'end_time'] = df_0['candle_begin_time']

                    # 添加到总数据中
                    all_data = pd.concat([all_data, df_0], axis=0)

                    # 排序和去重
                    all_data = all_data.sort_values('candle_begin_time')
                    all_data = all_data.drop_duplicates(subset=['candle_begin_time'], keep='first')

                    print("当前合并数据预览:")
                    print(all_data.head())
                    print(all_data.tail())

                except Exception as e:
                    logger.error(f"处理文件 {file} 时出错: {str(e)}")
                    continue

    # 处理合并后的数据
    if not all_data.empty:
        # 按时间排序并去重
        all_data = all_data.sort_values('candle_begin_time')
        all_data = all_data.drop_duplicates(subset=['candle_begin_time'], keep='first')
        all_data = all_data.reset_index(drop=True)
        all_data = all_data.sort_values('candle_begin_time')

        # 计算复权系数
        calculate_adjustment_factors(all_data)

        # 保存1分钟数据
        output_file = rf"{data_dir}_1min.csv"
        all_data.to_csv(output_file, index=False, mode='w', encoding='utf8')
        logger.info(f"期货1分钟数据已保存到: {output_file}")

        # 生成多周期K线数据
        generate_resampled_data(all_data, data_dir)

    else:
        logger.warning("没有找到有效数据")

    return all_data


if __name__ == "__main__":
    """
    主程序入口
    根据需要选择运行不同的数据处理功能
    """

    # 运行主力合约数据生成（注释掉不需要的部分）
    # generate_main_contract_data()

    # 运行现货数据处理
    generate_spot_data()

    # 运行期货数据处理（需要先运行主力合约数据生成）
    # generate_futures_data()

    logger.info("数据处理完成")

import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Tuple

import matplotlib as mpl
mpl.use('tkAgg')  # 必须在 pyplot 之前设置 backend
mpl.rcParams['font.family']='SimHei'  # 显示中文
mpl.rcParams['axes.unicode_minus'] = False  # 显示负号
import matplotlib.pyplot as plt
import pandas as pd

# 添加项目根目录到 Python 路径
PROJECT_ROOT = "D:/lizhaoxu/code/quick_backtest_3"
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# Pandas 显示配置
pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 10000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)


# =====================================================================
# 全局配置
# =====================================================================

# 品种与频率配置
CODE_IDS = ["GCmain", "SImain", "CLmain", "HGmain", "ZSmain",
            "ZLmain", "ZMmain", "ZWmain", "ZCmain"][:]

SIGNAL_TYPE = "filter"  # entry, filter

INPUT_DIR = rf"D:\lizhaoxu\code\quick_backtest_3\{SIGNAL_TYPE}_test_results\metrics"
OUTPUT_DIR = rf"D:\lizhaoxu\code\quick_backtest_3\{SIGNAL_TYPE}_test_results\参数滚动变化分析图"

# 测试时间范围
TEST_START = datetime(2025, 10, 1)
TEST_END = datetime(2026, 6, 1)

# 回测窗口模式配置
WINDOW_MODE = "rolling"  # 可选值: "rolling" (滚动窗口) | "full" (全量单窗口)
ROLL_MONTHS = 1       # 每次滚动的回看周期（月数），仅 rolling 模式生效
STEP_MONTHS = 1       # 每次滚动的步长（月数），仅 rolling 模式生效

# =====================================================================
# 主程序
# =====================================================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if WINDOW_MODE == "full":
        window_label = f"{TEST_START:%Y%m%d}_{TEST_END:%Y%m%d}_full"
    else:
        window_label = f"{TEST_START:%Y%m%d}_{TEST_END:%Y%m%d}"

    for code_id in CODE_IDS:
        output_dir = os.path.join(OUTPUT_DIR, f"{code_id}_{window_label}_{WINDOW_MODE}_{ROLL_MONTHS}_{STEP_MONTHS}")
        os.makedirs(output_dir, exist_ok=True)

        print("\n" + "=" * 80)
        print(f"品种: {code_id}")

        signal_type_dict = {'filter':'filters', 'entry':'entries'}
        signal_type2 = signal_type_dict[SIGNAL_TYPE]
        code_path = os.path.join(INPUT_DIR,
            f"{code_id}_{signal_type2}_{window_label}_{WINDOW_MODE}_{ROLL_MONTHS}_{STEP_MONTHS}_全量滚动窗口筛选结果_2.csv"
        )
        combined_df = pd.read_csv(code_path)

        param_name = 'param_0'
        signal_type3 = f'{SIGNAL_TYPE}_name'
        window_labels = sorted(list(set(combined_df['window_label'])))
        for signal_name, sub_df in combined_df.groupby(signal_type3):
            png_path = os.path.join(output_dir, f"{signal_name}.png")
            fig = plt.figure()
            ax1 = fig.add_subplot(211)
            for i, label in enumerate(window_labels):
                mask = (sub_df['window_label'] == label) & (sub_df['direction'] == 'long')
                ax1.scatter([i] * mask.sum(),
                           sub_df.loc[mask, param_name].values,
                           marker='^', color='green')
                mask = (sub_df['window_label'] == label) & (sub_df['direction'] == 'short')
                ax1.scatter([i] * mask.sum(),
                            sub_df.loc[mask, param_name].values,
                            marker='v', color='r')
            ax1.grid(True, alpha=0.3)
            ax1.set_title(f'Filter: {signal_name}')
            ax1.set_xticks(range(len(window_labels)))
            ax1.set_xticklabels(window_labels, rotation=60)
            ax1.set_ylabel('Parameter Value')
            plt.tight_layout()
            # plt.show()
            plt.savefig(png_path)
            plt.close(fig)
        print("\n" + "=" * 80)
        print(f"品种 {code_id} 回测完成！")


if __name__ == "__main__":
    main()

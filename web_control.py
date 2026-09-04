"""
量化策略优化Web控制台
简单的Flask应用，用于控制因子优化流程
"""
import os
import sys
import subprocess
import threading
import json
from datetime import datetime
from pathlib import Path
from flask import Flask, render_template, request, jsonify, redirect, url_for

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

app = Flask(__name__)
app.config['SECRET_KEY'] = 'quant-strategy-2024'

# 全局状态管理
class TaskStatus:
    def __init__(self):
        self.current_step = 0
        self.total_steps = 4
        self.status = "idle"  # idle, running, completed, error
        self.message = ""
        self.results = {}
        self.error_log = []
        self.start_time = None
        self.end_time = None

task_status = TaskStatus()

# 默认配置
DEFAULT_CONFIG = {
    # 时间配置
    'start_date': '2025-07-01',
    'end_date': '2026-08-12',
    'buffer_days': 20,  # 历史数据缓冲天数（用于指标预热）

    # 品种配置
    'symbols': ['GCmain', 'SImain', 'CLmain', 'HGmain'],

    # 频率配置
    'frequency': '15min',  # K线频率: 15min, 30min, 60min

    # 策略参数
    'n1': 2,  # 过滤因子数量
    'n2': 2,  # 入场因子数量
    'n3': 2,  # 出场因子数量

    # 优化参数
    'population_size': 1000,
    'n_generations': 500,

    # 回测配置
    'transaction_cost': 0.0005,
    'rf': 0.00,
    'jz_mode': 'd',
    'resample_rule': '1MS',
    'ignore_new_entry': True,

    # 滚动窗口配置
    'window_mode': 'rolling',  # rolling: 滚动窗口, full: 全量单窗口
    'roll_months': 4,  # 每次滚动的回看周期（月数）
    'step_months': 1,  # 每次滚动的步长（月数）

    # 其他配置
    'auto_path': True,
    'use_real_scripts': False,  # 是否使用真实脚本执行
    'use_multiprocessing': True,  # 是否启用多进程
    'num_workers': 6  # 多进程工作进程数
}

# 品种列表
AVAILABLE_SYMBOLS = [
    'GCmain', 'SImain', 'CLmain', 'HGmain',
    'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain',
    'NQmain', 'ESmain', 'HSImain', 'HTImain',
    'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'DOGEUSDT'
]

# 数据路径配置
DEFAULT_DATA_PATHS = {
    "GCmain": r"D:\贵金属_data\comex_15min\comex_GCmain_15min.csv",
    "SImain": r"D:\贵金属_data\comex_15min\comex_SImain_15min.csv",
    "CLmain": r"D:\贵金属_data\comex_15min\comex_CLmain_15min.csv",
    "HGmain": r"D:\贵金属_data\comex_15min\comex_HGmain_15min.csv",
    "ZSmain": r"D:\贵金属_data\comex_15min\comex_ZSmain_15min.csv",
    "ZLmain": r"D:\贵金属_data\comex_15min\comex_ZLmain_15min.csv",
    "ZMmain": r"D:\贵金属_data\comex_15min\comex_ZMmain_15min.csv",
    "ZWmain": r"D:\贵金属_data\comex_15min\comex_ZWmain_15min.csv",
    "ZCmain": r"D:\贵金属_data\comex_15min\comex_ZCmain_15min.csv",
    "NQmain": r"D:\贵金属_data\comex_15min\comex_NQmain_15min.csv",
    "ESmain": r"D:\贵金属_data\comex_15min\comex_ESmain_15min.csv",
    "HSImain": r"D:\贵金属_data\comex_15min\comex_HSImain_15min.csv",
    "HTImain": r"D:\贵金属_data\comex_15min\comex_HTImain_15min.csv",
    "BTCUSDT": r"D:\贵金属_data\BTCUSDT_15m.csv",
    "ETHUSDT": r"D:\贵金属_data\ETHUSDT_15m.csv",
    "SOLUSDT": r"D:\贵金属_data\SOLUSDT_15m.csv",
    "DOGEUSDT": r"D:\贵金属_data\DOGEUSDT_15m.csv"
}

def generate_paths(base_dir, start_date, end_date):
    """自动生成路径"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    paths = {
        'filter_path': os.path.join(base_dir, f'filter_results_{timestamp}'),
        'signal_path': os.path.join(base_dir, f'signal_results_{timestamp}'),
        'optimization_path': os.path.join(base_dir, f'optimization_results_{timestamp}'),
        'final_path': os.path.join(base_dir, f'final_strategies_{timestamp}')
    }

    return paths

def run_step_1(config, paths):
    """步骤1：过滤因子回测"""
    try:
        task_status.message = "正在执行步骤1：过滤因子回测..."
        task_status.current_step = 1

        # 使用适配器调用脚本
        from script_adapters import FilterBacktestAdapter

        # 更新配置，添加路径信息
        step_config = config.copy()
        step_config['filter_path'] = paths['filter_path']

        # 创建并运行适配器
        adapter = FilterBacktestAdapter(step_config)
        success, result = adapter.run()

        if success:
            task_status.results['step1'] = {
                'status': 'completed',
                'path': result['path'],
                'message': result['message'],
                'details': f"处理品种: {result.get('symbols_processed', 0)}"
            }
            return True
        else:
            task_status.error_log.append(f"步骤1失败: {result.get('error', '未知错误')}")
            return False

    except Exception as e:
        task_status.error_log.append(f"步骤1失败: {str(e)}")
        return False

def run_step_2(config, paths):
    """步骤2：入场因子回测"""
    try:
        task_status.message = "正在执行步骤2：入场因子回测..."
        task_status.current_step = 2

        # 使用适配器调用脚本
        from script_adapters import EntryBacktestAdapter

        # 更新配置，添加路径信息
        step_config = config.copy()
        step_config['signal_path'] = paths['signal_path']

        # 创建并运行适配器
        adapter = EntryBacktestAdapter(step_config)
        success, result = adapter.run()

        if success:
            task_status.results['step2'] = {
                'status': 'completed',
                'path': result['path'],
                'message': result['message'],
                'details': f"处理品种: {result.get('symbols_processed', 0)}"
            }
            return True
        else:
            task_status.error_log.append(f"步骤2失败: {result.get('error', '未知错误')}")
            return False

    except Exception as e:
        task_status.error_log.append(f"步骤2失败: {str(e)}")
        return False

def run_step_3(config, paths):
    """步骤3：策略寻优"""
    try:
        task_status.message = "正在执行步骤3：策略寻优..."
        task_status.current_step = 3

        # 使用适配器调用脚本
        from script_adapters import StrategyOptimizationAdapter

        # 更新配置，添加路径信息
        step_config = config.copy()
        step_config['filter_path'] = paths['filter_path']
        step_config['signal_path'] = paths['signal_path']
        step_config['optimization_path'] = paths['optimization_path']

        # 创建并运行适配器
        adapter = StrategyOptimizationAdapter(step_config)
        success, result = adapter.run()

        if success:
            task_status.results['step3'] = {
                'status': 'completed',
                'path': result['path'],
                'message': result['message'],
                'details': f"找到策略组合: {result.get('strategies_found', 0)}"
            }
            return True
        else:
            task_status.error_log.append(f"步骤3失败: {result.get('error', '未知错误')}")
            return False

    except Exception as e:
        task_status.error_log.append(f"步骤3失败: {str(e)}")
        return False

def run_step_4(config, paths):
    """步骤4：策略筛选"""
    try:
        task_status.message = "正在执行步骤4：策略筛选..."
        task_status.current_step = 4

        # 使用适配器调用脚本
        from script_adapters import StrategyScreeningAdapter

        # 更新配置，添加路径信息
        step_config = config.copy()
        step_config['optimization_path'] = paths['optimization_path']
        step_config['final_path'] = paths['final_path']

        # 创建并运行适配器
        adapter = StrategyScreeningAdapter(step_config)
        success, result = adapter.run()

        if success:
            task_status.results['step4'] = {
                'status': 'completed',
                'path': result['path'],
                'message': result['message'],
                'details': f"最终策略数量: {result.get('final_strategies', 0)}"
            }
            return True
        else:
            task_status.error_log.append(f"步骤4失败: {result.get('error', '未知错误')}")
            return False

    except Exception as e:
        task_status.error_log.append(f"步骤4失败: {str(e)}")
        return False

def run_all_steps(config, paths):
    """运行所有步骤"""
    try:
        task_status.status = "running"
        task_status.start_time = datetime.now()
        task_status.error_log = []
        task_status.results = {}

        success = True
        success &= run_step_1(config, paths)
        success &= run_step_2(config, paths)
        success &= run_step_3(config, paths)
        success &= run_step_4(config, paths)

        task_status.end_time = datetime.now()

        if success:
            task_status.status = "completed"
            task_status.message = "所有步骤执行完成！"
        else:
            task_status.status = "error"
            task_status.message = "执行过程中出现错误，请查看错误日志"

    except Exception as e:
        task_status.status = "error"
        task_status.message = f"执行失败: {str(e)}"
        task_status.error_log.append(f"全局错误: {str(e)}")

@app.route('/')
def index():
    """主页面"""
    return render_template('index.html',
                         default_config=DEFAULT_CONFIG,
                         available_symbols=AVAILABLE_SYMBOLS,
                         task_status=task_status,
                         project_root=PROJECT_ROOT)

@app.route('/run_step', methods=['POST'])
def run_step():
    """运行指定步骤"""
    # 获取动作参数
    action = request.form.get('action')
    if not action:
        return "错误：缺少动作参数", 400

    # 解析步骤编号
    step_mapping = {
        'step1': 1,
        'step2': 2,
        'step3': 3,
        'step4': 4
    }

    if action not in step_mapping:
        return "错误：无效的动作参数", 400

    step = step_mapping[action]

    # 获取配置
    config = DEFAULT_CONFIG.copy()
    config.update({
        'start_date': request.form.get('start_date'),
        'end_date': request.form.get('end_date'),
        'symbols': request.form.getlist('symbols'),
        'n1': int(request.form.get('n1', 2)),
        'n2': int(request.form.get('n2', 2)),
        'n3': int(request.form.get('n3', 2)),
        'population_size': int(request.form.get('population_size', 1000)),
        'n_generations': int(request.form.get('n_generations', 500)),
        # 新增配置参数
        'frequency': request.form.get('frequency', '15min'),
        'buffer_days': int(request.form.get('buffer_days', 20)),
        'window_mode': request.form.get('window_mode', 'rolling'),
        'roll_months': int(request.form.get('roll_months', 4)),
        'step_months': int(request.form.get('step_months', 1)),
        'resample_rule': request.form.get('resample_rule', '1MS'),
    })

    # 生成路径
    base_dir = request.form.get('base_dir', str(PROJECT_ROOT / 'results'))
    paths = generate_paths(base_dir, config['start_date'], config['end_date'])

    # 在后台线程中执行
    def step_runner():
        if step == 1:
            run_step_1(config, paths)
        elif step == 2:
            run_step_2(config, paths)
        elif step == 3:
            run_step_3(config, paths)
        elif step == 4:
            run_step_4(config, paths)

    thread = threading.Thread(target=step_runner)
    thread.start()

    return redirect(url_for('index'))

@app.route('/run_all', methods=['POST'])
def run_all():
    """运行所有步骤"""
    # 获取配置
    config = DEFAULT_CONFIG.copy()
    config.update({
        'start_date': request.form.get('start_date'),
        'end_date': request.form.get('end_date'),
        'symbols': request.form.getlist('symbols'),
        'n1': int(request.form.get('n1', 2)),
        'n2': int(request.form.get('n2', 2)),
        'n3': int(request.form.get('n3', 2)),
        'population_size': int(request.form.get('population_size', 1000)),
        'n_generations': int(request.form.get('n_generations', 500)),
        # 新增配置参数
        'frequency': request.form.get('frequency', '15min'),
        'buffer_days': int(request.form.get('buffer_days', 20)),
        'window_mode': request.form.get('window_mode', 'rolling'),
        'roll_months': int(request.form.get('roll_months', 4)),
        'step_months': int(request.form.get('step_months', 1)),
        'resample_rule': request.form.get('resample_rule', '1MS'),
    })

    # 生成路径
    base_dir = request.form.get('base_dir', str(PROJECT_ROOT / 'results'))
    paths = generate_paths(base_dir, config['start_date'], config['end_date'])

    # 在后台线程中执行所有步骤
    thread = threading.Thread(target=run_all_steps, args=(config, paths))
    thread.start()

    return redirect(url_for('index'))

@app.route('/status')
def get_status():
    """获取当前状态"""
    return jsonify({
        'status': task_status.status,
        'current_step': task_status.current_step,
        'total_steps': task_status.total_steps,
        'message': task_status.message,
        'results': task_status.results,
        'error_log': task_status.error_log,
        'start_time': task_status.start_time.strftime('%Y-%m-%d %H:%M:%S') if task_status.start_time else None,
        'end_time': task_status.end_time.strftime('%Y-%m-%d %H:%M:%S') if task_status.end_time else None
    })

@app.route('/reset')
def reset_status():
    """重置状态"""
    task_status.status = "idle"
    task_status.current_step = 0
    task_status.message = ""
    task_status.results = {}
    task_status.error_log = []
    task_status.start_time = None
    task_status.end_time = None
    return redirect(url_for('index'))

if __name__ == '__main__':
    # 创建必要的目录
    templates_dir = PROJECT_ROOT / 'templates'
    templates_dir.mkdir(exist_ok=True)

    results_dir = PROJECT_ROOT / 'results'
    results_dir.mkdir(exist_ok=True)

    print("启动量化策略优化Web控制台...")
    print(f"项目路径: {PROJECT_ROOT}")
    print(f"访问地址: http://localhost:5000")

    app.run(debug=True, host='0.0.0.0', port=5000)
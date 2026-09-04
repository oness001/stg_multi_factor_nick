# 优化回测 V3 函数文档

## 概述

`优化回测_V3.py` 是一个**多因子量化策略回测与优化框架**，提供完整的策略回测、指标计算和多目标优化功能。

主要功能模块：
- **参数解析工具** - 策略参数解码与转换
- **信号预计算层** - 高效信号预计算（性能优化核心）
- **回测指标计算** - 净值计算与风险指标
- **持仓序列生成** - 从信号生成持仓
- **策略评估** - 单策略性能评估
- **多目标优化** - 基于 Pymoo 的 NSGA-II 优化
- **批量运行** - 多品种并行优化

---

## 目录

1. [参数解析工具](#1-参数解析工具)
2. [信号预计算层](#2-信号预计算层)
3. [回测指标计算](#3-回测指标计算)
4. [持仓序列生成](#4-持仓序列生成)
5. [策略评估](#5-策略评估)
6. [多目标优化](#6-多目标优化)
7. [批量运行](#7-批量运行)

---

## 1. 参数解析工具

### 1.1 `parse_params_to_types(params: List[str])` ✅
**用途**: 将字符串参数转换为正确的类型

**原理**:
```python
# 整数: "123" -> 123
# 浮点数: "123.45" -> 123.45
# 负数: "-123" -> -123
# 字符串: "abc" -> "abc"
```

**返回**: `List[Any]` - 转换后的参数列表

**示例**:
```python
parse_params_to_types(["10", "20.5", "abc", "-5"])
# [10, 20.5, "abc", -5]
```

---

### 1.2 `decode_binary_vector(x: np.ndarray, config: List[Dict])` ✅
**用途**: 将 Pymoo 的二进制决策向量解码为选定的策略组件

**原理**:
- 遍历每个信号组
- 提取对应的二进制位
- 选择所有被标记为 1 的信号

**返回**: `Dict[str, List[str]]` - 解码后的策略组件字典

**示例**:
```python
x = [1, 0, 1, 0]  # 选择第0和第2个信号
config = [{"name": "EntrySignals", "items": ["A", "B", "C", "D"]}]
# 结果: {"EntrySignals": ["A", "C"]}
```

---

### 1.3 `encode_strategy_to_name(decoded: Dict[str, List[str]])` ✅
**用途**: 将解码后的策略转换为可读的策略名称

**格式**: `"过滤器&信号&出场"`

**示例**:
```python
decoded = {
    "EntryFilters": ["filter1"],
    "EntrySignals": ["signal1|signal2"],
    "ExitSignals": ["exit1"]
}
# 结果: "filter1&signal1|signal2&exit1"
```

---

## 2. 信号预计算层

### 2.1 `precompute_all_signals(market_df, signal_names, pool_concatenate='or', show_progress=True)` ✅
**用途**: 快速预计算所有信号（自动从预加载模块查找函数）

**核心优势**:
- **避免重复计算** - 一次计算，多次使用
- **自动函数查找** - 从 `_SIGNAL_FUNCTIONS` 自动匹配
- **支持参数解析** - 自动处理 `func_name^param` 格式
- **进度条支持** - 使用 tqdm 显示进度

**参数**:
- `market_df`: 市场数据 DataFrame
- `signal_names`: 信号名称列表（支持 `signal1^param` 格式）
- `pool_concatenate`: 组合方式（"or" 或 "and"）
- `show_progress`: 是否显示进度条

**返回**: `Dict[str, np.ndarray]` - 信号名称到信号数组的映射

**特殊处理**:
- 退出信号名称：`trailing_stop`, `trail_stop`, `fixed_bars`, `stop_loss`, `take_profit`

**示例**:
```python
signals = precompute_all_signals(
    market_df,
    ["sma_fast_crossover_slow^5^20", "roc_crossover0^10"],
    pool_concatenate="or"
)
# 结果: {
#   "sma_fast_crossover_slow^5^20": array([False, True, ...]),
#   "roc_crossover0^10": array([False, False, ...])
# }
```

---

### 2.2 `precomputed_data_func(market_df_full, strategy_config, start, end)` ✅
**用途**: 生成预计算数据并过滤到目标回测时间段

**流程**:
1. 预计算所有信号（全时段）
2. 过滤到回测时间段
3. 同时过滤市场数据和信号数据

**返回**: `(market_df, precomputed_data)` - 过滤后的数据和信号

---

## 3. 回测指标计算

### 3.1 `basic_metrics(mkdf, strategy_name, fees=0.004, rf=0.00, jz_mode="d", time_start=None)` ⚠️
**用途**: 计算基础回测指标（Pandas 版本）

**支持模式**:
- `jz_mode="f"` - 复利模式
- `jz_mode="d"` - 单利模式

**计算指标**:
- 总收益率、年化收益率、年化波动率
- 最大回撤、Sharpe/Sortino/Calmar 比率
- 交易次数、交易胜率、盈亏比、bar 胜率
- 总交易成本、平均持仓天数

---

### 3.2 `basic_metricsv3(positions, close, open_, datetime_arr, strategy_name, fees=0.004, rf=0.00, jz_mode="d", time_start=None)` ✅
**用途**: NumPy 优化版回测指标计算（性能优化）

**优势**:
- **纯 NumPy 实现** - 比 Pandas 版本快得多
- **更多指标** - 新增"最大回撤持续天数"
- **内存效率高** - 避免 DataFrame 操作开销

**新增指标**:
- `最大回撤持续天数` - 最大回撤的持续时间

**性能对比**:
| 版本 | 速度 | 内存 | 推荐场景 |
|------|------|------|----------|
| basic_metrics | 慢 | 高 | 小数据集 |
| basic_metricsv3 | 快 | 低 | **推荐用于生产环境** |

---

### 3.3 `compute_backtest_metrics_with_jz(market_df, position_series, combo_name, transaction_cost=0.0004, rf=0.00, jz_mode="d", resample_rule="", direction_long=True)` ✅
**用途**: 使用 basic_metricsv3 计算完整回测指标

**特点**:
- 支持多空方向切换
- 支持子时段指标重采样
- 自动处理持仓位移（`shift(1)` 避免未来函数）

**参数**:
- `resample_rule`: 重采样规则（如 `"1MS"` 按月统计）
- `direction_long`: True=做多，False=做空

---

## 4. 持仓序列生成

### 4.1 `generate_position_series3(market_df, precomputed_data, decoded_params, entry_filter_vote_size, direction=1)` ✅ **推荐使用**
**用途**: 从预计算信号生成持仓序列（优化版）

**流程**:
1. 构建入场过滤器组合（AND 逻辑）
2. 构建入场信号组合（OR 逻辑）
3. 整合入场条件（过滤器 AND 信号）
4. 构建出场点位（普通信号 + 追踪止损）
5. 生成持仓序列（前向填充）

**特点**:
- **支持投票机制** - `entry_filter_vote_size` 控制需要的过滤器数量
- **支持追踪止损** - 自动识别 `trail` 开头的信号
- **支持多空方向** - `direction=1` 多头，`-1` 空头

**返回**: `(combo_name, position_series)` - 策略名称和持仓序列

---

### 4.2 `generate_position_series4(market_df, precomputed_data, decoded_params, entry_filter_vote_size)` ⚠️
**用途**: 带成交量过滤的持仓序列生成

**额外功能**:
- **成交量过滤器** - 独立的 `VolFilters` 组
- **双过滤器验证** - EntryFilters 和 VolFilters 同时满足

**适用场景**: 需要成交量确认的策略

---

## 5. 策略评估

### 5.1 `evaluate_single_strategy(market_df, precomputed_data, backtest_config, decoded_params)` ✅
**用途**: 评估单个策略的完整性能

**流程**:
1. 生成持仓序列（调用 `generate_position_series3`）
2. 计算回测指标（调用 `compute_backtest_metrics_with_jz`）
3. 返回净值曲线和指标字典

**返回**: `((combo_name, position_series, jz_series), metrics)`

---

## 6. 多目标优化

### 6.1 `StrategyOptimizationProblem(Problem)` ✅
**用途**: 多目标策略优化问题（Pymoo Problem 子类）

**优化目标示例**:
- 最大化收益率
- 最小化最大回撤
- 最大化 Sharpe 比率

**核心特性**:
- **评估缓存** - 避免重复计算相同策略
- **约束处理** - 确保每个信号组选择正确数量
- **结果保存** - 自动保存到 `raw_evaluation_cache.csv`

**缓存机制**:
```python
# 生成策略键
strategy_key = encode_strategy_to_name(decoded)

# 查找缓存
if strategy_key in self.evaluation_cache:
    metrics = self.evaluation_cache[strategy_key]
    self.cache_hits += 1
else:
    # 执行评估
    metrics = evaluate_single_strategy(...)
    self.evaluation_cache[strategy_key] = metrics
    self.cache_misses += 1
```

---

### 6.2 `run_strategy_optimization(code_id, start, end, strategy_config, objectives_config, backtest_config, save_raw_force_filter_config, market_data_paths, output_dir, population_size=100, n_generations=50)` ✅
**用途**: 运行单品种策略优化

**流程**:
1. 加载市场数据（带300天历史缓冲）
2. 预计算所有信号
3. 创建优化问题实例
4. 配置 NSGA-II 算法
5. 运行优化
6. 输出缓存统计

**NSGA-II 配置**:
- `pop_size=100` - 种群大小
- `BinaryRandomSampling()` - 二进制随机采样
- `BinomialCrossover(prob=0.9)` - 二项式交叉
- `BitflipMutation(prob=0.1)` - 位翻转变异

---

### 6.3 搜索空间统计

### `print_search_space_stats(config, population_size, n_generations)` ✅
**用途**: 计算搜索空间覆盖率和代数优化

**功能**:
- 计算总组合数（使用组合数学）
- 计算覆盖率（评估次数 / 总组合数）
- 自动调整代数（覆盖率 > 80% 时优化）

**示例输出**:
```
EntrySignals: C(10, 2) = 45
ExitSignals: C(8, 1) = 8
总搜索空间: 360 | 覆盖率: 13.89%
```

---

## 7. 批量运行

### 7.1 `run_optimization_batch(code_ids, start, end, output_dir, market_data_paths, strategy_config, objectives_config, backtest_config, save_raw_force_filter_config={}, population_size=100, n_generations=50, num_processes=6)` ✅
**用途**: 多品种并行优化

**并行模式**:
- `num_processes > 1` - 多进程并行
- `num_processes = 1` - 串行处理

**特点**:
- 自动创建每个品种的输出目录
- 统一的策略配置和优化目标
- 错误处理和日志记录

---

### 7.2 `run_strategy_single(code_id, start, end, market_data_paths, decoded_params, stg_name_list_cfg, backtest_config)` ✅
**用途**: 单品种多策略回测

**特点**:
- 支持多个策略同时回测
- 返回持仓数据和净值数据
- 自动去重和错误处理

**返回**: `((all_stg_names, all_pos_df, all_jz_df), all_metrics)`

---

### 7.3 `run_batch_single_stg(market_df, precomputed_data, filters, signals, exits, backtest_config, select_counts, show_progress=True, cpu_n=1)` ✅
**用途**: 批量回测策略组合（直接使用预计算信号）

**用途场景**:
- 已有预计算信号
- 快速遍历信号组合
- 不使用遗传算法

**计算量**:
```python
总组合数 = C(len(filters), select_counts["filters"]) ×
            C(len(signals), select_counts["signals"]) ×
            C(len(exits), select_counts["exits"])
```

---

## 8. 数据流程图

```
市场数据加载
    ↓
信号预计算（性能优化核心）
    ↓
策略组合解码
    ↓
持仓序列生成
    ↓
回测指标计算（basic_metricsv3）
    ↓
多目标优化（NSGA-II）
    ↓
结果保存（raw_evaluation_cache.csv）
```

---

## 9. 性能优化要点

### 9.1 预计算机制
- **一次计算，多次使用** - 所有信号只计算一次
- **时间段过滤** - 先全时段计算，后过滤到回测期
- **函数预加载** - 启动时加载所有信号函数到 `_SIGNAL_FUNCTIONS`

### 9.2 缓存机制
- **策略级别缓存** - 相同策略不重复评估
- **自动去重** - 基于 `encode_strategy_to_name` 生成唯一键

### 9.3 并行优化
- **多进程支持** - `num_processes` 控制进程数
- **批量评估** - 减少进程启动开销

---

## 10. 使用示例

### 10.1 单策略回测

```python
from 优化回测_V3 import *
from datetime import datetime

# 回测配置
BACKTEST_CONFIG = {
    "transaction_cost": 0.0005,
    "direction_long": True,
    "jz_mode": "d",
    "rf": 0.00
}

# 策略参数
decoded_params = {
    "EntryFilters": ["filter1"],
    "EntrySignals": ["signal1|signal2"],
    "ExitSignals": ["exit1"]
}

# 执行回测
(combo_name, position_series, jz_series), metrics = evaluate_single_strategy(
    market_df=market_df,
    precomputed_data=precomputed_data,
    backtest_config=BACKTEST_CONFIG,
    decoded_params=decoded_params
)

print(f"策略: {combo_name}")
print(f"收益率: {metrics['total+总收益率%']}%")
print(f"Sharpe: {metrics['total+sharpe比率']}")
```

---

### 10.2 多目标优化

```python
# 优化目标配置
objectives_config = [
    {"name": "total+总收益率%", "optimize": "max"},
    {"name": "total+最大回撤%", "optimize": "min"}
]

# 运行优化
res = run_strategy_optimization(
    code_id="CLmain",
    start=datetime(2026, 1, 1),
    end=datetime(2026, 6, 30),
    strategy_config=strategy_config,
    objectives_config=objectives_config,
    backtest_config=BACKTEST_CONFIG,
    save_raw_force_filter_config=SAVE_RAW_FORCE_FILTER_CONFIG,
    market_data_paths=MK_DATA_PATHS,
    output_dir="./optimization_results",
    population_size=100,
    n_generations=50
)

# 获取最优策略
best_solution = res.X[np.argmin(res.F[:, 0])]  # 最大化收益率
best_strategy = decode_binary_vector(best_solution, strategy_config)
print(f"最优策略: {encode_strategy_to_name(best_strategy)}")
```

---

### 10.3 批量回测

```python
# 批量回测多个策略组合
results_df, all_metrics = run_batch_single_stg(
    market_df=market_df,
    precomputed_data=precomputed_data,
    filters=["filter1", "filter2", "filter3"],
    signals=["signal1", "signal2"],
    exits=["exit1", "exit2"],
    backtest_config=BACKTEST_CONFIG,
    select_counts={"filters": 1, "signals": 1, "exits": 1},
    show_progress=True
)

# 按收益率排序
print(results_df[['策略名称', 'total+总收益率%', 'total+最大回撤%']].head(10))
```

---

## 11. 注意事项

### 11.1 未来函数防护
- 持仓序列自动 `shift(1)` - 避免 T+0 交易
- 信号计算仅使用历史数据

### 11.2 内存管理
- 预计算信号占用较大内存
- 及时清理不需要的数据
- 大规模优化建议使用 `save_raw_force_filter_config` 过滤结果

### 11.3 参数选择
- **种群大小**: 50-200（平衡速度和多样性）
- **迭代代数**: 根据搜索空间大小调整
- **交叉概率**: 0.9（默认）
- **变异概率**: 0.1（默认）

### 11.4 结果筛选
`save_raw_force_filter_config` 示例：
```python
SAVE_RAW_FORCE_FILTER_CONFIG = {
    "总收益率%": 10,        # 收益率 > 10%
    "交易胜率%": 45,       # 胜率 > 45%
    "最大回撤%": -10,      # 回撤 < 10%（负数表示上限）
    "盈亏比": 2            # 盈亏比 > 2
}
```

---

## 12. 函数清单

### 12.1 参数工具 (3个)
- `parse_params_to_types` - 参数类型转换
- `decode_binary_vector` - 二进制向量解码
- `encode_strategy_to_name` - 策略名称编码

### 12.2 预计算层 (2个)
- `precompute_all_signals` - 信号预计算
- `precomputed_data_func` - 数据预计算和过滤

### 12.3 回测指标 (3个)
- `basic_metrics` - Pandas 版本
- `basic_metricsv3` - NumPy 优化版本
- `compute_backtest_metrics_with_jz` - 完整回测指标计算

### 12.4 持仓生成 (4个)
- `generate_position_series` - 基础版
- `generate_position_series2` - 扩展版
- `generate_position_series3` - **优化版（推荐）**
- `generate_position_series4` - 成交量过滤版

### 12.5 策略评估 (1个)
- `evaluate_single_strategy` - 单策略评估

### 12.6 优化层 (3个)
- `StrategyOptimizationProblem` - 多目标优化问题类
- `run_strategy_optimization` - 单品种优化
- `run_optimization_batch` - 多品种并行优化

### 12.7 批量运行 (2个)
- `run_strategy_single` - 单品种多策略回测
- `run_batch_single_stg` - 批量策略回测

---

## 13. 版本信息

**文档生成时间**: 2026-07-30
**适用版本**: 优化回测_V3.py
**推荐使用**: `basic_metricsv3` 和 `generate_position_series3`
**性能优化**: 预计算 + 缓存 + NumPy

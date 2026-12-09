# Exit Pool 2 函数文档

## 概述

`exit_pool_2.py` 是一个**出场信号函数库**，包含各类风险管理和出场检测函数。这些函数主要用于：
- 移动止损出场（基于 ATR 的动态止损）
- 固定百分比止盈止损
- 固定持有周期出场
- 综合出场系统（多种出场条件组合）
- Numba 加速优化（高性能计算）

---

## 目录

1. [核心工具函数](#1-核心工具函数)
2. [移动止损出场](#2-移动止损出场)
3. [固定百分比止盈止损](#3-固定百分比止盈止损)
4. [固定持有周期出场](#4-固定持有周期出场)
5. [综合出场系统](#5-综合出场系统)
6. [辅助功能](#6-辅助功能)

---

## 1. 核心工具函数

### 1.1 `_compute_trailing_stop_bounds(atr_arr, close_arr, price_for_compute_upper, price_for_compute_lower, atr_mult)` ✅
**用途**: 计算移动止损上下轨

**原理**:
```python
upper_band = price_for_compute_upper + atr_arr * atr_mult
lower_band = price_for_compute_lower - atr_arr * atr_mult
```

**返回**: `(upper_band, lower_band)` - 上下轨数组

**特点**:
- 自动修正价格边界（避免第一根 K 线触发止损）
- 处理 NaN 值（填充为 ±∞）

---

### 1.2 `_compute_trailing_stop_bounds_2(atr_arr, close_arr, price_for_compute_upper, price_for_compute_lower, atr_mult, atr_mult2)` ✅
**用途**: 计算非对称移动止损上下轨

**特点**: 上下轨使用不同的 ATR 乘数

**返回**: `(upper_band, lower_band)` - 非对称上下轨

---

### 1.3 `_compute_trailing_stop_bounds_for_raise_stop_loss(atr_arr, close_arr, fixed_pct_for_raise_stop_loss, atr_mult_for_raise_stop_loss)` ✅
**用途**: 计算抬升止损的激活价格

**参数**:
- `fixed_pct_for_raise_stop_loss`: 固定百分比模式
- `atr_mult_for_raise_stop_loss`: ATR 倍数模式

**返回**: `(upper_band_activation, lower_band_activation)` - 激活价格

---

## 2. 移动止损出场

### 2.1 `trailing_stop(market_df, N1=34, N2=3.5)` ✅
**用途**: 基于收盘价的 ATR 移动止损

**参数**:
- `N1`: ATR 计算周期（默认 34）
- `N2`: ATR 乘数（默认 3.5）

**原理**:
```
多头止损价 = 收盘价 - ATR × N2
空头止损价 = 收盘价 + ATR × N2
止损价随有利方向移动
```

**返回**: 布尔数组，True 表示触发出场

---

### 2.2 `trailing_stop_profit(market_df, N1=34, N2=3.5, N3=3.5)` ✅
**用途**: 带止盈的移动止损

**额外参数**:
- `N3`: 止盈 ATR 乘数（上轨）

**特点**: 同时设置移动止损和移动止盈

---

### 2.3 `trail_close_stop_1(market_df, N1=34, N2=3.5, N3=1.0)` ✅
**用途**: 带固定百分比抬升的移动止损

**参数**:
- `N3`: 抬升止损的固定百分比

**原理**:
- 盈利超过 N3% 时，止损价抬升至入场价

---

### 2.4 `trail_close_stop_2(market_df, N1=34, N2=3.5, N3=1.0, B4=True)` ✅
**用途**: 带 ATR 抬升的移动止损

**额外参数**:
- `N3`: 抬升止损的 ATR 乘数
- `B4`: 是否忽略新入场信号（默认 True）

---

### 2.5 `trail_ma_stop_1(market_df, N1=8, T2="EMA", N3=34, N4=2.5, N5=1.0, B6=True)` ✅
**用途**: 基于移动平均线的移动止损

**参数**:
- `N1`: MA 周期
- `T2`: MA 类型（"SMA", "EMA", "WMA"）
- `N3`: ATR 周期
- `N4`: ATR 乘数
- `N5`: 抬升止损的固定百分比

**原理**:
```
止损价 = MA ± ATR × N4
```

---

### 2.6 `trail_ma_stop_2(market_df, N1=8, T2="EMA", N3=34, N4=2.5, N5=1.0, B6=True)` ✅
**用途**: 带 ATR 抬升的 MA 移动止损

**额外参数**:
- `N5`: 抬升止损的 ATR 乘数（而非固定百分比）

---

### 2.7 `trail_min_stop_1(market_df, N1=21, N2=21, N3=1.0, N4=1.0, B5=True)` ✅
**用途**: 基于最小价格的移动止损

**原理**:
```
多头止损价 = MIN(收盘价, N1) - ATR × N3
空头止损价 = MAX(收盘价, N1) + ATR × N3
```

**参数**:
- `N1`: MIN/MAX 周期
- `N2`: ATR 周期
- `N3`: ATR 乘数
- `N4`: 抬升止损的固定百分比

---

### 2.8 `trail_min_stop_2(market_df, N1=21, N2=21, N3=1.0, N4=1.0, B5=True)` ✅
**用途**: 带 ATR 抬升的 MIN/MAX 移动止损

**额外参数**:
- `N4`: 抬升止损的 ATR 乘数

---

## 3. 固定百分比止盈止损

### 3.1 `trail_fixed_pct_sl_and_tp(market_df, N1=3.0, N2=5.0, B3=True)` ✅
**用途**: 固定百分比止盈止损

**参数**:
- `N1`: 止损百分比（如 3 表示亏损 3%）
- `N2`: 止盈百分比（如 5 表示盈利 5%）
- `B3`: 是否忽略新入场信号

**原理**:
```
多头：
  止损价 = 入场价 × (1 - N1/100)
  止盈价 = 入场价 × (1 + N2/100)

空头：
  止损价 = 入场价 × (1 + N1/100)
  止盈价 = 入场价 × (1 - N2/100)
```

---

## 4. 固定持有周期出场

### 4.1 `trail_max_hold_bars(market_df, N1=21, B2=True)` ✅
**用途**: 固定持仓周期后强制平仓

**参数**:
- `N1`: 最大持有 Bar 数
- `B2`: 是否忽略新入场信号

**返回**: 布尔数组，持仓超过 N1 根 Bar 时为 True

---

## 5. 综合出场系统

### 5.1 `trail_multiple_exit_1(market_df, N1=34, N2=3.5, N3=10.0, N4=3, T5="EMA")` ✅ **推荐使用**
**用途**: 综合多种出场条件的智能出场系统

**出场条件**（满足任一即触发）:
1. 固定持仓周期（N1 Bar）
2. 固定百分比止盈止损（N3%）
3. 移动止损 - 收盘价基准
4. 移动止损 - MA 基准
5. 移动止损 - MIN/MAX 基准
6. 抬升止损机制

**参数**:
- `N1`: 最大持仓 Bar 数（默认 34）
- `N2`: 收盘价 ATR 乘数（默认 3.5）
- `N3`: 固定止损百分比（默认 10.0）
- `N4`: 抬升止损 ATR 乘数（默认 3）
- `T5`: MA 类型（"SMA", "EMA", "WMA"）

**特点**:
- **多层防护** - 同时设置多种出场条件
- **动态调整** - 根据盈利情况抬升止损
- **Numba 加速** - 使用 JIT 编译提升性能

---

## 6. 辅助功能

### 6.1 `generate_random_entry_signal(length=10000, zero_ratio=0.8, long_short_ratio=0.5, random_seed=None)` ✅
**用途**: 生成随机入场信号（用于测试）

**参数**:
- `length`: 数组长度
- `zero_ratio`: 0 的比例（默认 0.8，表示 80% 无信号）
- `long_short_ratio`: 多空比例（0.5 表示多空各半）
- `random_seed`: 随机种子（用于复现）

**返回**: 包含 -1, 0, 1 的数组

---

### 6.2 `plot_entry_exit_signals(entry_signal, exit_signals, close_price, title, figsize)` ✅
**用途**: 可视化入场和出场信号

**显示内容**:
- 价格曲线
- 入场信号标记（绿色向上箭头 = 多头，红色向下箭头 = 空头）
- 出场信号标记（紫色 X）
- 持仓区域（绿色填充 = 多头，红色填充 = 空头）
- 止损线（如果提供）

---

## 7. Numba 加速函数

### 7.1 `_exit_signals_numba(...)` ✅
**用途**: 综合出场的 Numba 加速版本

**内部状态变量**:
- `current_position`: 当前持仓（0=空, 1=多, -1=空）
- `current_stop`: 当前止损价
- `entry_price`: 入场价
- `activation_price`: 抬升止损激活价
- `stop_loss_price`: 固定止损价
- `take_profit_price`: 固定止盈价

**出场条件**（满足任一）:
1. 持仓超过 `hold_bars_limit`
2. 价格触发固定止盈止损
3. 价格跌破移动止损

**抬升止损机制**:
```python
多头：
  当价格 >= activation_price 时：
    current_stop = max(entry_price, current_stop)
    
空头：
  当价格 <= activation_price 时：
    current_stop = min(entry_price, current_stop)
```

---

### 7.2 `_ts_numba_base(...)` ✅
**用途**: 基础移动止损的 Numba 加速版

---

### 7.3 `_ts_numba(...)` ✅
**用途**: 带抬升止损的 Numba 加速版

---

### 7.4 `_ts_numba_base_stop_profit(...)` ✅
**用途**: 带双向止盈止损的 Numba 加速版

**特点**: 同时设置止损和止盈边界

---

### 7.5 `_ts_numba_base_stop_profit_pro(...)` ✅
**用途**: 专业版双向止盈止损

**额外功能**:
- 动态跟踪止损价调整
- 止盈价动态跟随

---

### 7.6 `_sl_and_tp_numba(...)` ✅
**用途**: 固定百分比止盈止损的 Numba 加速版

---

### 7.7 `_mhb_numba(...)` ✅
**用途**: 固定持仓周期的 Numba 加速版

---

## 8. 性能优化要点

### 8.1 Numba JIT 编译
所有核心出场函数都使用 `@njit` 装饰器进行即时编译：

```python
@njit
def _exit_signals_numba(...):
    # 高性能数值计算
```

**性能提升**: 相比纯 Python 实现，速度提升 **10-100 倍**

---

### 8.2 预计算边界
所有上下轨在入场前一次性计算完成：

```python
# 计算所有上下轨
upper_band, lower_band = _compute_trailing_stop_bounds(...)

# 在 numba 函数中直接使用
exit_signals = _exit_signals_numba(..., upper_band, lower_band, ...)
```

**优势**: 避免在主循环中重复计算

---

### 8.3 NaN 值处理
```python
# 填充 NaN 为 ±∞（避免 numba 错误）
upper_band[isnan_atr] = np.inf
lower_band[isnan_atr] = -np.inf
```

---

## 9. 使用示例

### 9.1 基础移动止损

```python
import pandas as pd
from exit_pool_2 import trailing_stop

# 准备数据
market_df = pd.DataFrame({
    'open': [100, 101, 102, 103, 104, 103, 102],
    'high': [102, 103, 104, 105, 106, 105, 104],
    'low':  [99, 100, 101, 102, 103, 102, 101],
    'close': [101, 102, 103, 102, 105, 104, 103],
    'volume': [1000, 1100, 1200, 1300, 1400, 1500, 1600]
})

# 添加入场信号
market_df['entry_signal'] = [1, 0, 0, 0, 0, 0, 0]

# 计算移动止损出场
exit_signals = trailing_stop(market_df, N1=5, N2=2.0)

print(exit_signals)  # [False, False, False, False, True, False, False]
```

---

### 9.2 综合出场系统

```python
from exit_pool_2 import trail_multiple_exit_1

# 使用综合出场
exit_signals = trail_multiple_exit_1(
    market_df,
    N1=21,      # 最大持仓 21 根 Bar
    N2=3.5,     # ATR 乘数 3.5
    N3=10.0,    # 固定止损 10%
    N4=3,       # 抬升止损 ATR 乘数
    T5="EMA"    # 使用 EMA
)

# 综合出场会同时检查：
# 1. 是否超时
# 2. 是否触发固定止损/止盈
# 3. 是否触发移动止损
# 4. 是否触发抬升止损
```

---

### 9.3 可视化示例

```python
from exit_pool_2 import (
    generate_random_entry_signal,
    plot_entry_exit_signals,
    trail_multiple_exit_1
)
import matplotlib.pyplot as plt

# 生成随机入场信号
entry_signal = generate_random_entry_signal(
    length=500,
    zero_ratio=0.95,
    long_short_ratio=0.6,
    random_seed=42
)

market_df['entry_signal'] = entry_signal

# 计算出场
exit_signals = trail_multiple_exit_1(market_df)

# 可视化
plot_entry_exit_signals(
    entry_signal=entry_signal,
    exit_signals=exit_signals,
    close_price=market_df['close'].values,
    title="综合出场系统示例"
)
```

---

## 10. 函数清单

### 10.1 工具函数 (3个)
- `_compute_trailing_stop_bounds` - 基础上下轨计算
- `_compute_trailing_stop_bounds_2` - 非对称上下轨
- `_compute_trailing_stop_bounds_for_raise_stop_loss` - 抬升止损激活价

### 10.2 移动止损 (8个)
- `trailing_stop` - 基础 ATR 移动止损
- `trailing_stop_profit` - 带止盈的移动止损
- `trail_close_stop_1` - 固定百分比抬升
- `trail_close_stop_2` - ATR 抬升
- `trail_ma_stop_1` - MA 基准移动止损
- `trail_ma_stop_2` - MA + ATR 抬升
- `trail_min_stop_1` - MIN/MAX 基准
- `trail_min_stop_2` - MIN/MAX + ATR 抬升

### 10.3 固定止盈止损 (1个)
- `trail_fixed_pct_sl_and_tp` - 固定百分比止盈止损

### 10.4 固定持仓 (1个)
- `trail_max_hold_bars` - 最大持仓周期

### 10.5 综合出场 (1个)
- `trail_multiple_exit_1` - **推荐使用**，多重出场条件

### 10.6 辅助功能 (2个)
- `generate_random_entry_signal` - 随机信号生成
- `plot_entry_exit_signals` - 信号可视化

### 10.7 Numba 加速函数 (7个)
- `_exit_signals_numba` - 综合出场加速
- `_ts_numba_base` - 基础移动止损加速
- `_ts_numba` - 带抬升的移动止损加速
- `_ts_numba_base_stop_profit` - 双向止盈止损加速
- `_ts_numba_base_stop_profit_pro` - 专业版止盈止损
- `_sl_and_tp_numba` - 固定止盈止损加速
- `_mhb_numba` - 固定持仓周期加速

---

## 11. 注意事项

### 11.1 数据要求
所有出场函数需要以下列：
- `open`, `high`, `low`, `close`, `volume` - 市场数据
- `entry_signal` - 入场信号（1=多头, -1=空头, 0=无信号）

### 11.2 ignore_new_entry 参数
- `True` - 持仓时忽略新入场信号（推荐）
- `False` - 持仓时接受新入场信号并更新出场条件

### 11.3 性能建议
- 使用 `trail_multiple_exit_1` 获得最佳风险管理
- 调整 ATR 乘数以适应不同品种波动性
- 测试不同参数组合以找到最佳出场策略

### 11.4 实盘使用
所有函数**无未来函数**，适合实盘使用：
- 仅使用历史数据计算
- Numba 加速确保执行效率
- 多层出场机制降低风险

---

**文档生成时间**: 2026-07-30  
**适用版本**: exit_pool_2.py  
**推荐使用**: `trail_multiple_exit_1`（综合出场系统）  
**性能优化**: Numba JIT 编译 + 预计算边界

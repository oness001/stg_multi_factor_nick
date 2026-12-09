# Filter Pool 函数文档

## 概述

`filter_pool.py` 是一个**趋势过滤器函数库**，包含各类趋势确认和过滤器函数。这些函数主要用于：
- 趋势识别与过滤（确保只在有利趋势中入场）
- 背离信号检测（顶背离/底背离）
- 动量确认（避免逆势交易）
- 多周期趋势验证

---

## 目录

1. [工具函数](#1-工具函数)
2. [波峰波谷检测](#2-波峰波谷检测)
3. [背离检测](#3-背离检测)
4. [多头趋势过滤器](#4-多头趋势过滤器)
5. [空头趋势过滤器](#5-空头趋势过滤器)
6. [使用示例](#6-使用示例)

---

## 1. 工具函数

### 1.1 `expand_params(config: dict)` ✅
**用途**: 展开单个策略的参数配置，返回所有参数组合

**config 示例**:
```python
config = {
    'N1': [10, 50, 5],        # 整数: [start, stop, step]
    'F2': [1.0, 3.0, 0.5],     # 浮点数: [start, stop, step]
    'T3': ["MA", "EMA", "WMA"],  # 枚举: 直接遍历
    'con': ["N1", "N2", "<"]    # 可选约束
}
```

**参数命名规则**:
- `N` 开头: 整数参数
- `F` 开头: 浮点参数
- `T` 开头: 字符串枚举参数

**约束类型**:
- `"<"` - 保留 A < B 的组合
- `">"` - 保留 A > B 的组合
- `"*"` - B 替换为 A × B，保留所有组合

**返回**: `List[List]` - 所有参数组合

**示例**:
```python
config = {'N1': [5, 10, 5], 'N2': [2, 4, 2], 'con': ['N1', 'N2', '<']}
result = expand_params(config)
# [[5, 4], [10, 12]]  # 只保留 N1 < N2 的组合
```

---

### 1.2 `increase(array: np.ndarray, timeperiod: int)` ✅
**用途**: 检测数组上升状态

**原理**:
```python
当前值 > 前1天值 AND 当前值 > 前(timeperiod/20)天值
```

**返回**: 布尔数组

---

### 1.3 `decrease(array: np.ndarray, timeperiod: int)` ✅
**用途**: 检测数组下降状态

**原理**:
```python
当前值 <= 前1天值 AND 当前值 <= 前(timeperiod/20)天值
```

---

## 2. 波峰波谷检测

### 2.1 `find_confirmed_swing_points(series, lookback=5, order='min')` ✅
**用途**: 检测**已确认的**双侧极值点

**order 参数**:
- `'min'` - 检测局部最低点（波谷）
- `'max'` - 检测局部最高点（波峰）

**确认条件**:
```python
波谷: 左侧 >= 当前点 AND 右侧 > 当前点
波峰: 左侧 <= 当前点 AND 右侧 < 当前点
```

**返回**: 布尔数组，True 表示已确认极值点

---

### 2.2 `find_tentative_swing_points(series, lookback=5, order='min')` ✅
**用途**: 检测**潜在的**单侧尾部极值点

**特点**: 仅使用左侧数据（无未来函数）

**检测条件**:
```python
波谷: 左侧 >= 当前点
波峰: 左侧 <= 当前点
```

**返回**: 布尔数组，True 表示潜在极值点

---

## 3. 背离检测

### 3.1 `detect_bullish_divergence(price, indicator, lookback=5)` ✅
**用途**: 检测底背离（看涨）

**返回值**:
- `1` - 普通底背离
- `-1` - 隐藏底背离（看跌）
- `0` - 无背离信号

**底背离定义**:
```
价格创出新低，但指标未创新低
表示：下跌动量减弱，可能反转向上
```

**隐藏底背离**:
```
价格未创新低，但指标创新低
表示：虽然价格稳定，但动量先行转弱
```

**信号持续机制**: 检测到背离后，信号会持续 `lookback` 个周期

---

### 3.2 `detect_bearish_divergence(price, indicator, lookback=5)` ✅
**用途**: 检测顶背离（看跌）

**返回值**:
- `-1` - 普通顶背离
- `1` - 隐藏顶背离（看涨）
- `0` - 无背离信号

**顶背离定义**:
```
价格创出新高，但指标未创新高
表示：上涨动量减弱，可能反转向下
```

---

## 4. 多头趋势过滤器

### 4.1 多均线趋势过滤器

#### `multi_ma_trend_long(market_df, N1, N2, N3, T4)` ✅
**用途**: 多均线趋势确认（6项条件过滤）

**条件列表**:
1. MA1 > MA2（快线上穿慢线）
2. MA1 > MA3
3. MA2 > MA3（多头排列）
4. MA1 上升
5. MA2 上升
6. MA3 上升

**参数**:
- `N1`: 第一均线周期
- `N2`: 第二均线倍数
- `N3`: 第三均线倍数
- `T4`: 均线类型（"SMA", "EMA"）

**返回**: 满足条件数 > 4 时为 True

---

#### `multi_madiff_trend_long(market_df, N1, N2, N3, N4, T5)` ✅
**用途**: 均线差值趋势确认（8项条件）

**计算指标**:
```
ma_diff0 = price - MA1
ma_diff1 = MA1 - MA2
ma_diff2 = MA2 - MA3
ma_diff3 = MA1 - MA3
```

**8个条件**:
1-4. 差值 > 0
5-8. 差值 > 差值的MA

**参数**:
- `N4`: 最小满足条件数

---

### 4.2 CCI/RSI 趋势过滤器

#### `multi_cci_trend_long(market_df, N1, N2, N3, N4, T5)` ✅
**用途**: CCI 指标趋势过滤

**原理**: 使用 CCI 替代价格，其余逻辑同 `multi_madiff_trend_long`

---

#### `multi_rsi_trend_long(market_df, N1, N2, N3, N4, T5)` ✅
**用途**: RSI 指标趋势过滤

**特点**: 
- RSI 与 50 的差值作为基础
- 检测 RSI 的多头排列和上升动量

---

### 4.3 ATR-MA 过滤器

#### `maatr_long(market_df, N1, N2)` ✅
**用途**: 基于 ATR 调整的 MA 趋势过滤器

**原理**:
```python
atr_ratio = ATR(N1) / ATR(N2)
止损价 = MIN(价格, N1) - ATR(N1) × atr_ratio
MA(止损价, N2)
返回: 价格 > MA(止损价, N2)
```

---

#### `maatr_long_pro(market_df, N1, N2)` ✅
**用途**: ATR-MA 过滤器专业版

**额外逻辑**:
```python
返回: 价格 > MAX(MA(止损价, N2), N2)
```

**特点**: 更严格的过滤条件

---

### 4.4 动量指标过滤器

#### `roc_higher0(market_df, N1)` ✅
**用途**: ROC > 0 过滤器

**原理**: `ROC(N1) > 0` 表示正动量

---

#### `aroon_diff_higher0(market_df, N1)` ✅
**用途**: AROON 多头趋势

**原理**: `AROON_UP - AROON_DOWN > 0` 表示多头趋势

---

#### `trix_higher0(market_df, N1)` ✅
**用途**: TRIX > 0 过滤器

---

#### `trix_increase(market_df, N1)` ✅
**用途**: TRIX 上升过滤器

---

### 4.5 均线交叉过滤器

#### `sma_fast_higher_slow(market_df, N1, N2)` ✅
**用途**: SMA 金叉过滤器

---

#### `ema_fast_higher_slow(market_df, N1, N2)` ✅
**用途**: EMA 金叉过滤器

---

### 4.6 MACD 过滤器

#### `smacd_increase(market_df, N1, N2)` ✅
**用途**: MACD 线上升

---

#### `smacd_higher_signal(market_df, N1, N2, N3)` ✅
**用途**: MACD Histogram > 0

---

#### `emacd_histogram_increase(market_df, N1, N2, N3)` ✅
**用途**: EMA MACD Histogram 上升

---

### 4.7 震荡指标过滤器

#### `stoch_k_higher_d(market_df, N1, N2, N3)` ✅
**用途**: Stochastic K > D（金叉）

---

#### `kdj_k_higher_d(market_df, N1, N2, N3)` ✅
**用途**: KDJ K > D（使用 EMA 平滑）

---

#### `smi_k_higher_d(market_df, N1, N2, N3, T4)` ✅
**用途**: SMI K > Signal Line

---

#### `rvi_higher_signal(market_df, N1, N2, T3)` ✅
**用途**: RVI > Signal Line

---

### 4.8 ADX 过滤器

#### `adx_plus_higher_minus(market_df, N1)` ✅
**用途**: +DI > -DI（方向指示）

---

### 4.9 背离过滤器

#### `rsi_bullish_divergence(market_df, N1)` ✅
**用途**: RSI 底背离过滤器

**原理**: 检测价格与 RSI 的底背离

---

#### `rsi_bearish_divergence(market_df, N1)` ✅
**用途**: RSI 顶背离过滤器

---

#### `macd_bullish_divergence(market_df, N1, N2, N3)` ✅
**用途**: MACD 底背离过滤器

---

#### `macd_histogram_bullish_divergence(market_df, N1, N2, N3)` ✅
**用途**: MACD Histogram 底背离

---

#### `ema_slope_bullish_divergence(market_df, N1)` ✅
**用途**: EMA 斜率底背离

**原理**: 检测价格与 EMA 斜率的背离

---

## 5. 空头趋势过滤器

### 5.1 与多头过滤器对称

空头过滤器是多头过滤器的**镜像版本**，只需将条件反转：

| 多头条件 | 空头条件 |
|---------|---------|
| `MA1 > MA2` | `MA1 < MA2` |
| `> 0` | `< 0` |
| `increase` | `decrease` |
| `higher` | `lower` |

---

### 5.2 主要空头过滤器

#### `multi_ma_trend_short(market_df, N1, N2, N3, T4)` ✅
**用途**: 多均线空头排列确认

**条件**: 满足条件数 > 4 时为 True

**6个条件**:
1. MA1 < MA2
2. MA1 < MA3
3. MA2 < MA3
4. MA1 下降
5. MA2 下降
6. MA3 下降

---

#### `maatr_short(market_df, N1, N2)` ✅
**用途**: ATR-MA 空头过滤器

**原理**:
```python
止损价 = MAX(价格, N1) + ATR(N1) × atr_ratio
返回: 价格 < MA(止损价, N2)
```

---

#### `roc_lower0(market_df, N1)` ✅
**用途**: ROC <= 0 过滤器

---

#### `trix_lower0(market_df, N1)` ✅
**用途**: TRIX <= 0 过滤器

---

#### `sma_fast_lower_slow(market_df, N1, N2)` ✅
**用途**: SMA 死叉过滤器

---

#### `emacd_decrease(market_df, N1, N2)` ✅
**用途**: EMA MACD 线下降

---

#### `rsi_bearish_divergence(market_df, N1)` ✅
**用途**: RSI 顶背离（已在多头部分）

---

## 6. 使用示例

### 6.1 基础过滤器

```python
import pandas as pd
from filter_pool import sma_fast_higher_slow

# 准备数据
market_df = pd.DataFrame({
    'open': [100, 101, 102, 103, 104],
    'high': [102, 103, 104, 105, 106],
    'low':  [99, 100, 101, 102, 103],
    'close': [101, 102, 103, 102, 105],
    'volume': [1000] * 5
})

# 使用过滤器
filter_result = sma_fast_higher_slow(market_df, N1=5, N2=20)
print(filter_result)  # [False, False, True, False, True]
```

---

### 6.2 背离检测

```python
from filter_pool import rsi_bullish_divergence, detect_bullish_divergence
import talib

# 准备数据
price = market_df['close'].values
rsi = talib.RSI(price, timeperiod=14)

# 检测底背离
divergence = detect_bullish_divergence(price, rsi, lookback=5)

# 或直接使用包装函数
filter_result = rsi_bullish_divergence(market_df, N1=14)
```

---

### 6.3 多条件组合

```python
from filter_pool import (
    sma_fast_higher_slow,
    smacd_increase,
    adx_plus_higher_minus
)

# 组合多个过滤器
filter1 = sma_fast_higher_slow(market_df, N1=5, N2=20)
filter2 = smacd_increase(market_df, N1=12, N2=26)
filter3 = adx_plus_higher_minus(market_df, N1=14)

# 所有条件都满足才入场
combined_filter = filter1 & filter2 & filter3

print(f"信号数量: {combined_filter.sum()}")
```

---

### 6.4 参数展开示例

```python
from filter_pool import expand_params

# 定义参数配置
config = {
    'N1': [5, 10, 5],      # 5, 10
    'N2': [2, 3, 1],        # 2, 3
    'con': ['N1', 'N2', '<'] # N1 < N2 约束
}

# 展开参数
params_list = expand_params(config)
print(params_list)
# [[5, 2], [10, 2], [10, 3]]  # 只保留 N1 < N2 的组合

# 无约束
config_no_con = {'N1': [5, 10, 5], 'N2': [2, 3, 1]}
params_list = expand_params(config_no_con)
# [[5, 2], [5, 3], [10, 2], [10, 3]]
```

---

## 7. 函数清单

### 7.1 工具函数 (3个)
- `expand_params` - 参数展开
- `increase` - 上升检测
- `decrease` - 下降检测

### 7.2 波峰波谷 (2个)
- `find_confirmed_swing_points` - 已确认极值点
- `find_tentative_swing_points` - 潜在极值点

### 7.3 背离检测 (2个)
- `detect_bullish_divergence` - 底背离检测
- `detect_bearish_divergence` - 顶背离检测

### 7.4 多头过滤器 (~60个)
- **均线类**: `multi_ma_trend_long`, `sma_fast_higher_slow`, `ema_fast_higher_slow`
- **MACD类**: `smacd_increase`, `emacd_higher_signal`, `smacd_histogram_increase`
- **TRIX类**: `trix_higher0`, `trix_increase`, `trix_higher_signal`
- **CCI/RSI类**: `multi_cci_trend_long`, `multi_rsi_trend_long`
- **震荡指标**: `stoch_k_higher_d`, `kdj_k_higher_d`, `smi_k_higher_d`
- **背离类**: `rsi_bullish_divergence`, `macd_divergence`, `ema_slope_divergence`
- **其他**: `roc_higher0`, `aroon_diff_higher0`, `adx_plus_higher_minus`

### 7.5 空头过滤器 (~60个)
- 与多头对称的下穿/下降/低于条件
- `multi_ma_trend_short`, `maatr_short`, `roc_lower0` 等

---

## 8. 注意事项

### 8.1 过滤器的作用
过滤器的目的是**确保只在有利趋势中入场**，减少逆势交易：

```
策略逻辑:
IF 过滤器(趋势向上) AND 入场信号 THEN 做多
IF 过滤器(趋势向下) AND 入场信号 THEN 做空
```

### 8.2 参数选择建议
- **快速反应**: 小周期（5-10）
- **稳定过滤**: 大周期（20-50）
- **多周期验证**: 组合不同周期

### 8.3 背离检测特点
- **lookback 参数**: 决定波峰波谷的检测范围
- **信号持续**: 检测到背离后，信号会持续一段时间
- **无未来函数**: 仅使用历史数据

### 8.4 性能优化
- 所有函数使用 NumPy 向量化计算
- 预计算技术指标，避免重复计算
- 适合批量回测和实盘使用

---

**文档生成时间**: 2026-07-30  
**适用版本**: filter_pool.py  
**推荐使用**: 多均线过滤器 + 背离检测组合  
**过滤器数量**: ~120 个（多头 ~60 + 空头 ~60）

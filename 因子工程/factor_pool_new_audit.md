# factor_pool_new.py 重新审计报告

- **审计对象**：`D:\IB_CTA_SYS\因子工程\factor_pool_new.py`
- **审计日期**：2026-10-17
- **审计方式**：完整源码静态阅读、函数调用关系梳理、注册表与输出接口检查
- **本次范围**：指标概述、指标分类、参数与输出、注册因子结构、数值稳定性、NaN/Inf、预热区、参数校验、DataFrame 副作用和接口一致性
- **本次变更**：仅新增本 Markdown 文档，未修改 `factor_pool_new.py`

> 本文是对当前新版本脚本的重新审计，不等同于完整实盘回测或逐点参考实现验证。涉及 TA-Lib 版本差异、指标定义差异和极端行情边界的项目，在文末单独列为需要运行验证的事项。

---

## 一、总体结论

`factor_pool_new.py` 已形成一个“基础指标池 + 工具层 + 通道信号层 + 复合信号层 + 参数注册表”的因子工程脚本，约 2002 行，无显式 class 定义，核心计算以 NumPy、Pandas 和 TA-Lib 为主。

整体结构清晰，当前主要服务于多组长方向通道因子和 higher 阈值因子。脚本具有以下特征：

1. 基础指标覆盖价格/均线、趋势、动量振荡器、波动率、成交量和资金流。
2. 所有通道类注册因子统一输出布尔信号、上下通道和中间指标序列。
3. `right_long`、`right_2ma_diff_long`、`right_hist_long`、`right_higher_long` 四个注册表承担参数空间定义和函数发现。
4. 参数展开器支持静态枚举、`arange`/`linspace`/`logspace`、参数引用、派生整数和浮点参数。
5. 先前审计中要求的 CCI 参数顺序、ATR、ADX、Convexity 的 MOM 差分、STOCH 零分母、高 version 的局部 `c` 数组等修复已经体现在当前文件中。
6. 当前仍需要优先关注：
   - `SuperTrend` 的 ATR 预热和初始化位置；
   - `rolling_func` 对 `1 < min_periods < w` 的语义处理；
   - `VPT`、`PVI`、`NVI` 在收盘价为零时的除零问题；
   - 多层复合指标的实际 warm-up 长度；
   - `STOCH` 文档与实现使用 EMA 的不一致；
   - `channel_me` 对非法通道类型缺少显式错误；
   - `MFI` 在正资金流为零、负资金流非零时保持 NaN 的处理；
   - 输入长度、dtype、有限值约束在不同指标之间不统一。

---

## 二、脚本结构

| 行号范围 | 模块 | 主要职责 |
|---:|---|---|
| 1-6 | 模块声明与依赖 | 导入 NumPy、Pandas、TA-Lib 和类型工具 |
| 8-720 | 基础指标池 | 价格/均线、趋势、动量、波动率、量价指标 |
| 721-817 | 参数展开层 | 展开参数配置并生成组合 |
| 819-831 | 信号 ID 和常量信号 | 生成信号 ID、全真/全假信号 |
| 834-858 | NumPy 工具层 | 移位、前向填充 |
| 859-1148 | 滚动统计层 | 自定义 rolling 归约、统计、相关和分位排名 |
| 1150-1158 | 派生滚动工具 | 历史分位和已实现波动率 |
| 1160-1170 | 穿越判断 | crossover、crossunder |
| 1172-1256 | 通道与信号层 | 通道构造、通道信号、中线计算 |
| 1258-1431 | `right_long` | 基础指标直接接入通道信号 |
| 1434-1447 | 复合样式函数 | 两均线差、Histogram、标准差均线 |
| 1449-1652 | `right_2ma_diff_long` | 指标再经过两均线差后接入通道 |
| 1654-1857 | `right_hist_long` | 指标再经过 Histogram 后接入通道 |
| 1859-2000 | `right_higher_long` | 指标与波动阈值 `c` 比较 |

文件中多处使用 `if True:` 进行视觉分组。它们没有实际条件分支作用，不影响结果，但会增加源码层级。

---

## 三、基础指标按类别归类

### 3.1 价格、均线和趋势基础指标

| 函数 | 行号 | 输入 | 输出 | 用途与备注 |
|---|---:|---|---|---|
| `MA` | 14-25 | 一维序列、周期、`SMA/EMA/WMA` | 一维数组 | 统一移动平均封装；未知类型抛出 `ValueError` |
| `EMA_MA_diff` | 28-31 | `yz`、`N1` | 一维数组 | `EMA(yz)-SMA(yz)`，衡量均线差异 |
| `MOM` | 33-34 | `yz`、`N1` | 一维数组 | TA-Lib 动量值 |
| `EMA_SLOPE` | 36-52 | `close`、周期 | `(EMA, slope)` | EMA 与一周期前 EMA 的差值 |
| `ATR` | 54-70 | `high/low/close`、周期 | 一维数组 | TA-Lib ATR，保留 TA-Lib 预热 NaN |
| `MASS` | 72-100 | `high/low/close`、两级周期、均线类型 | 一维数组 | 通过真实波动范围的均线比值衡量波动扩张 |
| `BBANDS` | 102-123 | `close`、周期、标准差倍数 | `(upper, middle, lower)` | 手工组合 SMA 与 STDDEV 的布林带 |
| `KChannels` | 125-147 | `high/low/close`、EMA 周期、ATR 周期、倍数 | `(upper, middle, lower)` | 独立的 Keltner Channel 实现 |
| `SuperTrend` | 454-499 | `high/low/close`、周期、倍数 | `(supertrend, direction)` | ATR 通道递推趋势线，方向为 `1/-1` |

#### 说明

- `BBANDS` 和 `channel_up_dn` 中的 BB 不是完全同一层实现。`BBANDS` 返回完整三条线，而 `channel_up_dn` 根据 `BB/BB2/BB3` 选择不同的两条线。
- `KChannels` 是独立基础指标；注册通道中的 `KC` 则使用另一套基于 `yz` 的 3 期高低价和 ATR 计算，二者不能直接视为同一个实现。
- `ATR` 已改为 TA-Lib 实现，但输入数组长度一致性和价格合法性仍主要依赖调用方与 TA-Lib。

---

### 3.2 趋势强度和方向指标

| 函数 | 行号 | 输入 | 输出 | 用途与备注 |
|---|---:|---|---|---|
| `ADX` | 149-163 | `high/low/close`、周期 | `(PLUS_DI, MINUS_DI, ADX)` | TA-Lib 趋势方向和趋势强度 |
| `AROON` | 266-295 | `high/low`、周期 | `(aroon_down, aroon_up)` | 手工滚动窗口 Aroon |
| `AROONOSC` | 226-237 | `high/low`、周期 | 一维数组 | TA-Lib Aroon Oscillator |
| `MACD` | 297-318 | `close`、快/慢/信号周期 | `(macd, signal, hist)` | EMA MACD，手工组合 EMA |
| `SMACD` | 321-340 | `close`、快/慢/信号周期 | `(macd, signal, hist)` | SMA 版本 MACD |
| `SMACD_2` | 342-361 | `close`、两级周期、信号周期 | 五元组 | 先平滑再构造 SMA 差值和 Histogram |

#### 说明

- `MACD` 没有直接调用 TA-Lib `MACD`，而是手工计算 EMA、差值和信号线；其预热起点可能与 TA-Lib `MACD` 不同。
- `AROON` 是手工实现，`AROONOSC` 是 TA-Lib 实现，两者窗口定义、tie-breaking 和预热行为需要单独逐点比较。
- `ADX` 保持三数组输出接口，但其三个数组的有效起点由 TA-Lib 决定。

---

### 3.3 动量和振荡器指标

| 函数 | 行号 | 输入 | 输出 | 用途与备注 |
|---|---:|---|---|---|
| `TSI` | 165-194 | `close`、两级周期、均线类型 | 一维数组 | 双层平滑的价格变化/绝对变化比值 |
| `RSI` | 196-205 | `close`、周期 | 一维数组 | TA-Lib RSI |
| `TRIX` | 207-217 | `close`、周期 | 一维数组 | TA-Lib TRIX |
| `CCI` | 218-225 | `high/low/close`、周期 | 一维数组 | TA-Lib CCI；当前统一为高、低、收顺序 |
| `CMO` | 239-264 | `close`、周期 | 一维数组 | 手工 EMA 版本的 Chande Momentum Oscillator |
| `STOCH` | 363-391 | `high/low/close`、快速 K、慢 K、慢 D 周期 | `(slowk, slowd)` | 手工 RSV，再用 EMA 平滑 |
| `SMI` | 393-425 | `high/low/close`、三组周期、均线类型 | `(smi, slowd)` | Stochastic Momentum Index |
| `Relative_Vigor_Index` | 427-452 | `open/high/low/close`、三组周期、均线类型 | `(slowk, slowd)` | 收盘开盘差与高低差的比值平滑 |
| `STOCHRSI`（直接 TA-Lib 调用） | 注册函数中调用 | `close`、周期 | `(fastk, fastd)` | Stochastic RSI，未单独包装基础函数 |

#### 说明

- `STOCH` 的零高低区间已经使用 NaN 掩码避免除零，但函数文档写的是 TA-Lib/SMA，实际代码使用 `MA(..., "EMA")` 计算 slow K 和 slow D，存在说明与实现不一致。
- `RSI` 和 STOCH K 的 higher 版本已经将指标中心化为 `指标 - 50` 后再与阈值比较；返回的 `signal1^yz` 仍为原始指标值。
- `SMI`、RVI 和 STOCH 的平滑层会显著延长实际有效预热区。

---

### 3.4 波动率、分布和二阶派生指标

| 函数 | 行号 | 输入 | 输出 | 用途与备注 |
|---|---:|---|---|---|
| `RMS` | 501-521 | `close`、周期、均线类型 | 一维数组 | 一阶价格变化平方的均方根 |
| `Skew` | 523-549 | `close`、周期、均线类型 | 一维数组 | 基于三阶变化与 RMS 的自定义偏度 |
| `Convexity` | 551-572 | `close`、周期、均线类型 | 一维数组 | 长周期 MOM 波动与一周期 RMS 的比值 |
| `signal_func_style_stdma` | 1444-1447 | 序列、标准差周期、均线周期 | 一维数组 | 滚动标准差再做 SMA，用于 higher 阈值 |
| `_realized_vol` | 1155-1158 | `close`、窗口 | 一维数组 | 对数收益滚动标准差，未年化 |

#### 说明

- `Convexity` 已改用 `talib.MOM(close, timeperiod=timeperiod)`，不再使用高阶 `np.diff`。
- `RMS` 当前把预热区和真实零波动区都初始化为 0，导致无效区与真实零波动无法区分。
- `_realized_vol` 对 `close <= 0` 没有显式保护，可能产生 `-inf` 或 NaN。
- `Skew` 不是 Pandas 标准 rolling skew 的直接实现，而是基于 RMS 的自定义版本。

---

### 3.5 成交量和资金流指标

| 函数 | 行号 | 输入 | 输出 | 用途与备注 |
|---|---:|---|---|---|
| `OBV` | 577-587 | `close`、`volume` | 一维数组 | 按收盘涨跌累积成交量；首根方向为 0 |
| `VPT` | 589-599 | `close`、`volume` | 一维数组 | 价格变化率乘成交量的累计值 |
| `AD` | 601-617 | `high/low/close/volume` | 一维数组 | 累积/派发线 |
| `PVI` | 619-639 | `close`、`volume` | 一维数组 | 成交量增加时更新的正量指标 |
| `NVI` | 641-661 | `close`、`volume` | 一维数组 | 成交量下降或持平时更新的负量指标 |
| `MFI` | 663-693 | `high/low/close/volume`、周期 | 一维数组 | 典型价格资金流的滚动比率 |
| `VWAP` | 695-718 | `high/low/close/volume`、周期、均线类型 | 一维数组 | 滚动 VWAP，不是日内重置 VWAP |

#### 主要风险

- `VPT`、`PVI`、`NVI` 均存在 `close[:-1] == 0` 时的除零风险。
- `MFI` 已处理正负资金流均为零、正流非零负流为零的情形，但正流为零、负流非零时没有显式赋值，结果保持 NaN；需要确认是否符合策略定义。
- `OBV` 的初始值和 TA-Lib/外部行情系统可能存在约定差异。
- 所有成交量指标都没有统一禁止负成交量，也没有统一处理 NaN/Inf。

---

## 四、工具函数与信号基础设施

### 4.1 参数展开和信号 ID

#### `expand_params`（725-817）

支持：

- `arange`、`linspace`、`logspace`；
- `*arange`、`*linspace`、`*logspace` 参数引用；
- `100-`、`0-`、`=` 派生参数；
- `N` 整数参数、`F` 浮点参数、`T` 字符串枚举、`B` 布尔参数。

当前已具备的校验：

- 配置必须是非空字典；
- 参数名必须为字母加数字后缀；
- 参数值必须为非空 list/tuple；
- B 参数必须为布尔值；
- 派生参数引用目标必须存在；
- N/F 参数在输出阶段做类型转换和精度处理。

仍需注意：

1. N/F 参数的元素类型没有在进入 NumPy 运算前统一校验。
2. 派生参数依赖配置顺序，配置顺序错误时的错误信息不够统一。
3. `np.meshgrid` 生成笛卡尔积，参数规模扩大时可能造成内存爆炸。
4. `drop_duplicates()` 在浮点四舍五入之前执行，可能留下最终数值相同的重复组合。
5. N 派生值除零外被限制为至少 2，这属于业务规则，应确认是否适用于所有指标。

#### `generate_signal_ids`（819-822）

生成形如 `signal_name^param1^param2` 的 ID。当前未对 signal 名称类型、参数字符串中的 `^` 或浮点格式做额外约束。

---

### 4.2 数组工具

| 函数 | 行号 | 行为 | 审计结论 |
|---|---:|---|---|
| `is_true_signal` | 825-827 | 返回等长全 True 数组 | 简单稳定，仅依赖 DataFrame 长度 |
| `is_false_signal` | 829-831 | 返回等长全 False 数组 | 简单稳定，仅依赖 DataFrame 长度 |
| `shift_numpy` | 834-842 | 后移并以 NaN 补齐 | 已处理 `n<0`、`n=0`、`n>=len` |
| `ffill_numpy` | 844-856 | NumPy 前向填充 | Inf 会被当成有效值继续传播；负 limit 未显式拒绝 |
| `crossover` | 1160-1164 | 当前上穿上一周期基准 | 仅把 `np.ndarray` 识别为数组基准 |
| `crossunder` | 1166-1170 | 当前下穿上一周期基准 | list/Series 基准不会走数组分支 |

`shift_numpy` 在 `n=0` 时返回副本，修复了原先切片为空的问题。需要注意，移位结果统一为浮点数组，整数和布尔输入会发生 dtype 变化。

---

### 4.3 `rolling_func` 滚动统计层

`rolling_func`（859-1148）是本文件中功能最复杂的通用工具，支持：

- 基础归约：`max`、`min`、`sum`、`prod`、`mean`、`median`；
- 统计：`std`、`var`、`ptp`、`iqr`、`rms`、`skew`、`kurt`；
- 位置和计数：`argmax`、`argmin`、`count`、`count_nonzero`；
- 衍生统计：`cv`、`pos_ratio`、`slope`、`second_max`；
- 布尔归约：`any`、`all`；
- 双序列计算：`corr`、`cov`；
- 分位数：`quantile`、`percentile`；
- 滚动分位排名：`rank_pct`；
- 自定义 callable。

优点：

- 支持 NumPy 数组、list、Series 输入；
- 支持可选 NaN 安全计算；
- 对双序列长度不一致有显式检查；
- 对相关和协方差的有效样本数小于 2 做了 NaN 处理；
- 返回结果等长。

重点问题：

1. **`min_periods` 中间值语义不完整**

   当前只在 `min_periods >= w` 时对头部整体补 NaN；当 `1 < min_periods < w` 时，头部不完整窗口仍会直接计算，没有按照有效样本数量逐点屏蔽。因此它与 Pandas `rolling(..., min_periods=min_periods)` 并不完全一致。

2. **窗口参数缺少统一校验**

   `w <= 0`、`min_periods <= 0`、`min_periods > w` 没有统一显式错误；`w` 大于输入长度时会被改写为输入长度，可能掩盖调用方配置问题。

3. **零分母风险**

   - `cv` 在均值为零时可能产生 Inf/NaN；
   - `pos_ratio` 在无有效样本时存在 0/0；
   - `corr` 在零方差窗口时产生 NaN，虽通常合理，但应明确；
   - `rank_pct` 对未知 method 默认走 max 分支，而不是直接报错。

4. **NaN 安全行为不完全统一**

   `count_nonzero` 在 nan-safe 和非 nan-safe 分支中实际处理一致，NaN 可能被计作非零；全 NaN 窗口使用 `nanmax`、`nanmin`、`nanquantile` 时可能产生警告。

---

## 五、通道和信号层

### 5.1 `channel_to_signal_np`（1175-1208）

输入为指标序列 `yz`、上轨 `up`、下轨 `dn`、方向 `direction` 和模式 `side`。

- `side="right"`：指标超过上轨或跌破下轨后维持水平状态；
- `side="left"`：通过 crossover/crossunder 识别穿越事件，再前向填充；
- `direction` 支持 `long/short/1/-1/True/False`；
- 返回等长布尔数组。

优点：

- 已对 `side`、`direction` 和三条数组的长度进行校验；
- 最终输出类型统一为 bool。

风险：

- 无法判断的 NaN 区域最终被转换为 False，未知状态与明确空仓状态被合并；
- `False` 与数值 0 的语义接近，但允许集合没有显式包含 0；
- 相等边界的穿越行为依赖比较运算符，需使用样本序列验证。

### 5.2 `channel_up_dn`（1211-1244）

支持六类通道：

| 类型 | 实际实现 |
|---|---|
| `BB` | TA-Lib BBANDS 的 `upper` 与 `middle` |
| `BB2` | TA-Lib BBANDS 的 `middle` 与 `lower` |
| `BB3` | TA-Lib BBANDS 的 `upper` 与 `lower` |
| `KC` | `yz` 的 3 期最高/最低构造 ATR，再按 `M2` 扩展 |
| `QT` | Pandas rolling quantile |
| `MM` | TA-Lib rolling max/min |

注意：

- 当前 BB 分支返回顺序是有意保留的设计，不能按普通标准布林上下轨命名直接理解。
- `BB`、`BB2`、`BB3` 实际分别选择三条布林线中的不同组合，应在调用侧明确其语义。
- 所有通道上下轨会先通过 `shift_numpy` 后再判断，因此当前信号使用前一周期通道，增加一周期 NaN 预热。
- `M1` 已校验为正整数，`M2` 已校验为有限数，但没有限制 `M2 >= 0`。
- 注册通道 `KC` 与基础函数 `KChannels` 的实现不同，名称相同但算法不完全一致。

### 5.3 `channel_me`（1247-1256）

支持：

- `T1="MA"`：SMA 中线；
- `T1="QT"`：滚动分位数中线。

问题：

- 传入其他 `T1` 时 `me` 未定义，最终会触发 `UnboundLocalError`；
- `direction` 和 `side` 参数当前未使用；
- 没有复用 `channel_up_dn` 的统一参数校验。

---

## 六、复合信号样式函数

| 函数 | 行号 | 计算逻辑 | 主要用途 |
|---|---:|---|---|
| `signal_func_style_2madiff` | 1435-1437 | `talib.MA(yz0,M1)-talib.MA(yz0,M2)` | 两均线差 |
| `signal_func_style_hist` | 1439-1442 | 两均线差再减其 `M3` 期 SMA | Histogram 风格因子 |
| `signal_func_style_stdma` | 1444-1447 | `SMA(STDDEV(yz0,M2),M1)` | higher 的波动阈值 |

审计观察：

- 这三个函数直接使用 `talib.MA`，没有复用上方的 `MA` 包装器，因此默认 MA 类型依赖 TA-Lib 默认值。
- 没有校验 `M1`、`M2`、`M3` 的正性或周期关系。
- 多层平滑会把有效起点进一步向后推迟，但调用方没有统一计算完整 warm-up。
- `signal_func_style_stdma` 的参数顺序容易误解：`M1` 是最终 SMA 周期，`M2` 是 STDDEV 周期。

---

## 七、四个注册表和因子归类

### 7.1 注册表数量

| 注册表 | 因子数量 | 参数键结构 | 输出结构 |
|---|---:|---|---|
| `right_long` | 19 | `N1/T2/N3/F4/T5/T6` | `price^signal_bool`、`signal1^up`、`signal1^dn`、`signal1^yz` |
| `right_2ma_diff_long` | 19 | `N1/T2/N3/F4/T5/T6` | 同上 |
| `right_hist_long` | 19 | `N1/T2/N3/F4/T5/T6` | 同上 |
| `right_higher_long` | 11 | `N1/N2/F3` | `price^signal_bool`、`signal1^yz`、`signal1^c` |
| **合计** | **68** | - | - |

### 7.2 `right_long`：基础指标直接接入通道

函数列表：

- `ma_right_long`
- `ema_sma_right_long`
- `macd_right_long`
- `macd_h_right_long`
- `mom_right_long`
- `tsi_right_long`
- `rsi_right_long`
- `trix_right_long`
- `cci_right_long`
- `aroonosc_right_long`
- `SLOPE_right_long`
- `smi_right_long`
- `smi_j_right_long`
- `STOCH_k_right_long`
- `STOCH_j_right_long`
- `RVI_k_right_long`
- `RVI_j_right_long`
- `STOCHRSI_k_right_long`
- `STOCHRSI_j_right_long`

主要作用是将单个基础指标或其直接输出接入 `channel_up_dn`。

### 7.3 `right_2ma_diff_long`：指标先做两均线差

函数列表：

- `ma_2madiff_right_long`
- `mom_2madiff_right_long`
- `ema_sma_2madiff_right_long`
- `macd_2madiff_right_long`
- `macd_h_2madiff_right_long`
- `trix_2madiff_right_long`
- `cci_2madiff_right_long`
- `tsi_2madiff_right_long`
- `rsi_2madiff_right_long`
- `aroonosc_2madiff_right_long`
- `SLOPE_2madiff_right_long`
- `SMI_k_2madiff_right_long`
- `SMI_j_2madiff_right_long`
- `STOCH_k_2madiff_right_long`
- `STOCH_j_2madiff_right_long`
- `RVI_k_2madiff_right_long`
- `RVI_j_2madiff_right_long`
- `STOCHRSI_k_2madiff_right_long`
- `STOCHRSI_j_2madiff_right_long`

大部分使用：

```python
signal_func_style_2madiff(yz0, int(N1 * 0.5), N1)
```

### 7.4 `right_hist_long`：指标先做 Histogram

函数列表：

- `ma_hist_right_long`
- `mom_hist_right_long`
- `ema_sma_hist_right_long`
- `macd_hist_right_long`
- `macd_h_hist_right_long`
- `trix_hist_right_long`
- `cci_hist_right_long`
- `tsi_hist_right_long`
- `rsi_hist_right_long`
- `aroonosc_hist_right_long`
- `SLOPE_hist_right_long`
- `SMI_k_hist_right_long`
- `SMI_j_hist_right_long`
- `STOCH_k_hist_right_long`
- `STOCH_j_hist_right_long`
- `RVI_k_hist_right_long`
- `RVI_j_hist_right_long`
- `STOCHRSI_k_hist_right_long`
- `STOCHRSI_j_hist_right_long`

大部分使用：

```python
signal_func_style_hist(yz0, int(N1 * 0.5), N1)
```

### 7.5 `right_higher_long`：波动阈值比较

函数列表：

- `macd_higher_long`
- `macd_h_higher_long`
- `ema_sma_higher_long`
- `tsi_higher_right_long`
- `rsi_higher_right_long`
- `aroonosc_higher_right_long`
- `STOCH_k_higher_right_long`
- `STOCH_j_higher_right_long`
- `SMI_j_higher_right_long`
- `RVI_j_higher_right_long`
- `STOCHRSI_j_higher_right_long`

核心逻辑为：

```python
yz_std = signal_func_style_stdma(yz, N2, N1)
c = F3 * yz_std
signal_con = yz > c
```

RSI 和 STOCH K 版本已改为：

```python
yz_centered = yz0 - 50.0
c = F3 * signal_func_style_stdma(yz_centered, N2, N1)
signal_con = yz_centered > c
```

当前 higher 函数中的 `c` 都是局部数组，没有写回输入 DataFrame。

---

## 八、注册函数接口一致性

### 8.1 通道类函数

大多数通道函数采用：

```python
market_df, N1, T2, N3, F4, T5="right", T6="long"
```

输出统一为：

```python
{
    "price^signal_bool": signal_con,
    "signal1^up": up,
    "signal1^dn": dn,
    "signal1^yz": yz,
}
```

优点：

- 注册表调用接口统一；
- 输出键稳定；
- `signal_con`、`up`、`dn`、`yz` 通常保持等长。

潜在不一致：

1. `N3` 在不同函数中语义不同：可能是通道周期、MACD slow period、STOCH slow K 周期或派生平滑周期。
2. 有些函数读取 `open/high/low` 后未使用，说明包装函数接口存在历史遗留冗余。
3. `.values`、`.to_numpy()` 两种取数组方式混用。
4. 个别函数用 `N3` 直接作为 STOCH slow K 周期，另一些函数用 `max(5, int(N3*0.1))`，同名参数的实际意义不一致。
5. `T5/T6` 在注册表中固定为 right/long，但仍作为函数参数暴露，调用者可传入其他值。

### 8.2 Higher 类函数

输出统一为：

```python
{
    "price^signal_bool": signal_con,
    "signal1^yz": yz,
    "signal1^c": c,
}
```

风险：

- NaN 与阈值比较后会变成 False，没有保留未知状态；
- RSI/STOCH K 内部比较的是中心化值，但输出的 `signal1^yz` 是原始值；
- `signal1^c` 位于中心化尺度，和原始 RSI/STOCH 值不在同一坐标系，不适合直接叠加可视化；
- `F3=0` 时阈值为零，信号本质上退化为严格大于零的比较。

---

## 九、NaN、Inf、预热区和零分母审计

### 9.1 已处理的主要边界

当前已有显式保护的区域包括：

- `MASS`：二级均线分母无效时保留 NaN；
- `TSI`：绝对变化均线分母无效时保留 NaN；
- `CMO`：涨跌 EMA 之和无效时保留 NaN；
- `STOCH`：高低区间为零时保留 NaN；
- `SMI`：平滑高低范围无效时保留 NaN；
- `Relative_Vigor_Index`：平均高低区间无效时保留 NaN；
- `AD`：单根高低范围无效时不除零；
- `MFI`：部分零资金流场景有显式处理；
- `VWAP`：平均成交量无效时保留 NaN；
- `channel_to_signal_np`：校验输入数组长度；
- `shift_numpy`：处理负移位、零移位和超长移位。

### 9.2 仍存在的 Inf 或污染路径

| 位置 | 风险 |
|---|---|
| `VPT` 596-598 | 前一收盘价为 0 时除零 |
| `PVI` 627-639 | 前一收盘价为 0 时除零，并可能污染后续累计值 |
| `NVI` 649-661 | 前一收盘价为 0 时除零，并可能污染后续累计值 |
| `_realized_vol` 1157-1158 | `log(close)` 对非正价格产生 Inf/NaN |
| `rolling_func.cv` 999-1000 | 滚动均值为 0 时除零 |
| `rolling_func.pos_ratio` 1001-1002 | 有效样本数为 0 时 0/0 |
| `Convexity` 566-570 | 极端差分平方可能溢出，组合指标需要额外有限性验证 |
| `ffill_numpy` 846-856 | Inf 被视为有效值并向后传播 |

### 9.3 预热区处理不足

以下函数只检查了部分窗口，实际有效起点可能更晚：

- `MASS`：84-85；
- `KChannels`：137-140；
- `MACD`：308-311；
- `SMACD`：330-333；
- `SMACD_2`：351-354；
- `STOCH`：377-380；
- `SMI`：405-408；
- `SuperTrend`：465-480；
- `signal_func_style_2madiff`、`signal_func_style_hist`、`signal_func_style_stdma`：1435-1447 及所有下游注册函数。

多层指标应根据完整调用链计算 warm-up，而不能只按第一层最大周期判断。

---

## 十、重点问题分级

### 高优先级

#### 1. SuperTrend 初始化位置可能与 ATR 首个有效值错位

位置：454-499，尤其是 472、478-480。

当前：

```python
atr = talib.ATR(..., timeperiod=timeperiod)
start = timeperiod - 1
direction[start] = 1
supertrend[start] = lower_band[start]
```

TA-Lib ATR 通常在更晚的位置才出现首个有效值，而代码在 `timeperiod - 1` 位置初始化，可能把 NaN 作为初始趋势线继续递推，导致趋势线长期 NaN 或方向结果失真。

建议使用最小长度、恒定行情、单边上涨、单边下跌和中途反转数据验证。

#### 2. `rolling_func` 没有完整实现中间 `min_periods`

位置：1142-1148。

当 `1 < min_periods < w` 时，头部样本不足的窗口仍可能直接输出结果，和 Pandas 语义不一致。该问题会影响滚动均值、统计量、分位数、相关性、协方差和历史分位排名。

#### 3. VPT/PVI/NVI 的零价格除法

位置：597、628、650。

当 `close[:-1] == 0` 时会生成 Inf，随后可能污染整个累计序列。应明确零价格的业务处理策略，而不是只依赖 NumPy 警告或下游过滤。

#### 4. 多层复合指标 warm-up 不完整

MACD、SMACD、STOCH、SMI、RVI、两均线差、Histogram 和 higher 阈值均存在多层平滑。当前许多函数只依据第一层窗口做长度判断，未统一记录完整有效起点。

#### 5. STOCH 的文档和实现不一致

位置：363-391。

文档写明 TA-Lib/SMA，但实际使用手工 RSV 和 EMA 平滑。若策略依赖标准 STOCH 或 TA-Lib STOCH，当前结果可能存在系统性差异。

#### 6. `channel_me` 非法类型错误不明确

位置：1247-1256。

除 `MA`、`QT` 外的通道类型会导致未定义局部变量错误，应记录为接口鲁棒性问题。

### 中优先级

1. 大多数指标没有统一检查输入数组长度、维度、dtype 和有限值。
2. `MFI` 的正流为零/负流非零分支保持 NaN，需要确认是否应定义为 0。
3. `RMS` 预热无效值和真实零波动都返回 0。
4. `channel_to_signal_np` 将未知 NaN 状态转换为 False。
5. higher 输出的 RSI/STOCH K 指标与 `c` 阈值不处于同一尺度。
6. `MACD`、`SMACD` 和 `SMACD_2` 未统一校验快周期小于慢周期。
7. `channel_up_dn` 的 BB/BB2/BB3 命名容易被误解；当前特殊返回顺序是既有设计，应在使用方文档中明确。
8. 基础 `KChannels` 和通道 `KC` 的算法不一致，可能造成同名指标理解偏差。
9. `rolling_func` 中未知 rank method 默认走 max，而不是抛出错误。
10. 多处包装函数读取未使用的 OHLC 字段，增加维护噪声。

### 低优先级或可维护性问题

1. `if True:` 仅用于视觉分组，增加缩进层级。
2. 部分指标的中文/英文注释与实际指标名称不准确，例如 AROONOSC 注释复用了 TRIX 描述。
3. `Relative_Vigor_Index` 的参数名 `open` 遮蔽 Python 内置名称。
4. 各函数返回单数组、二元组、三元组、五元组并存，缺少统一接口说明。
5. `.values` 和 `.to_numpy()` 混用，建议统一风格。

---

## 十一、DataFrame 副作用审计

静态阅读未发现注册函数对输入 `market_df` 进行列写入、删除、索引修改或原地赋值。

当前确认：

- higher 函数中的 `c` 是局部 NumPy 数组；
- 未发现 `market_df['c'] = ...` 写回；
- `.values`、`.to_numpy()` 当前仅用于读取；
- `pd.Series(yz).rolling(...)` 使用临时 Series，不会直接修改输入 DataFrame。

仍需注意：

- 代码没有统一检查必需列是否存在，缺列时会直接抛出原始 `KeyError`；
- 异常 dtype、对象列或非数值列可能在 NumPy/TA-Lib 层产生隐式转换或报错；
- `.values` 在某些 dtype 情况下可能返回底层视图，当前代码没有对其写入，但后续维护时应避免原地修改。

---

## 十二、已体现的前次审计修复

当前文件中可确认的修复包括：

1. `MA` 对未知类型抛出 `ValueError`，不再静默回退 SMA。
2. `ATR` 改用 TA-Lib `ATR`。
3. `ADX` 改用 TA-Lib `PLUS_DI`、`MINUS_DI`、`ADX`。
4. `CCI` 包装函数和注册调用统一使用 `high, low, close`。
5. `Convexity` 使用 `talib.MOM`，并对 RMS 分母做有效性判断。
6. `STOCH` 对高低区间为零的窗口使用 NaN 掩码，避免 Inf。
7. `OBV` 第一根方向固定为 0。
8. `MFI`、`VWAP` 的无效数值区域改用 NaN 初始化。
9. `shift_numpy` 已支持 `n=0`，并处理负值和超长移位。
10. `channel_to_signal_np` 已校验方向、模式和数组长度。
11. `channel_up_dn` 已校验通道类型、周期和有限倍数。
12. RSI higher 和 STOCH K higher 已将指标中心化后与中心化波动阈值比较，并保留 `AUDIT FIX` 标记。
13. higher 因子不再把 `c` 写入输入 DataFrame。
14. BB 分支的既有特殊返回顺序保持不变。

---

## 十三、建议的验证矩阵

### 13.1 合成数据边界

建议至少覆盖：

- 输入长度小于、等于和刚好超过指标窗口；
- 全部价格恒定；
- `high == low`；
- `close == 0`；
- `volume == 0`；
- 负成交量；
- 输入包含 NaN；
- 输入包含 Inf；
- 高低收长度不一致；
- 周期为 0、负数、浮点数；
- MACD fast period 大于或等于 slow period；
- `channel_me` 传入非法通道类型；
- `rolling_func` 使用 `min_periods=2`、`w-1` 和 `w`；
- rolling 全 NaN 窗口；
- corr/cov 常数序列；
- SuperTrend 单边上涨、单边下跌和反转。

### 13.2 参考实现逐点对照

建议重点对照：

- TA-Lib `MACD`；
- TA-Lib `STOCH`；
- TA-Lib `MFI`；
- TA-Lib `OBV`；
- TA-Lib `AD`；
- Pandas rolling mean/std/quantile/skew/kurt；
- 标准 SuperTrend；
- 标准 Aroon/AroonOsc；
- 常见 TSI、CMO、SMI、RVI 定义。

### 13.3 真实行情验证

应覆盖：

- 停牌或无成交量区间；
- 跳空和极端涨跌；
- 合约换月或价格尺度变化；
- 长时间平盘；
- 缺失 K 线；
- 交易时段边界；
- 重复价格和零成交量。

重点观察：

- warm-up 结束后 NaN 是否继续扩散；
- Inf 是否污染累计指标；
- 信号是否因 NaN 被静默转成 False；
- 通道信号是否提前或滞后一周期；
- 参数展开是否生成非法周期组合；
- 同一基础指标在三类复合注册表中的尺度和有效区是否符合预期。

---

## 十四、最终审计判断

### 结构评价

脚本已经具备可扩展的因子池框架，基础指标、信号工具和注册参数之间的分层关系明确，四个注册表的输出接口也保持稳定。

### 数值评价

常见零分母问题已有多处修复，NaN 处理比原始版本更谨慎。但当前仍不能认为所有指标已经具备一致的数值边界语义，特别是累计量价指标、滚动统计工具和多层复合指标。

### 运行安全评价

静态检查未发现输入 DataFrame 被写回或新增 `c` 列的副作用。模块导入层没有发现原始版本中的日志句柄和 Pandas 全局设置副作用。

### 后续优先级

建议按以下顺序处理或验证：

1. 先验证并修正 `SuperTrend` 初始化；
2. 明确并修正 `rolling_func` 的 `min_periods` 语义；
3. 处理 VPT/PVI/NVI 的零价格和非有限值；
4. 统一计算复合指标的 warm-up；
5. 决定 STOCH 是保持当前 EMA 版本，还是改为标准/TA-Lib 版本，并同步注释；
6. 完善 `channel_me`、`MFI` 和输入数组边界校验；
7. 最后进行 TA-Lib、Pandas 和真实行情逐点对照。

**综合结论：当前脚本可以作为继续回测和验证的基础版本，但在 SuperTrend、滚动统计边界和累计量价指标完成专项验证前，不建议直接把所有输出视为已经统一可靠的生产级指标结果。**

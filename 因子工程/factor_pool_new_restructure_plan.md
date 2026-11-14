# factor_pool_new.py 四层架构改写计划

- **目标文件**：`D:\IB_CTA_SYS\因子工程\factor_pool_new.py`
- **原始文件**：`D:\IB_CTA_SYS\因子工程\factor_pool.py`
- **计划文档**：`D:\IB_CTA_SYS\因子工程\factor_pool_new_restructure_plan.md`
- **当前状态**：已补充函数命名规则并完成执行；验证通过
- **计划依据**：当前 `factor_pool_new.py` 的完整结构、既有注册表和用户提出的数据层/因子层/工具层/信号模式层思路

> 用户已确认继续执行。本计划只授权修改 `factor_pool_new.py`，不修改 `factor_pool.py`、`run_yz.py` 或原参数配置。

---

## 一、改写目标

将当前单文件因子池按四层重新整理：

1. **数据层**：统一读取 `open/high/low/close/volume` 等原始数据。
2. **因子层**：将原始数据转换为单列或多列因子，支持传入因子列和直接传入因子数组。
3. **工具层**：对因子进行进一步加工，统一承载：
   - 直接使用 `yz`；
   - `signal_func_style_2madiff`；
   - `signal_func_style_hist`；
   - `signal_func_style_stdma`；
   - rolling、移位、穿越和填充工具。
4. **信号模式层**：统一承载：
   - `channel_up_dn` 双通道多模式；
   - `one_line_to_signal` 单线阈值模式；
   - 最终 `signal_con` 和输出字典。

本次优先在同一个 `factor_pool_new.py` 内完成分层，不拆分新模块，以降低外部导入和注册表调用风险。

---

## 二、必须保持的兼容约束

以下内容默认冻结，不在本次重构中改变：

### 2.1 文件约束

- 只修改 `D:\IB_CTA_SYS\因子工程\factor_pool_new.py`。
- 不修改 `factor_pool.py`。
- 不修改 `run_yz.py`。
- 不修改原有注册参数配置。
- 不删除当前仍可被外部导入的基础指标函数。

### 2.2 注册表约束

必须保留四个注册表：

```python
right_long
right_2ma_diff_long
right_hist_long
right_higher_long
```

必须保留：

- `right_long`、`right_2ma_diff_long`、`right_hist_long` 的既有注册键；
- `right_higher_long` 的参数配置，但其注册键直接采用新规范主函数名；
- 参数配置字典；
- 参数键名称和顺序语义；
- 既有注册函数的位置参数签名。

前三个注册表继续保留旧键和旧函数名兼容别名；`right_higher_long` 直接收集 `right_*_stdma_long` 主函数名，并删除对应旧名映射。

当前注册数量基线：

| 注册表 | 当前数量 |
|---|---:|
| `right_long` | 19 |
| `right_2ma_diff_long` | 19 |
| `right_hist_long` | 19 |
| `right_higher_long` | 11 |
| **合计** | **68** |

### 2.3 输出键约束

通道类函数继续返回：

```python
{
    "price^signal_bool": signal_con,
    "signal1^up": up,
    "signal1^dn": dn,
    "signal1^yz": yz,
}
```

单线 higher 类函数继续返回：

```python
{
    "price^signal_bool": signal_con,
    "signal1^yz": yz,
    "signal1^c": one_line,
}
```

### 2.4 既有行为约束

- `BB`、`BB2`、`BB3` 当前通道分支的特殊返回顺序保留。
- `channel_up_dn` 当前上下轨右移一周期的行为保留，避免改变信号时序。
- NaN 预热区不强制填零。
- 输入 `market_df` 不允许被函数写回或新增列。
- higher 函数中的 `c`/`one_line` 必须是局部数组，不写入 DataFrame。

---

## 2.5 函数命名规则（本次新增约束）

注册函数主定义统一按以下顺序命名：

```text
{right_or_left}_{factor_name}_{tool_name}_{long_or_short}
```

### 命名组成

1. **方向/通道侧**：`right` 或 `left`
   - 默认使用 `right`；
   - `right` 对应双通道 `side="right"`；
   - `left` 对应双通道 `side="left"`；
   - 当前代码只实现 long，未来如增加 `other` side，应继续归入 left 侧模式或按新增 side 明确扩展，不在本次实现 short/other。

2. **因子指标名称**：使用因子本身的规范名称，例如：
   - `MA`
   - `MOM`
   - `MACD`
   - `RSI`
   - `CCI`
   - `STOCH_K`
   - `STOCH_J`
   - `SMI_K`
   - `RVI_J`
   - `STOCHRSI_J`

3. **工具层名称**：仅当因子经过工具层变换时加入：
   - `2madiff`
   - `hist`
   - `stdma`
   - 后续新增工具按同一位置扩展。

   直接使用 `yz`、不经过额外工具变换的函数省略 `tool_name`，例如：

   ```text
   right_RSI_long
   right_CCI_long
   ```

4. **方向**：当前只使用 `long`；`short` 暂不实现。

### 命名示例

```text
right_RSI_long
right_RSI_2madiff_long
right_RSI_hist_long
right_MACD_stdma_long
left_CCI_hist_long
right_STOCH_K_2madiff_long
right_RVI_J_stdma_long
```

### 旧名称兼容策略

由于 `run_yz.py` 当前使用信号名拆分后通过 `getattr(pool_module, func_name)` 查找函数，本次不直接删除旧名称：

- 新规范名称作为函数主定义；
- `right_long`、`right_2ma_diff_long`、`right_hist_long` 的旧名称保留为兼容别名；
- 三个旧注册表的键和参数配置保持不变，避免旧信号 ID 失效；
- `right_higher_long` 直接收集新规范键，例如 `right_STOCHRSI_J_stdma_long`，不再保留 higher 旧名映射；
- 后续如要统一升级全部信号 ID，再单独设计注册表迁移。

---

## 三、当前脚本与目标层次映射

### 3.1 当前基础指标区域：约 14-718 行

当前包含：

- `MA`
- `EMA_MA_diff`
- `MOM`
- `EMA_SLOPE`
- `ATR`
- `MASS`
- `BBANDS`
- `KChannels`
- `ADX`
- `TSI`
- `RSI`
- `TRIX`
- `CCI`
- `AROONOSC`
- `CMO`
- `AROON`
- `MACD`
- `SMACD`
- `SMACD_2`
- `STOCH`
- `SMI`
- `Relative_Vigor_Index`
- `SuperTrend`
- `RMS`
- `Skew`
- `Convexity`
- `OBV`
- `VPT`
- `AD`
- `PVI`
- `NVI`
- `MFI`
- `VWAP`

目标归属：**因子层**。

### 3.2 当前工具区域：约 725-1170 行

当前包含：

- `expand_params`
- `generate_signal_ids`
- `is_true_signal`
- `is_false_signal`
- `shift_numpy`
- `ffill_numpy`
- `rolling_func`
- `_rolling_pct_rank`
- `_realized_vol`
- `crossover`
- `crossunder`

目标归属：

- `expand_params`、`generate_signal_ids`：参数/注册工具子层；
- 其余函数：**工具层**。

### 3.3 当前通道区域：约 1175-1256 行

当前包含：

- `channel_to_signal_np`
- `channel_up_dn`
- `channel_me`

目标归属：**信号模式层**。

### 3.4 当前复合样式函数：约 1435-1447 行

当前包含：

- `signal_func_style_2madiff`
- `signal_func_style_hist`
- `signal_func_style_stdma`

目标归属：**工具层**。

### 3.5 当前注册函数区域

- `right_long`：约 1258-1431 行
- `right_2ma_diff_long`：约 1450-1652 行
- `right_hist_long`：约 1655-1857 行
- `right_higher_long`：约 1860-2000 行

目标归属：**信号模式层的注册适配层**。

---

## 四、第一层：数据层改写方案

### 4.1 数据层职责

数据层只负责：

- 从 `market_df` 读取行情列；
- 统一转换成一维 NumPy 数组；
- 校验列存在性和长度；
- 为因子层提供稳定的输入。

数据层不负责：

- 计算指标；
- 计算通道；
- 产生交易信号；
- 修改 DataFrame。

### 4.2 计划新增的内部辅助函数

建议在基础指标前增加以下私有辅助函数：

```python
_get_market_array(market_df, column)
_get_ohlcv(market_df, required_columns)
_validate_market_columns(market_df, required_columns)
_normalize_numeric_array(value, name, expected_length=None)
_validate_same_length(name_to_array)
```

最终名称可以在实施时微调，但职责不变。

### 4.3 单列数据

支持：

- `market_df["close"]`；
- 单列因子名；
- `pd.Series`；
- 一维 `np.ndarray`；
- list。

统一输出：

```python
np.ndarray
shape == (n,)
dtype == float64
```

### 4.4 多列数据

支持：

- `open/high/low/close/volume` 多列读取；
- 列名列表；
- `DataFrame`；
- 二维 NumPy 数组。

统一输出：

```python
np.ndarray
shape == (n, m)
```

基础 TA-Lib 指标不直接接受任意二维因子矩阵；多列数据只在需要多个明确输入列的指标中使用，例如：

- `ATR`：high、low、close；
- `ADX`：high、low、close；
- `CCI`：high、low、close；
- `STOCH`：high、low、close；
- `RVI`：open、high、low、close；
- 成交量指标：相应 OHLCV 列。

### 4.5 Inf 和 NaN 策略

计划默认：

- 不删除时间序列行；
- 保持数组长度；
- 原始 `Inf` 在数据层转换为 `NaN`；
- 不使用 `np.nan_to_num(..., nan=0)`；
- TA-Lib 预热 NaN 保留；
- 由信号层决定 NaN 最终如何转化为布尔信号。

该策略需要用户在计划审阅时确认。

### 4.6 注册函数迁移方式

当前注册函数中重复出现的：

```python
market_df['open'].values
market_df['high'].values
market_df['low'].values
market_df['close'].values
market_df['volume'].values
```

统一改为数据层入口，但不改变注册函数本身的外部签名。

---

## 五、第二层：因子层改写方案

### 5.1 因子层职责

因子层负责把数据层输入转换为因子序列：

```text
原始 OHLCV -> 基础指标 -> yz / yz0 / 多输出因子
```

因子层不负责：

- 选择 BB/KC/QT/MM 通道；
- 计算 `signal_con`；
- 乘入 higher 的 F3 阈值；
- 修改 DataFrame。

### 5.2 因子来源类型

因子层需要明确区分三类来源：

1. **原始数据因子**
   - close -> MA、MOM、RSI、TRIX 等；
   - OHLC -> CCI、STOCH、SMI 等；
   - OHLCV -> MFI、VWAP、AD 等。

2. **单列传入因子**
   - `market_df["signal_line"]`；
   - `market_df["yz"]`；
   - 一维 ndarray/Series。

3. **多列传入因子**
   - 多列 OHLCV；
   - 多列已经计算的中间因子；
   - 仅在调用方明确要求时使用，不让所有指标隐式支持任意二维输入。

### 5.3 建议新增因子解析函数

```python
_get_factor_array(market_df=None, factor=None, factor_column=None)
_get_factor_matrix(market_df=None, factors=None, factor_columns=None)
```

解析规则：

- 传入字符串时从 DataFrame 读取列；
- 传入 Series/ndarray/list 时直接标准化；
- 传入单列 DataFrame 时转一维；
- 传入多列 DataFrame 或二维数组时保留二维；
- 长度不匹配立即抛出 `ValueError`；
- 不进行前向填充或删除 NaN。

### 5.4 基础指标函数整理原则

保留现有函数名和公开参数，统一增加以下内部约束：

- 输入数组转一维 float64；
- 多输入指标先校验长度一致；
- 输出数组长度等于输入长度；
- 多输出指标逐一校验长度；
- 零分母和无效窗口保持 NaN；
- 不把因子计算和信号判断混在基础指标函数中。

### 5.5 基础指标分类

#### 价格和均线因子

- `MA`
- `EMA_MA_diff`
- `MOM`
- `EMA_SLOPE`
- `ATR`
- `MASS`
- `BBANDS`
- `KChannels`
- `SuperTrend`

#### 趋势和方向因子

- `ADX`
- `AROON`
- `AROONOSC`
- `MACD`
- `SMACD`
- `SMACD_2`

#### 动量和振荡器因子

- `TSI`
- `RSI`
- `TRIX`
- `CCI`
- `CMO`
- `STOCH`
- `SMI`
- `Relative_Vigor_Index`
- `STOCHRSI` 的 TA-Lib 调用包装路径

#### 波动和分布因子

- `RMS`
- `Skew`
- `Convexity`
- `_realized_vol`

#### 成交量和资金流因子

- `OBV`
- `VPT`
- `AD`
- `PVI`
- `NVI`
- `MFI`
- `VWAP`

---

## 六、第三层：工具层改写方案

工具层按照“因子输入 -> 中间序列”的方式组织。

### 6.1 直接使用模式

最简单的工具模式是：

```python
yz = yz0
```

对应 `right_long` 中基础因子直接进入信号模式的路径。

### 6.2 两均线差模式

统一使用：

```python
yz = signal_func_style_2madiff(yz0, M1, M2)
```

对应 `right_2ma_diff_long`。

计划保持现有主要调用：

```python
yz = signal_func_style_2madiff(yz0, int(N1 * 0.5), N1)
```

需要补充：

- `M1/M2` 必须为正整数；
- 输入输出长度保持一致；
- 不在工具层填充预热 NaN；
- 是否允许 `M1 >= M2` 作为参数约束，单独记录并验证。

### 6.3 Histogram 模式

统一使用：

```python
yz = signal_func_style_hist(yz0, M1, M2, M3=10)
```

对应 `right_hist_long`。

计划保持：

```python
yz = signal_func_style_hist(yz0, int(N1 * 0.5), N1)
```

需要记录多层平滑导致的 warm-up 延长。

### 6.4 stdma 模式

当前脚本已有：

```python
signal_func_style_stdma(yz0, M1, M2)
```

本次统一命名为：

```python
signal_func_style_stdma(yz, N1, N2)
```

计划定义：

- `N2`：`STDDEV` 窗口；
- `N1`：`STDDEV` 结果的 `SMA` 窗口；
- 函数只返回未乘 `F3` 的基础线；
- `F3` 由信号模式层的 `one_line_to_signal` 处理。

内部逻辑保持：

```python
yz_std = talib.STDDEV(yz, timeperiod=N2)
yz_std = talib.SMA(yz_std, timeperiod=N1)
return yz_std
```

所有 higher 调用点需要统一参数顺序，避免当前部分代码中 `N2,N1` 和用户要求的 `N1,N2` 混用。

### 6.5 滚动工具

保留：

- `rolling_func`
- `_rolling_pct_rank`
- `_realized_vol`
- `shift_numpy`
- `ffill_numpy`
- `crossover`
- `crossunder`

计划同时修正：

1. `rolling_func` 的 quantile 调用必须传递顶层关键字；
2. 不再使用错误的：
   ```python
   kwargs={"quantile_num": f2}
   ```
3. 统一采用：
   ```python
   rolling_func(yz, n1, "quantile", nan_safe=True, q=f2)
   ```
   或在工具层正式定义 `quantile_num` 别名；
4. 对 `min_periods`、窗口大小和全 NaN 窗口做一致处理；
5. 不在工具层无条件将 NaN 转为 0。

本计划暂定使用 `q=f2`，因为当前 `rolling_func` 的实现读取的是 `kwargs.get("q", 0.5)`。是否额外兼容 `quantile_num` 作为别名，列入待确认项。

---

## 七、第四层：信号模式层改写方案

## 7.1 双通道模式：`channel_up_dn`

保留当前入口：

```python
channel_up_dn(
    yz,
    T1="",
    M1=30,
    M2=2.2,
    direction="long",
    side="right"
)
```

保留通道类型：

- `BB`
- `BB2`
- `BB3`
- `KC`
- `QT`
- `MM`

统一流程：

```text
yz
 -> 根据 T1 计算 up/dn
 -> shift_numpy(up/dn)
 -> channel_to_signal_np(yz, up, dn, direction, side)
 -> signal, up, dn
```

必须保持：

- BB 分支现有特殊返回顺序；
- `right` 水平比较模式；
- `left` 穿越模式；
- long/short 方向判断；
- 上下轨右移一周期的既有行为。

### 7.2 单线模式：`one_line_to_signal`

计划新增为信号模式层统一入口：

```python
one_line_to_signal(yz, *para, line_style="stdma")
```

统一返回：

```python
signal_con, one_line
```

### 7.3 `stdma` 模式

计划采用：

```python
N1, N2, F3 = para
one_line0 = signal_func_style_stdma(yz, N1, N2)
one_line = F3 * one_line0
signal_con = yz > one_line
```

注意：

- `signal_func_style_stdma` 不再接收 F3；
- F3 只在 `one_line_to_signal` 中使用；
- `signal1^c` 对应返回的 `one_line`；
- NaN 比较结果保持当前 NumPy 行为，最终是否转换为 False 需与现有输出约束一致。

### 7.4 `sma` 模式

用户给出的基础逻辑是：

```python
N1 = para[0]
one_line = MA(yz, N1)
signal_con = yz > one_line
```

同时用户要求 `macd_higher_long` 使用预计算 `signal_line`。为了兼容两种使用方式，计划设计为：

#### 方式 A：传入周期

```python
one_line_to_signal(yz, N1, line_style="sma")
```

内部计算：

```python
one_line = MA(yz, N1)
```

#### 方式 B：传入预计算线

```python
one_line_to_signal(yz, signal_line, line_style="sma")
```

当 `para[0]` 是与 `yz` 等长的一维数组/Series 时，直接把它作为 `one_line`，不再重复计算 SMA。

这样可以支持用户示例的 MACD 逻辑：

```python
yz, signal_line, histogram = MACD(close, N1, N2, 9)
signal_con, one_line = one_line_to_signal(
    yz,
    signal_line,
    line_style="sma"
)
```

该“标量表示 SMA 周期、数组表示预计算 SMA 线”的双语义需要在实施前确认。如果不接受双语义，则改为新增 `line_style="precomputed"`，但这会增加模式类型，不作为默认方案。

### 7.5 `rank_pct` 模式

计划采用：

```python
n1, f2 = para
one_line = rolling_func(
    yz,
    n1,
    "rank_pct",
    nan_safe=True
)
signal_con = one_line > f2
```

此模式的比较对象是滚动百分位排名，而不是 `yz` 原始值。

### 7.6 `quantile` 模式

计划采用：

```python
n1, f2 = para
one_line = rolling_func(
    yz,
    n1,
    "quantile",
    nan_safe=True,
    q=f2
)
signal_con = yz > one_line
```

需要修复用户示例中的无效写法：

```python
kwargs={"quantile_num": f2}
```

当前计划不把 `kwargs` 作为嵌套参数传入。

### 7.7 非法模式

当前用户示例中的：

```python
raise ' line_style must be stdma or sma'
```

不是合法的 Python 异常抛出方式。计划改为：

```python
raise ValueError(
    "line_style must be one of: stdma, sma, rank_pct, quantile"
)
```

---

## 八、四类注册函数迁移方案

## 8.1 `right_long`

模式：

```text
数据层 -> 因子层生成 yz -> channel_up_dn -> 输出
```

覆盖当前 19 个注册函数：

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

每个函数最终只保留四步：

1. 读取数据；
2. 生成 `yz`；
3. 调用 `channel_up_dn`；
4. 组装既有输出字典。

## 8.2 `right_2ma_diff_long`

模式：

```text
数据层 -> 因子层生成 yz0 -> signal_func_style_2madiff -> channel_up_dn -> 输出
```

保持当前 `M1=int(N1*0.5)`、`M2=N1` 的参数关系，除非基线验证发现已有参数语义错误。

## 8.3 `right_hist_long`

模式：

```text
数据层 -> 因子层生成 yz0 -> signal_func_style_hist -> channel_up_dn -> 输出
```

保持：

- 默认 `M3=10`；
- STOCH J 的特殊 `N3=max(5,N3)` 行为；
- SMI/RVI/STOCH/STOCHRSI 的 K/J 分支区别。

## 8.4 `right_higher_long`

模式：

```text
数据层 -> 因子层生成 yz0 -> 工具层必要变换 -> one_line_to_signal -> 输出
```

计划把当前重复代码：

```python
yz_std = signal_func_style_stdma(...)
c = F3 * yz_std
signal_con = yz > c
```

统一替换为：

```python
signal_con, one_line = one_line_to_signal(
    yz,
    N1,
    N2,
    F3,
    line_style="stdma"
)
```

RSI 和 STOCH K 的中心化逻辑必须保留：

```python
yz_centered = yz0 - 50.0
signal_con, one_line = one_line_to_signal(
    yz_centered,
    N1,
    N2,
    F3,
    line_style="stdma"
)
```

但输出仍按当前约束返回原始 `yz0`：

```python
{
    "price^signal_bool": signal_con,
    "signal1^yz": yz0,
    "signal1^c": one_line,
}
```

### `macd_higher_long` 的计划语义

用户要求使用：

```python
yz, signal_line, histogram = MACD(...)
signal_con, one_line = one_line_to_signal(
    yz,
    signal_line,
    line_style="sma"
)
```

计划采用“数组参数表示预计算线”的 SMA 模式：

- `yz`：MACD 主线；
- `signal_line`：预计算的一条线；
- `one_line_to_signal` 直接使用 `signal_line`；
- `F3` 不参与该 SMA 预计算线比较，是否保留缩放由审阅确认；
- `signal1^c` 返回实际比较的 `one_line`。

由于现有注册配置仍包含 `N1/N2/F3`，必须在执行前确认：

1. `N1/N2` 继续同时用于 MACD 快慢周期；
2. `F3` 在 `sma` 预计算线模式下忽略，还是继续乘到 `signal_line`；
3. 是否允许 `F3` 只对 `stdma` 生效。

本计划默认：**`F3` 只对 stdma 模式生效，macd_higher_long 的预计算 signal_line 不乘 F3**。若用户不同意，实施前调整。

---

## 九、需要特别处理的现有问题

### 9.1 `signal_func_style_stdma` 参数顺序

当前文件已有三参数形式，但调用方需要统一为：

```python
signal_func_style_stdma(yz, N1, N2)
```

计划约定：

- N1 = 最后 SMA 平滑窗口；
- N2 = STDDEV 窗口。

所有 higher 调用必须检查，不能出现同一文件中 `N1,N2` 和 `N2,N1` 混用。

### 9.2 `one_line_to_signal` 当前不存在或未统一

本次将其作为信号模式层新增的公共内部函数。所有 higher 函数统一调用，不再各自重复计算阈值线。

### 9.3 quantile 参数传递

当前 `rolling_func` 的实现使用 `q`：

```python
q = kwargs.get("q", 0.5)
```

因此计划优先使用：

```python
q=f2
```

不使用嵌套：

```python
kwargs={"quantile_num": f2}
```

是否增加 `quantile_num` 别名，列为待审阅项。

### 9.4 非法异常对象

所有模式分派失败统一使用 `ValueError`，不允许 `raise "string"`。

### 9.5 输出尺度

RSI/STOCH K higher：

- 比较输入使用中心化序列；
- `signal1^yz` 继续返回原始指标；
- `signal1^c` 返回中心化空间阈值线。

这一点不能为了统一代码而误改。

### 9.6 DataFrame 副作用

重构后继续保证：

- 不写入 `market_df['c']`；
- 不写入 `market_df['one_line']`；
- 不新增任何中间列；
- 所有中间结果均为局部数组。

---

## 十、实施顺序

### 阶段 0：建立基线

1. 保存四个注册表键集合；
2. 保存所有注册函数签名；
3. 保存所有注册配置；
4. 用确定性 OHLCV 数据运行所有注册函数第一组参数；
5. 保存各输出数组、NaN 位置、布尔信号和输入 DataFrame 快照。

### 阶段 1：整理数据层

1. 新增数据读取和数组标准化辅助函数；
2. 替换注册函数中的重复列读取；
3. 验证输入 DataFrame 未改变；
4. 验证输出长度不变。

### 阶段 2：整理因子层

1. 统一基础指标输入；
2. 统一单列/多列因子解析；
3. 保留所有基础指标名称和返回结构；
4. 验证 CCI、ATR、ADX、STOCH、MOM 等关键指标调用。

### 阶段 3：整理工具层

1. 统一 `signal_func_style_2madiff`；
2. 统一 `signal_func_style_hist`；
3. 统一 `signal_func_style_stdma(yz,N1,N2)`；
4. 修正 rolling quantile 参数；
5. 检查 rolling、shift、cross 的长度和 NaN 语义。

### 阶段 4：建立信号模式层

1. 保留并整理 `channel_to_signal_np`；
2. 保留并整理 `channel_up_dn`；
3. 新增 `one_line_to_signal`；
4. 实现 `stdma/sma/rank_pct/quantile` 四种分派；
5. 统一异常类型和输出格式。

### 阶段 5：按新规范重命名并迁移四个注册表

1. 为四类注册函数生成新的主定义名称：
   - 直接通道函数：`right_{FACTOR}_long`；
   - 两均线差函数：`right_{FACTOR}_2madiff_long`；
   - Histogram 函数：`right_{FACTOR}_hist_long`；
   - higher 阈值函数：`right_{FACTOR}_stdma_long`；
2. 当前没有 left 注册函数，不新增 short 函数；
3. 为前三个注册表的旧函数名创建兼容别名；
4. `right_higher_long` 直接使用新规范键并删除 higher 旧名映射，前三个注册表继续保留旧键以兼容 `getattr`。

依次迁移：

1. `right_long`；
2. `right_2ma_diff_long`；
3. `right_hist_long`；
4. `right_higher_long`。

每迁移一组立即进行注册键、签名、输出键和数值回归检查。

### 阶段 6：专项处理 `macd_higher_long`

1. 取出 `MACD` 的 `yz` 和 `signal_line`；
2. 通过 SMA 预计算线模式调用 `one_line_to_signal`；
3. 依据用户确认决定 F3 是否生效；
4. 验证输出键和信号时序。

### 阶段 7：全量验证和审计更新

1. 编译检查；
2. 导入检查；
3. 注册表结构检查；
4. 所有注册函数烟测；
5. 输入无副作用检查；
6. NaN/Inf 边界检查；
7. 更新审计文档；
8. 检查原始文件和 `run_yz.py` 未修改。

---

## 十一、验证标准

### 11.1 结构验证

重构后必须满足：

```python
set(new_right_long) == set(old_right_long)
set(new_right_2ma_diff_long) == set(old_right_2ma_diff_long)
set(new_right_hist_long) == set(old_right_hist_long)
set(new_right_higher_long) == set(old_right_higher_long)
```

并且：

- 68 个注册键全部存在；
- 注册函数名称不变；
- 参数配置不变；
- 输出键不变。

### 11.2 数组验证

所有函数验证：

```python
len(output) == len(input)
```

多输出函数验证每个输出：

```python
len(output_i) == len(input)
```

### 11.3 数值验证

- 通道类函数：比较 up、dn、yz、signal_bool；
- two-ma-diff：比较 `yz` 和最终通道；
- hist：比较 `yz` 和最终通道；
- higher：除 `macd_higher_long` 的预期行为变化外，其他函数与基线比较；
- RSI/STOCH K：单独比较中心化前后的信号语义；
- `one_line_to_signal`：分别验证四种 line_style。

### 11.4 单线模式专项样例

#### stdma

```python
signal_con, one_line = one_line_to_signal(
    yz,
    N1,
    N2,
    F3,
    line_style="stdma"
)
```

验证：

```python
one_line == F3 * signal_func_style_stdma(yz, N1, N2)
```

#### sma 周期

```python
signal_con, one_line = one_line_to_signal(
    yz,
    N1,
    line_style="sma"
)
```

#### sma 预计算线

```python
signal_con, one_line = one_line_to_signal(
    yz,
    signal_line,
    line_style="sma"
)
```

验证 `one_line` 与输入 `signal_line` 等长且数值一致。

#### rank_pct

验证阈值 `f2` 改变时，signal_bool 确实改变。

#### quantile

验证 `q=f2` 生效，不能始终退回默认 0.5。

### 11.5 副作用验证

重构前后调用：

```python
original = market_df.copy(deep=True)
result = factor_func(market_df, ...)
assert market_df.equals(original)
```

同时检查：

- 不生成 `c` 列；
- 不生成 `one_line` 列；
- 不改变索引；
- 连续调用之间没有状态污染。

---

## 十二、计划执行前需要用户确认的事项

请重点审阅以下 6 项。若没有特别说明，执行时将按“默认方案”处理。

### A. `signal_func_style_stdma` 参数语义

默认方案：

```python
signal_func_style_stdma(yz, N1, N2)
```

- N1 = STDDEV 结果的 SMA 窗口；
- N2 = STDDEV 窗口。

### B. `one_line_to_signal` 的 sma 模式

默认方案同时支持：

```python
one_line_to_signal(yz, N1, line_style="sma")
```

和：

```python
one_line_to_signal(yz, signal_line, line_style="sma")
```

- 标量表示 SMA 周期；
- 等长数组表示已经计算好的 one_line。

### C. `macd_higher_long` 的 F3

默认方案：

- `yz` 使用 MACD 主线；
- `signal_line` 作为预计算 one_line；
- `line_style="sma"`；
- F3 仅对 stdma 模式生效，在该函数的 SMA 预计算线模式中不参与。

### D. quantile 参数名

默认方案：

```python
rolling_func(yz, n1, "quantile", nan_safe=True, q=f2)
```

不兼容错误的嵌套形式：

```python
kwargs={"quantile_num": f2}
```

如果需要兼容 `quantile_num`，实施时增加显式别名。

### E. Inf 处理

默认方案：

- 数据层将 Inf 转换为 NaN；
- 保留序列长度；
- 不填充为 0。

### F. 是否新增私有辅助函数

默认方案允许在同一个 `factor_pool_new.py` 中新增：

- `_get_market_array`
- `_get_ohlcv`
- `_get_factor_array`
- `_get_factor_matrix`
- `_normalize_numeric_array`
- `_validate_same_length`

不新增独立 Python 文件。

---

## 十三、执行边界

用户已经确认开始执行，本阶段边界为：

- 只修改 `factor_pool_new.py`；
- 继续不修改 `factor_pool.py`；
- 继续不修改 `run_yz.py`；
- 不改变注册参数配置；
- 按新命名规则生成主函数名，并保留旧函数名兼容别名；
- 不创建 Git commit，除非用户另行要求。

如果执行过程中发现新命名与现有注册解析存在冲突，优先保留旧别名和输出兼容，不擅自修改外部配置。

---

## 十四、执行记录

本次已按补充命名规则执行：

- 新增数据层数组标准化、OHLCV 读取和单列因子解析辅助函数；
- 新增 `one_line_to_signal`，支持 `stdma`、`sma`、`rank_pct`、`quantile`；
- `signal_func_style_stdma` 调用统一为 `signal_func_style_stdma(yz, N1, N2)`；
- 四组注册函数共 68 个主定义改为 `right_因子_工具_long` 规范；
- `right_long`、`right_2ma_diff_long`、`right_hist_long` 的旧函数名保留为兼容别名；
- `right_higher_long` 的 11 个注册键改为新规范名称，并删除对应旧名映射；
- 参数配置和输出键保持不变；
- higher 阈值逻辑统一接入 `one_line_to_signal`；
- `macd_higher_long` 使用预计算 `signal_line` 的 `sma` 模式，F3 不参与该模式；
- RSI、STOCH K 的中心化比较逻辑保留；
- `factor_pool.py`、`run_yz.py` 未作为本次修改目标。

验证结果：

- `py_compile` 通过；
- 四个注册表数量为 19/19/19/11；
- 68 个注册函数逐个烟测通过；
- 新规范主函数和旧兼容别名均可解析；
- 四种单线模式均可调用；
- 输入 DataFrame 调用前后保持一致。

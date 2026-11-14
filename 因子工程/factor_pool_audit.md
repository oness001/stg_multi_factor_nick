# `factor_pool.py` 结构与静态审计结果

> 审计对象：`D:\IB_CTA_SYS\因子工程\factor_pool.py`
>
> 原文件规模：2012 行；修复版本：2001 行
>
> 初始审计方式：完整源码阅读与静态检查。
>
> 修复状态：已按本文标注生成 `D:\IB_CTA_SYS\因子工程\factor_pool_new.py`；原 `factor_pool.py` 未修改。数值和接口验证结果见本文第九节。

## 一、整体定位

该文件不只是单纯的“因子池”，而是一个集成式因子定义模块，包含：

1. 基础技术指标实现；
2. 参数组合展开与信号 ID 生成；
3. NumPy/Pandas 信号计算工具；
4. 通道构造与通道信号判断；
5. 多组参数配置字典；
6. 大量具体因子函数。

整体计算链路大致为：

```text
行情 DataFrame
    ↓
基础价格/成交量指标
    ↓
指标二次变换（双均线差、hist、标准差阈值等）
    ↓
通道或阈值判断
    ↓
price^signal_bool + 中间结果
```

## 二、代码结构

### 1. 基础指标层：约第 34–769 行

#### 1.1 价格类指标

主要包括：

- `MA`：SMA、EMA、WMA 封装；
- `EMA_MA_diff`：EMA 与 SMA 的差值；
- `MOM`：动量；
- `EMA_SLOPE`：EMA 及其一阶斜率；
- `ATR`：平均真实波动范围；
- `MASS`：梅斯线；
- `BBANDS`：布林带；
- `KChannels`：凯尔特通道；
- `ADX`：平均趋向指标；
- `TSI`：真正强弱指标；
- `RSI`：相对强弱指标；
- `TRIX`：三重指数平均线指标；
- `CCI`：商品通道指数；
- `AROONOSC`、`AROON`：阿隆振荡器和阿隆指标；
- `CMO`：钱德动量摆动指标；
- `MACD`：EMA 版本 MACD；
- `SMACD`、`SMACD_2`：SMA 版本 MACD 及其变体；
- `STOCH`：随机振荡器；
- `SMI`：随机动量指标；
- `Relative_Vigor_Index`：相对活力指数；
- `SuperTrend`：超级趋势；
- `RMS`：基于价格差分的均方根波动；
- `Skew`：基于价格差分的偏度；
- `Convexity`：波动率凸性。

其中部分函数直接调用 TA-Lib，部分函数使用 NumPy 或 Pandas 手动实现。

#### 1.2 成交量类指标

主要包括：

- `OBV`：能量潮；
- `VPT`：价量趋势；
- `AD`：累积/派发线；
- `PVI`：正成交量指标；
- `NVI`：负成交量指标；
- `MFI`：资金流量指标；
- `VWAP`：滚动成交量加权平均价。

### 2. 参数与信号工具层：约第 771–910 行

主要包括：

- `expand_params`：按配置生成全部参数组合；
- `generate_signal_ids`：生成带参数的信号 ID；
- `is_true_signal`、`is_false_signal`：常真/常假信号；
- `_rolling_pct_rank`：滚动历史百分位；
- `_realized_vol`：滚动对数收益波动率；
- `shift_numpy`：NumPy 数组移位；
- `ffill_numpy`：NumPy 前向填充；
- `crossover`：向上穿越判断；
- `crossunder`：向下穿越判断。

### 3. 通道信号层：约第 911–979 行

#### 3.1 `channel_to_signal_np`

负责将指标值转换成布尔信号：

- `side="right"`：水平位置比较；
- 其他 side：使用 `crossover` 和 `crossunder` 做穿越判断；
- `direction="long"`：上穿上轨为多、跌破下轨为非多；
- `direction="short"`：跌破下轨为反向信号、上穿上轨为退出信号；
- 计算完成后前向填充，并将前缀 NaN 转成 `False`。

#### 3.2 `channel_up_dn`

支持以下通道：

- `BB`：布林带变体；
- `BB2`：中轨/上轨/下轨的另一种返回组合；
- `BB3`：标准上轨/中轨/下轨组合；
- `KC`：基于 ATR 的凯尔特通道变体；
- `QT`：滚动分位数通道；
- `MM`：滚动最高/最低通道。

通道计算完成后统一向后移一根，再交由信号层判断。

#### 3.3 `channel_me`

目前支持：

- `MA`：SMA 中线；
- `QT`：滚动分位数中线。

### 4. 因子注册与实现层：约第 980–1718 行

#### 4.1 `right_long`

指标直接与通道比较，包含：

- MA；
- EMA-SMA 差；
- MACD 线；
- MACD 柱；
- MOM；
- TSI；
- RSI；
- TRIX；
- CCI；
- AROONOSC；
- EMA 斜率；
- SMI K/J；
- STOCH K/J；
- RVI K/J；
- STOCHRSI K/J。

#### 4.2 `right_2ma_diff_long`

先对基础指标做双均线差，再进行通道比较。基础指标包括：

- MA；
- MOM；
- EMA-SMA 差；
- MACD 线/柱；
- TRIX；
- CCI；
- TSI；
- RSI；
- AROONOSC；
- EMA 斜率；
- SMI；
- STOCH；
- RVI；
- STOCHRSI。

#### 4.3 `right_hist_long`

先计算类似 MACD 柱状的二次差分，再进行通道比较。主要覆盖：

- MA；
- MOM；
- EMA-SMA 差；
- MACD 线/柱；
- TRIX；
- CCI；
- TSI；
- RSI；
- AROONOSC；
- EMA 斜率；
- SMI；
- STOCH；
- RVI；
- STOCHRSI。

#### 4.4 `right_higher_long`

将指标与其滚动标准差阈值进行比较，包含：

- MACD 线；
- MACD 柱；
- EMA-SMA 差；
- TSI；
- RSI；
- AROONOSC；
- STOCH K/J；
- SMI J；
- RVI J；
- STOCHRSI J。

## 三、重点审计结果

### A. 高优先级问题

#### A.1 `OBV` 首值方向处理不准确【已修复】

位置：`factor_pool.py:641-643`

```python
direction = np.sign(np.diff(close, prepend=np.nan))
obv = np.cumsum(direction * volume)
```

`prepend=np.nan` 会使第一根方向值为 NaN。NumPy 的 `cumsum` 遇到 NaN 后通常会持续传播 NaN，导致整个 OBV 结果可能全部失效。

需要确认：

- 第一根是否应该视为 0 变化；
- 是否希望 OBV 从第一根开始有效；
- 下游是否允许整个因子为 NaN。

#### A.2 `BB` 通道返回顺序【按用户确认保留】

位置：`factor_pool.py:942-947`

当前代码：

```python
if T1 == "BB":
    up, dn, _ = talib.BBANDS(yz, M1, M2, M2)
elif T1 == "BB2":
    _, up, dn = talib.BBANDS(yz, M1, M2, M2)
elif T1 == "BB3":
    up, _, dn = talib.BBANDS(yz, M1, M2, M2)
```

TA-Lib `BBANDS` 的返回顺序是：

```text
upperband, middleband, lowerband
```

因此 `BB` 分支实际得到：

```text
up = upperband
dn = middleband
```

用户已确认该映射是有意设计。`factor_pool_new.py` 保持 `BB`、`BB2`、`BB3` 当前的不同返回顺序，本次不将其统一为标准上下轨。

#### A.3 `CCI` 包装函数的参数顺序与调用处不一致【已修复】

修复约定：所有 CCI 包装函数和调用统一使用 `high, low, close` 顺序。
位置：`factor_pool.py:275-287`、`1037-1041`

函数定义：

```python
def CCI(close, high, low, timeperiod=14):
    cci = talib.CCI(high, low, close, timeperiod=timeperiod)
```

调用处：

```python
yz = CCI(high, low, close, timeperiod=N1)
```

调用后实际传入的含义变成：

```text
close 参数 ← high
high 参数  ← low
low 参数   ← close
```

原文件存在包装函数签名与调用约定不一致。新版本已统一包装函数签名、直接调用和全部 CCI 因子调用，均使用 `high, low, close`。

#### A.4 预热区或无效区可能被填成 0，导致虚假信号【已修复】

位置：`factor_pool.py:741-748`、`766-769`

例如 `MFI` 和 `VWAP` 使用零初始化：

```python
mfi = np.zeros_like(close, dtype=np.float64)
vwap = np.zeros_like(close, dtype=np.float64)
```

新版本已将 MFI、VWAP 及相关手工比率指标的无效窗口改为 NaN；MFI 仅在有效窗口的正/负资金流均为零时返回中性值 50。

#### A.5 `right_higher_long` 会修改传入的 DataFrame【已修复】

位置：`factor_pool.py:1585-1718`

多处函数原先执行：

```python
market_df['c'] = ...
```

新版本已改为局部数组 `c`，仅通过 `signal1^c` 返回，不再写回输入 DataFrame。

这会造成以下副作用：

- 修改调用者持有的原始 DataFrame；
- 覆盖已有的 `c` 列；
- 同一个 DataFrame 被多个因子复用时产生状态污染；
- 并行或缓存计算时增加隐蔽的数据依赖。

如果 `c` 只是返回结果，建议不要写回输入 DataFrame，直接返回局部数组。

#### A.6 `Convexity` 的差分实现与注释定义不一致【已修复】

位置：`factor_pool.py:618-627`

注释定义的是：

```text
VAR(T) = (Price_S - Price_0)^2 / T
```

新版本已按要求统一使用 `talib.MOM` 计算跨周期价格变化：

```python
delta_n = talib.MOM(close, timeperiod=timeperiod)
```

`factor_pool_new.py` 已改为 `talib.MOM`，并对无效 RMS 分母保留 NaN，不再将无效 Convexity 默认为 0。

#### A.7 高阶阈值因子的比较基准可能不一致【已修复并标记】

例如 RSI：

```python
# AUDIT FIX: compare the centered oscillator to its centered volatility threshold.
yz_centered = yz0 - 50.0
yz_std = signal_func_style_stdma(yz_centered, N2, N1)
c = F3 * yz_std
signal_con = yz_centered > c
```

标准差是基于 `yz0 - 50` 计算的，但比较时使用原始 `yz0`，没有同步减去 50。

类似问题可能存在于：

- `rsi_higher_right_long`；
- `STOCH_k_higher_right_long`；
- 其他本身有自然中心值（例如 50）的振荡指标。

新版本已采用“指标偏离中心值 > 同一中心化序列的波动阈值”的定义，并保留原始指标作为 `signal1^yz` 输出。

## 四、中优先级问题

### B.1 自定义 ATR 的实现与注释不一致【已修复】

位置：`factor_pool.py:85-108`

原实现使用 EMA，新版本已直接使用 `talib.ATR` 的标准实现：

```python
atr = MA(tr, timeperiod, "EMA")
```

这不是 Wilder RMA。结果不一定错误，但与注释和标准 ATR 定义不一致，应确认是否为有意设计。

### B.2 ADX 存在零分母风险，且平滑方法与标准定义不同【已修复】

位置：`factor_pool.py:213-224`

当前代码：

```python
dx = 100 * (np.abs(plus_di - minus_di) / (plus_di + minus_di))
```

当 `plus_di + minus_di == 0` 时会产生 NaN 或无穷值。

新版本已使用 `talib.PLUS_DI`、`talib.MINUS_DI` 和 `talib.ADX`，保持原函数的三数组返回接口，并使用 TA-Lib 的标准预热和无效值处理。

### B.3 `STOCH` 的 RSV 分母可能为零【已修复】

位置：`factor_pool.py:441-447`

```python
rsv = 100 * (close - l_min) / (h_max - l_min)
```

如果窗口内最高价等于最低价，分母为 0，可能产生 NaN 或 Inf。需要明确平盘窗口的预期输出。

### B.4 `MA` 对未知类型静默回退到 SMA【已修复】

位置：`factor_pool.py:45-56`

当前逻辑：

```python
if MA_Type == 'SMA':
    ...
elif MA_Type == 'EMA':
    ...
elif MA_Type == 'WMA':
    ...
else:
    return talib.SMA(...)

raise ValueError(...)
```

因此：

- `raise ValueError` 永远执行不到；
- 拼错的均线类型不会报错；
- 配置错误会悄悄改变因子定义。

### B.5 `expand_params` 对配置格式的假设较强【已增加校验】

位置：`factor_pool.py:795-855`

潜在问题包括：

- 默认所有参数值都可以执行 `v[0]`；
- 默认参数名形如一个字母加数字，例如 `N1`、`F4`；
- 使用 `int(k[1:])` 排序，非此格式会直接异常；
- `B` 类型检查并不严格，最终使用 `df[bool_cols] == True` 强制转换；
- 引用参数的顺序依赖配置书写顺序，但没有显式检查引用目标是否已存在；
- `np.arange` 的浮点边界可能产生浮点精度问题；
- `N` 参数统一 round 后转 int，可能掩盖参数生成错误。

### B.6 `shift_numpy(n=0)` 行为异常【已修复】

位置：`factor_pool.py:882-883`

当前实现：

```python
return np.concatenate(([np.nan] * n, arr[:-n]))
```

当 `n == 0` 时，`arr[:-0]` 是空数组，因此返回的不是原数组，而是空数组。

如果调用方可能传入 0，应单独处理；如果不允许 0，应显式校验。

### B.7 通道配置错误时缺少显式异常【已增加校验】

位置：`factor_pool.py:914-966`

以下情况目前可能静默产生无效结果：

- `direction` 不是 long/short 或约定值；
- `side` 不是 right/left；
- `T1` 不是 BB、BB2、BB3、KC、QT、MM；
- 通道没有成功赋值；
- `up`、`dn` 包含大量 NaN。

建议至少在配置边界处做明确校验，避免配置拼写错误后生成全 False 信号。

## 五、模块级副作用与维护性问题

### C.1 导入模块时会清理全局 Loguru sink【已修复】

位置：`factor_pool.py:14-18`

```python
logger.remove()
logger.add(sys.stderr, level="INFO")
```

作为库模块被其他程序导入时，这会移除主程序已经配置的日志 sink，改变整个进程的日志行为。

### C.2 导入模块时会修改全局 Pandas 显示配置【已修复】

位置：`factor_pool.py:20-28`

这些 `pd.set_option` 会影响整个 Python 进程，而不仅仅是当前模块。因子库通常不应在导入时修改全局显示行为。

### C.3 导入时修改 `sys.path`【已修复】

位置：`factor_pool.py:30-32`

```python
PROJECT_ROOT = os.path.dirname(__file__)
sys.path.append(PROJECT_ROOT)
```

这会改变进程级模块搜索路径，而且当前文件中的 `PROJECT_ROOT` 是因子工程目录，不一定是整个项目根目录。若只是为了导入本目录模块，需要确认是否真的必要。

### C.4 存在疑似未使用的导入【已清理】

开头导入的以下模块在当前文件中看起来没有实际使用：

- `traceback`；
- `sliding_window_view`；
- `brisk`；
- `itertools`；
- `datetime`；
- `List`、`Tuple`、`Set`、`Any` 等部分类型名。

特别是 `brisk` 如果是非标准依赖，会导致仅仅导入因子池就失败，即使实际运行路径不使用它。

## 六、其他值得核对的实现细节

- `ATR`、`ADX`、`TSI`、`CMO`、`RMS` 等函数大量使用带首个 NaN 的差分序列，需要统一确认 TA-Lib 对 NaN 的传播行为。
- `AROON` 的返回值为 `aroon_down, aroon_up`，与常见直觉上的 up/down 返回顺序相反；虽然当前内部实现可能有意如此，但调用方需要确认。
- `STOCHRSI_k_right_long` 计算出了 `yz2`，但只使用 `yz`，属于无害但可清理的冗余变量。
- 多个因子函数重复读取 `open`、`high`、`low`、`close`，代码重复较多，后续维护时容易出现某个分支修正而其他分支遗漏的问题。
- 多个函数的参数名、注册表名称和实际含义不完全一致，例如部分名称含有 `right`，但没有通过函数参数传入 `T5/T6`，需要确认这是固定设计还是遗留命名。
- `right_higher_long` 中多个因子使用 `F3=0`，此时信号条件可能退化为 `yz > 0`，应确认是否有意将 0 作为基准参数。
- 部分注释将指标称为 RMA，但实现使用 SMA 或 EMA；建议后续统一指标定义、注释和实现。
没有用到的因子指标，你单独列到一起
## 七、建议的核查优先级
我上面有标注的修复，你按照我标注的修复；没有标注的，你自己直接修复。修复完之后，生成一个新的 factor_pool_new.py 文件版本。
建议按以下顺序进行验证：

1. **先验证 `BB` 分支的上下轨映射**，因为它会影响大量通道因子。
2. **修正或确认 CCI 的参数顺序**，避免整个 CCI 因子族使用错误数据。
3. **验证 OBV 的 NaN 传播**，确认是否出现全序列 NaN。
4. **检查所有指标的预热区约定**，统一使用 NaN 或明确的初始化值。
5. **确认 `right_higher_long` 是否允许修改输入 DataFrame**。
6. **确认 Convexity 的数学定义与实际计算是否一致**。
7. **确认 RSI/STOCH 等中心型振荡指标的阈值比较基准**。
8. **统一 ATR、ADX、TSI 等指标的平滑算法和注释**。
9. **为参数和通道配置增加必要的边界校验**。
10. **最后清理模块导入副作用和未使用依赖**。

## 八、结论

当前因子池已经形成较完整的分层结构：基础指标层、参数展开层、通道信号层和因子注册层相互衔接，且覆盖了趋势、动量、波动率、成交量和振荡器等多类因子。

但目前最值得优先确认的不是代码风格，而是以下四类结果正确性问题：

1. 通道上下轨映射；
2. CCI 输入参数顺序；
3. NaN 与预热区传播；
4. 阈值因子的数学基准和输入 DataFrame 副作用。

这些问题可能直接改变信号结果，建议在继续扩展因子数量之前完成数值级验证。

## 九、未被当前注册因子使用的基础指标

以下清单由 `factor_pool_new.py` 的 AST 调用关系统计得出：以 `right_long`、`right_2ma_diff_long`、`right_hist_long`、`right_higher_long` 中的因子函数为根节点递归追踪，当前未被这些注册因子调用的基础指标包括：

### 9.1 价格类

- `ATR`
- `MASS`
- `BBANDS`
- `KChannels`
- `ADX`
- `CMO`
- `AROON`
- `SMACD`
- `SMACD_2`
- `STOCH`
- `SuperTrend`
- `RMS`
- `Skew`
- `Convexity`

说明：部分注册因子直接调用 `talib.ATR`、`talib.STOCH` 或 `talib.CCI`，不等于使用本文件同名包装函数。因此包装函数 `ATR`、`STOCH` 仍属于当前注册表未调用的基础函数。

### 9.2 成交量类

当前四个注册表没有调用以下成交量指标：

- `OBV`
- `VPT`
- `AD`
- `PVI`
- `NVI`
- `MFI`
- `VWAP`

### 9.3 工具函数

以下工具函数未被四个注册表的调用链直接覆盖，但仍保留，不能删除：

- `channel_me`
- `rolling_func`
- `_rolling_pct_rank`
- `_realized_vol`
- `is_true_signal`
- `is_false_signal`
- `expand_params`
- `generate_signal_ids`

未使用指标仅做记录，不删除，避免破坏外部导入接口。

## 十、修复版本说明

已生成：

```text
D:\IB_CTA_SYS\因子工程\factor_pool_new.py
```

已处理内容：

- CCI 包装函数及所有调用统一为 `high, low, close`；
- Convexity 改用 `talib.MOM`；
- ATR、ADX 改用 TA-Lib 标准实现；
- STOCH、MASS、TSI、CMO、SMI、RVI、Skew 等手工比率计算增加无效值处理；
- OBV 第一根方向改为 0；
- MFI、VWAP 预热区和无效窗口不再默认填 0；
- higher 因子不再写回 `market_df['c']`；
- RSI 和 STOCH K higher 使用中心化指标与中心化波动阈值比较，并在代码中添加 `AUDIT FIX` 标记；
- `MA`、`shift_numpy`、`expand_params`、通道配置增加必要校验；
- 清理 Loguru、Pandas、`sys.path` 导入副作用和无用依赖；
- `BB`、`BB2`、`BB3` 当前返回顺序按用户确认保持不变；
- 原 `factor_pool.py` 和 `run_yz.py` 未修改。

## 十一、验证记录

已完成：

- `factor_pool_new.py` 语法编译检查通过；
- 未使用指标 AST 调用链统计完成。

待完成或需要在实际 TA-Lib 环境继续确认：

- 新旧注册表键集合和参数配置对比；
- 关键基础函数数值烟测；
- CCI 与 TA-Lib 直接调用结果对比；
- 平盘 STOCH 无 Inf 检查；
- 全部 higher 因子输入 DataFrame 无副作用检查；
- 新版本在 `run_yz.py` 实际回测入口中的端到端验证。

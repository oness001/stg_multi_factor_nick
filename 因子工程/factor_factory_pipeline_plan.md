# 因子工厂生产流水线改造计划

- **计划文件**：`D:\IB_CTA_SYS\因子工程\factor_factory_pipeline_plan.md`
- **核心目标**：建立可持续扩展、可批量组合、可持续投研的因子工厂生产流水线。
- **当前状态**：阶段 1-3 已执行并验证通过；完整流水线执行器尚未实现。
- **关联代码**：`D:\IB_CTA_SYS\因子工程\factor_pool_new.py`
- **原始文件约束**：不修改 `factor_pool.py`；不在本计划中修改 `run_yz.py`。

---

## 一、总体目标

当前因子池中的注册函数把以下职责混合在一起：

```text
读取行情
计算因子
加工因子
计算通道或阈值
生成交易信号
组装输出
```

本计划将其拆解为四个独立部分：

```text
1. 数据层
2. 因子层
3. 因子工具层
4. 信号层
```

最终建立统一流水线：

```text
market_df
    ↓
数据层
    ↓
因子层：生成一个基础因子序列
    ↓
因子工具层：生成一个加工后的因子序列
    ↓
信号层：生成最终信号
```

一个完整的研究组合由以下三部分组成：

```python
[
    ("因子名", {"因子参数"}),
    ("因子工具名", {"工具参数"}),
    ("信号模式名", {"信号参数"}),
]
```

流水线负责将三部分拼接、展开、执行并产生统一结果。

---

## 二、四层职责边界

### 2.1 数据层

数据层负责：

- 从原始 `market_df` 读取 `open/high/low/close/volume`；
- 转换为一维 NumPy 数组；
- 检查列是否存在；
- 检查数组长度；
- 统一处理数值类型、`Inf` 和 `NaN`；
- 为因子层提供标准输入。

数据层不负责：

- 计算技术指标；
- 计算因子工具；
- 计算通道；
- 生成交易信号；
- 修改输入 DataFrame。

---

### 2.2 因子层

因子层负责根据数据层的行情数据计算基础因子。

硬性约束：

> 每一个因子函数必须只输出一个因子序列。

统一接口：

```python
def factor_fn(market_df, **params) -> np.ndarray:
    ...
```

输出要求：

```python
np.ndarray
shape == (n,)
dtype == float64
```

#### 多输出指标的拆分规则

多输出指标不再由一个流水线因子节点返回多个数组，而是通过因子名称直接拆分成多个单输出因子。

例如 MACD：

```text
MACD_f → MACD fast/main line
MACD_s → MACD signal line
MACD_h → MACD histogram
```

对应函数必须分别输出单个序列：

```python
MACD_f(market_df, N1, N2) -> macd_line
MACD_s(market_df, N1, N2) -> signal_line
MACD_h(market_df, N1, N2) -> histogram
```

其他多输出指标按相同规则拆分：

```text
STOCH_k
STOCH_d
STOCH_j

SMI_k
SMI_d
SMI_j

RVI_k
RVI_d
RVI_j

STOCHRSI_k
STOCHRSI_d
STOCHRSI_j
```

这样所有因子在工具层看来都是同一种对象：

```text
一个输入因子序列
```

因子层不负责：

- `2madiff`、`hist`、`stdma` 等加工；
- 选择 BB/KC/QT/MM；
- 判断突破或穿越；
- 生成 `signal_bool`。

---

### 2.3 因子工具层

因子工具层接收一个基础因子序列，输出一个加工后的因子序列。

统一接口：

```python
def tool_fn(yz, **params) -> np.ndarray:
    ...
```

硬性约束：

> 因子工具函数必须输出一个加工后的因子序列。

当前工具包括：

```text
identity / 直接使用
signal_func_style_2madiff
signal_func_style_hist
signal_func_style_stdma
```

处理关系：

```text
基础因子 yz0
    ↓
因子工具
    ↓
加工因子 yz
```

工具层不负责：

- 读取 `market_df`；
- 自己选择基础因子；
- 计算最终交易信号；
- 修改输入 DataFrame。

#### 工具示例

```python
signal_func_style_2madiff(yz0, M1, M2) -> yz
signal_func_style_hist(yz0, M1, M2, M3) -> yz
signal_func_style_stdma(yz0, N1, N2) -> yz
```

工具层的输出永远可以继续交给任意信号模式。

---

### 2.4 信号层

信号层接收加工后的单列因子序列，按照具体信号模式生成最终信号。

统一接口：

```python
def signal_fn(yz, **params) -> dict:
    ...
```

统一输出至少包含：

```python
{
    "price^signal_bool": signal_bool,
    "signal1^yz": yz,
}
```

信号层可以产生：

- 双通道信号；
- 单线阈值信号；
- SMA 比较信号；
- 滚动排名信号；
- 滚动分位数信号；
- 后续新增的其他信号模式。

信号层不负责重新计算基础因子，也不负责实现因子加工逻辑。

---

## 三、标准流水线结构

### 3.1 三段流水线

标准流水线固定为：

```text
factor
  → tool
  → signal
```

对应配置：

```python
[
    ("RSI", factor_config),
    ("signal_func_style_hist", tool_config),
    ("channel_up_dn", signal_config),
]
```

执行过程：

```text
RSI(market_df, N1)
    ↓
基础因子 yz0
    ↓
signal_func_style_hist(yz0, ...)
    ↓
加工因子 yz
    ↓
channel_up_dn(yz, ...)
    ↓
最终信号和辅助输出
```

### 3.2 单输出约束带来的好处

因子层、工具层和信号层只需要处理一条序列，不需要知道前一个节点是 RSI、MACD 还是 STOCH。

因此以下组合都可以使用同一套执行逻辑：

```text
RSI      → hist    → channel_up_dn
CCI      → hist    → channel_up_dn
MACD_f   → hist    → channel_up_dn
MACD_s   → hist    → channel_up_dn
MACD_h   → hist    → channel_up_dn
STOCH_j  → stdma   → one_line_to_signal
```

---

## 四、参数配置和依赖关系

### 4.1 参数分层

参数仍然使用统一命名空间，但按来源区分：

```text
因子参数：N1、N2、...
工具参数：工具层使用的参数
信号参数：T/F/N 等信号模式参数
```

后续参数命名不强制要求每一层都从 `N1` 开始，但每个流水线必须能够明确解析参数来源。

### 4.2 参数引用

工具层和信号层可以引用因子层已经定义的参数。

示例：

```python
[
    (
        "RSI",
        {
            "N1": ["linspace", [20, 101, 10]],
        },
    ),
    (
        "signal_func_style_hist",
        {
            "N2": ["*arange", "N1", [0.4, 0.51, 0.1]],
            "N3": ["*arange", "N1", [0.9, 1.1, 0.1]],
        },
    ),
    (
        "channel_up_dn",
        {
            "T4": ["BB", "KC", "QT", "MM"],
            "N5": ["*arange", "N1", [0.9, 1.1, 0.1]],
            "F6": ["arange", [1.0, 3.1, 0.2]],
            "T7": ["right"],
            "T8": ["long"],
        },
    ),
]
```

### 4.3 参数展开顺序

参数展开器必须完成：

```text
1. 展开因子参数
2. 解析工具参数依赖
3. 解析信号参数依赖
4. 生成笛卡尔积
5. 去重
6. 生成完整流水线参数组合
```

不能只依赖配置字典的书写顺序，必须检查引用目标是否存在。

### 4.4 参数映射

流水线参数名称与底层函数参数名称可以不同，但必须有显式映射。

例如：

```text
T4 → channel_up_dn.T1
N5 → channel_up_dn.M1
F6 → channel_up_dn.M2
T7 → channel_up_dn.side
T8 → channel_up_dn.direction
```

不允许依赖不透明的位置参数猜测。

---

## 五、组合研究模式

因子工厂不是只生成一个固定信号，而是生成研究组合。

### 5.1 固定工具和信号，研究不同因子

```text
因子：RSI / CCI / MOM / TSI / MACD_f / MACD_s / MACD_h
工具：hist
信号：channel_up_dn
```

研究矩阵：

```text
factor × fixed_tool × fixed_signal
```

研究问题：

```text
哪一个基础因子更适合当前的因子加工方式和信号模式？
```

### 5.2 固定因子和信号，研究不同工具

```text
因子：RSI
工具：identity / 2madiff / hist / stdma
信号：channel_up_dn
```

研究矩阵：

```text
fixed_factor × tool × fixed_signal
```

研究问题：

```text
同一个因子采用哪种加工方式更适合当前信号模式？
```

### 5.3 固定因子和工具，研究不同信号模式

```text
因子：RSI
工具：hist
信号：channel_up_dn / one_line_to_signal / rank_pct / quantile
```

研究矩阵：

```text
fixed_factor × fixed_tool × signal
```

研究问题：

```text
同一个加工因子适合哪一种信号生成方法？
```

### 5.4 固定信号模式，联合研究因子和工具

```text
因子：候选因子集合
工具：候选工具集合
信号：固定信号模式
```

研究矩阵：

```text
factor × tool × fixed_signal
```

研究问题：

```text
什么因子和什么加工方式的组合最适合该信号模式？
```

### 5.5 全组合研究

```text
factor × tool × signal × parameter_combinations
```

适用于建立完整的研究样本，但必须控制组合数量，避免无约束地生成过大的参数矩阵。

---

## 六、因子工厂注册体系

需要分别建立三类注册信息。

### 6.1 因子注册表

每个因子注册项至少描述：

```text
因子名称
调用函数
需要的数据列
参数配置
输出说明
```

示例名称：

```text
RSI
CCI
MACD_f
MACD_s
MACD_h
STOCH_k
STOCH_d
STOCH_j
```

每个注册函数只返回一个数组。

### 6.2 工具注册表

每个工具注册项至少描述：

```text
工具名称
调用函数
输入为单列因子
输出为单列因子
参数映射
```

示例：

```text
identity
2madiff
hist
stdma
```

### 6.3 信号注册表

每个信号注册项至少描述：

```text
信号模式名称
调用函数
输入为单列因子
参数映射
输出键
```

示例：

```text
channel_up_dn
one_line_to_signal
rank_pct
quantile
```

---

## 七、流水线执行器

新增统一流水线执行入口，建议形式：

```python
run_factor_pipeline(market_df, pipeline_config, params)
```

执行器负责：

1. 校验流水线必须包含因子、工具、信号三段；
2. 查找因子函数；
3. 查找工具函数；
4. 查找信号函数；
5. 展开和解析参数；
6. 调用因子层生成 `yz0`；
7. 调用工具层生成 `yz`；
8. 调用信号层生成最终结果；
9. 检查所有数组长度；
10. 生成统一的研究 ID；
11. 返回组合信息和信号结果。

建议输出：

```python
{
    "pipeline_id": "RSI__hist__channel_up_dn^...",
    "factor_name": "RSI",
    "tool_name": "hist",
    "signal_name": "channel_up_dn",
    "params": {...},
    "result": {
        "price^signal_bool": signal_bool,
        "signal1^yz": yz,
        "signal1^up": up,
        "signal1^dn": dn,
    },
}
```

---

## 八、与现有因子池的关系

本计划优先采用并行新增方式：

```text
现有四个注册表继续运行
        +
新增因子工厂流水线
```

保留现有：

```python
right_long
right_2ma_diff_long
right_hist_long
right_higher_long
```

新流水线用于：

- 新的组合投研；
- 因子横向比较；
- 工具横向比较；
- 信号模式横向比较；
- 新因子和新工具的快速接入。

本阶段不直接删除旧注册表，不改变旧策略信号 ID，不修改 `run_yz.py`。

后续如果验证结果稳定，再另行设计：

```text
旧注册表 → 流水线配置的兼容迁移
```

---

## 九、实施阶段

### 阶段 0：冻结接口协议

1. 确定四层职责；
2. 确定单输出因子约束；
3. 确定多输出指标拆分命名；
4. 确定工具层单输入单输出约束；
5. 确定信号层统一输出格式。

### 阶段 1：拆分基础因子

1. 梳理当前基础指标；
2. 为多输出指标增加单输出入口；
3. 增加 `MACD_f`、`MACD_s`、`MACD_h`；
4. 按相同规则处理 STOCH、SMI、RVI、STOCHRSI；
5. 验证拆分前后的数组数值一致。

### 阶段 2：整理因子工具

1. 统一 `identity`；
2. 统一 `2madiff`；
3. 统一 `hist`；
4. 统一 `stdma`；
5. 确保每个工具只接收一条因子序列并输出一条因子序列。

### 阶段 3：整理信号模式

1. 统一 `channel_up_dn`；
2. 统一 `channel_to_signal_np`；
3. 统一 `one_line_to_signal`；
4. 保留 `stdma`、`sma`、`rank_pct`、`quantile`；
5. 固定信号输出字典结构。

### 阶段 4：建立三类注册表

1. 建立因子注册表；
2. 建立工具注册表；
3. 建立信号注册表；
4. 增加输入需求和参数映射描述；
5. 增加名称合法性检查。

### 阶段 5：实现参数展开和流水线拼接

1. 展开因子参数；
2. 解析跨层参数引用；
3. 展开工具参数；
4. 展开信号参数；
5. 生成组合参数；
6. 生成唯一流水线 ID。

### 阶段 6：实现研究组合模式

至少支持：

1. 固定工具和信号，枚举因子；
2. 固定因子和信号，枚举工具；
3. 固定因子和工具，枚举信号；
4. 因子和工具联合枚举；
5. 全组合枚举。

### 阶段 7：兼容验证

1. 保证旧注册表继续工作；
2. 保证旧输出键不变；
3. 对等价组合执行新旧结果比较；
4. 检查输入 DataFrame 无副作用；
5. 检查 NaN、Inf 和数组长度。

---

## 十、验证标准

### 10.1 接口验证

每个因子函数：

```python
isinstance(output, np.ndarray)
output.ndim == 1
len(output) == len(market_df)
```

每个工具函数：

```python
input.ndim == 1
output.ndim == 1
len(output) == len(input)
```

每个信号函数：

```python
"price^signal_bool" in result
len(result["price^signal_bool"]) == len(market_df)
```

### 10.2 多输出拆分验证

验证：

```text
MACD_f == MACD 返回的 macd_line
MACD_s == MACD 返回的 signal_line
MACD_h == MACD 返回的 histogram
```

其他拆分因子同样必须与原始指标计算结果一致。

### 10.3 组合验证

至少验证以下组合：

```text
RSI → identity → channel_up_dn
RSI → 2madiff → channel_up_dn
RSI → hist → channel_up_dn
RSI → stdma → one_line_to_signal
MACD_f → hist → channel_up_dn
MACD_s → hist → channel_up_dn
MACD_h → hist → channel_up_dn
```

### 10.4 参数验证

验证：

- 参数引用目标存在；
- 参数展开结果可复现；
- 参数组合无重复；
- 跨层引用值正确；
- 非法参数配置能够提前报错；
- 组合数量可统计和限制。

### 10.5 无副作用验证

执行流水线前后：

```python
before = market_df.copy(deep=True)
result = run_factor_pipeline(market_df, pipeline_config, params)
assert market_df.equals(before)
```

---

## 十一、明确不在本阶段实现的内容

本阶段暂不处理：

- 自动选择最优因子；
- 自动执行回测；
- 自动计算收益、胜率、回撤等评分；
- 自动机器学习筛选因子；
- 自动删除低表现组合；
- 修改旧策略配置；
- 修改 `run_yz.py`；
- 立即删除现有四个注册表。

本阶段只负责：

```text
定义标准接口
拆分模块职责
拼接流水线
展开研究组合
输出统一信号
```

评分、回测和筛选由后续投研系统接入。

---

## 十二、待用户确认的关键事项

默认建议如下：

1. 新流水线与现有四个注册表并行存在；
2. 多输出指标通过独立因子名拆分，例如 `MACD_f`、`MACD_s`、`MACD_h`；
3. 每个因子函数只输出一个数组；
4. 每个工具函数只输出一个加工后的数组；
5. 信号层统一输出信号字典；
6. 参数使用统一命名空间并支持跨层引用；
7. 支持固定两层、枚举另一层的研究模式；
8. 本阶段不接入回测评分；
9. 先在 `factor_pool_new.py` 内实现，不立即拆分成多个 Python 文件；
10. 不修改 `factor_pool.py` 和 `run_yz.py`。

用户确认后，才进入代码改造阶段。确认前只允许继续完善本计划，不修改 Python 文件。

---

## 十三、阶段 1-3 执行记录

用户确认先完成以下三部分：

1. 基础因子拆分；
2. 因子工具统一；
3. 信号模式统一。

已完成内容：

- 增加 `MACD_f`、`MACD_s`、`MACD_h` 单输出因子入口；
- 增加 `STOCH_k/d/j`、`SMI_k/d/j`、`RVI_k/d/j`、`STOCHRSI_k/d/j` 单输出因子入口；
- 增加对应的大写别名，兼容 `STOCH_K`、`SMI_J` 等规范名称；
- 增加 `identity` 因子工具；
- 统一 `signal_func_style_2madiff`、`signal_func_style_hist`、`signal_func_style_stdma` 为单输入单输出；
- 增加工具参数正整数校验；
- `channel_to_signal_np` 统一输入数组规范化、长度校验和布尔输出；
- `channel_up_dn` 增加统一字典输出模式 `return_dict=True`；
- `one_line_to_signal` 增加统一字典输出模式 `return_dict=True`；
- 保留旧注册函数依赖的通道元组返回和单线二元组返回，避免当前注册表行为漂移；
- 未实现完整流水线执行器、组合枚举器和回测评分。

验证结果：

- `python -m py_compile` 通过；
- MACD、STOCH、SMI、RVI、STOCHRSI 拆分入口与原多输出结果逐项一致；
- 四个因子工具输出均为等长一维数组；
- 通道信号统一字典包含 `price^signal_bool`、`signal1^up`、`signal1^dn`、`signal1^yz`；
- 单线信号四种模式统一字典包含 `price^signal_bool`、`signal1^yz`、`signal1^c`；
- 当前未修改 `factor_pool.py` 和 `run_yz.py`。

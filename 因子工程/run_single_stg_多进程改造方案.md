# run_single_stg.py 多进程问题分析与改造方案

> 日期：2026-10-23
> 对象：`D:\nick01\stg_multi_factor_nick\因子工程\run_single_stg.py`
> 状态：方案待确认，未改任何代码

---

## 一、问题现象

多进程无法开启太多（默认 `MP_NUM_WORKERS=10`），进程数一多就出现进程创建失败、内存吃紧、任务卡住或结果缺失。

---

## 二、原因分析

### 1. 每个 worker 复制一份数据（主因）

Windows 默认 `spawn` 启动子进程（非 Linux 的 `fork`），无法共享内存。

- `_init_worker()`（约 L1306-1324）把 `precomputed_data`、`datetime`、`open/high/low/close`、配置、`sub_groups` 注入每个 worker 全局；
- 每个进程各持一份副本，内存随进程数**线性放大**：

```text
总内存 ≈ 主进程数据 + worker数 × 单份数据
```

- 代码中无 `cpu_count`、可用内存检测、进程数上限、动态限流。

### 2. `with_f_single_stg_run()` 传输开销更大

- 约 L2962-2972：`worker_func = partial(evaluate_single_strategy, datetime, open, high, low, close, precomputed_full, ...)`，再逐任务 `apply_async`；
- 大对象随任务反复 pickle / IPC 传输，且**没有 initializer 常驻**，内存与通信压力比 `run_multi_strategy()` 更严重。

### 3. Windows spawn 重复导入模块

- 子进程会重新导入整个模块顶层（factor pools 通配导入、numba 定义、全局初始化），进程数多时启动慢、瞬时内存峰值高。
- 主入口已有 `if __name__ == "__main__"` 保护，无递归执行问题。

### 4. 固定 10 进程，无资源感知

- 默认 `MP_NUM_WORKERS=10`（约 L2861-2867、L3036-3042），是人为固定值，不是按机器内存/核数计算的安全值。

### 5. 异常静默，表现成"开不起来"

- `_run_single_strategy_task()`（L1335-1351）捕获异常返回 err_str，但 `collect_result()`（L2007-2021）对无效结果直接 return，错误从不记录；
- `error_callback` 只记日志、无 `exc_info`；单进程分支会 raise，多进程不会，行为不一致；
- 实际可能是：worker 因内存/序列化失败 → 结果被跳过 → 主流程看似正常结束但任务缺失。

---

## 三、改造方案（推荐：限流 + initializer + 异常汇总）

### 第一步：内存动态限流（默认最大 4）

```text
实际进程数 = max(1, min(用户设置值, CPU逻辑核数-1, 可用内存×0.7/单worker预估内存, 4))
```

- 默认值从 10 降到 4，稳定后再逐步上调；
- 保留用户手动上限，自动计算只做封顶。

### 第二步：`with_f_single_stg_run()` 改 initializer 常驻

```python
pool = Pool(
    processes=actual_workers,
    initializer=_init_worker,
    initargs=(datetime, open, high, low, close, precomputed_full, ...),
)
pool.apply_async(worker_func, args=(轻量任务参数,))
```

- 大数据只在 worker 启动时传一次；
- 任务只传策略参数、索引、signal_name 等小对象。

### 第三步：任务分批提交

- 不一次性 `apply_async` 全部任务，避免主进程堆积 AsyncResult 与待发送队列；
- 用 `imap_unordered` 或每批 100～500 个分批提交。

### 第四步：异常汇总与资源回收

- worker 失败记录完整 traceback + 任务标识；
- 主进程汇总成功/失败数量，失败率超阈值（如 5%）主动终止本轮；
- `try/finally` 或 `with Pool(...)` 确保池释放；
- 统一单进程/多进程异常行为。

### 第五步：验证测试

```text
分别用 1、2、4、6 进程跑同一任务，记录：
- 主进程内存
- 单 worker 启动后内存增量
- 总耗时
- 结果完整性（成功/失败任务数）
```

### 第六步（可选，仅在仍受内存限制时）：共享内存

- `numpy.memmap` / `multiprocessing.shared_memory` 让多 worker 共享只读大数组；
- 增加 Windows 清理、生命周期管理复杂度，非第一选择。

---

## 四、风险与约束

- 不改动策略评估逻辑本身，只动进程池创建、数据传递、异常处理；
- 保持 `run_multi_strategy()` 已有的 `_init_worker` 模式不变（该路径相对合理）；
- 单进程分支行为不变（仍直接 raise）；
- 改动集中在 `with_f_single_stg_run()`、进程数计算处、`collect_result()` 错误记录处。

---

## 五、待确认事项

1. 默认进程上限 4 是否可接受？
2. 单 worker 预估内存如何取值：启动时实测一次，还是按数据量估算？
3. 失败率阈值（建议 5%）和失败处理（终止 vs 继续）取哪种？
4. 是否需要保留"用户显式指定进程数时跳过限流"的开关？

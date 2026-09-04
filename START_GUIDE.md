# Web控制台快速启动指南

## 启动步骤

### 1. 检查依赖（首次运行）
```bash
python check_dependencies.py
```

### 2. 启动Web控制台
```bash
python web_control.py
```

### 3. 访问界面
在浏览器中打开: `http://localhost:5000`

## 使用说明

### 基本操作
1. **配置参数**: 在页面中设置日期、品种、策略参数
2. **选择执行方式**:
   - 点击单独步骤按钮执行单个步骤
   - 点击"全部运行"自动执行4个步骤
3. **监控进度**: 查看状态面板和进度条
4. **查看结果**: 在结果面板查看执行结果

### 参数说明
- **开始/结束日期**: 回测的时间范围
- **品种选择**: 要处理的交易品种（可多选）
- **N1/N2/N3**: 过滤因子/入场因子/出场因子数量
- **种群大小**: 遗传算法种群大小（影响搜索范围）
- **遗传代数**: 遗传算法迭代次数（影响搜索深度）

### 默认配置
系统提供了合理的默认值，大部分情况下可以直接使用：
- 日期范围: 2025-01-01 到 2026-08-01
- 策略参数: N1=2, N2=2, N3=2
- 优化参数: 种群1000, 代数500

## 故障排除

### 端口被占用
如果5000端口被占用，修改`web_control.py`最后一行：
```python
app.run(debug=True, host='0.0.0.0', port=5001)  # 改为其他端口
```

### 模块导入错误
确保在项目根目录启动，或使用绝对路径：
```bash
cd D:\nick01\stg_multi_factor_nick
python web_control.py
```

### 编码问题
如果遇到编码错误，设置环境变量：
```bash
set PYTHONIOENCODING=utf-8
python web_control.py
```

## 文件结构
```
D:\nick01\stg_multi_factor_nick\
├── web_control.py              # 主程序
├── templates/
│   └── index.html             # 界面模板
├── results/                    # 结果保存目录（自动创建）
├── check_dependencies.py      # 依赖检查
├── test_web_control.py        # 功能测试
└── start_web_control.py       # 快速启动脚本
```

## 高级配置

### 修改默认配置
编辑`web_control.py`中的`DEFAULT_CONFIG`字典：
```python
DEFAULT_CONFIG = {
    'start_date': '2025-01-01',    # 修改默认开始日期
    'end_date': '2026-08-01',      # 修改默认结束日期
    # ... 其他配置
}
```

### 添加新品种
在`AVAILABLE_SYMBOLS`和`DEFAULT_DATA_PATHS`中添加新品种信息。

### 修改优化参数
调整优化目标权重等参数，在对应的配置区域修改。

## 注意事项
1. 首次运行会自动创建results目录
2. 长时间运行请保持浏览器标签页打开
3. 结果文件会保存在配置的结果目录中
4. 如需查看详细日志，请查看控制台输出
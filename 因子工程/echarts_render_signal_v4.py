"""
单策略回测 pyecharts 交互图渲染模块（v4：v3 基础上 + 净值行交易背景色 + 合集行开平仓虚线）

在 v3（echarts_render_signal_v3.py）基础上的升级：
  - 净值行每笔交易加背景色：按持仓区间画 markArea——多头浅绿 / 空头浅红（AREA_LONG/AREA_SHORT）；
  - 底部"过滤/入场指标"合集行补画开平仓竖虚线（pos_vlines，与净值行同源）。

在 v2（echarts_render_signal_v2.py）基础上的升级（继承自 v3）：
  - 只保留主图：每策略仅落盘一个 index.html（即主图本身，无视图选择器/iframe/因子图），
    组入口页点击策略直开其主图；
  - 主图最底部行改为「过滤/入场指标合集」：各 EntryFilters 与各 EntrySignals 因子数据 dict 的
    全部指标子键（除 price 组，其挂 K 线行）各一条 series（bool→阶梯/数值→线/标量→常数线），
    多过滤/多入场取全部并集，点图例显隐；默认显示入场指标、隐藏过滤指标（图例可点开）；
  - 继承 v2 全部底层能力：数据准备向量化、缺失值安全网（None/nan→False）、
    渲染进度/错误完整打印、紧凑 JSON、聚合 tooltip、axisPointer 联动、底部滑块。

对应需求（继承 v1/v2）：
  1. 仅底部一个 dataZoom 滑块 + inside 滚轮缩放；
  2. axisPointer.link 跨子图十字线联动 + 单个聚合 tooltip；
  3. dataZoom filter_mode='filter' + y 轴 is_scale=True，缩放后纵轴自适应；
  4. x 轴向未来延伸约 5% 空白 bar；
  5. 累计净值行附加最大回撤曲线（副轴 [-maxdd, 0] 右缘、悬垂填充）+ 开平仓竖虚线；
  6. K 线行：开平仓三角标记 + Entry/Exit/ExitPositions 圆点 + ExitPositions 叠加线
     + all_filters 交集阶梯填充 + 信号竖虚线。

布局：Page = 统计表格组件(上) + Grid 多行(下)；行序 净值/最大回撤 → K线 → 过滤/入场合集。

实现时规避的 pyecharts 坑（均已实测验证）：
  - Grid.add 必须传 is_control_axis_index=True，并用 _bind_axes 手动绑定全局轴索引；
  - Grid 只保留第一个 add 的 chart 的 tooltip/axisPointer/dataZoom 全局配置；
  - JsCode 必须是单行标识符；大段辅助 JS 走 add_js_funcs；
  - Line/Scatter 的数据被 zip 成 [x, v] 对，Kline 为原生 [o, c, l, h]。
"""

import hashlib
import html as _html
import os
import shutil
import ssl
import tempfile
import time
import traceback
import urllib.request
import webbrowser
from datetime import datetime
from itertools import cycle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import simplejson as _sj

from pyecharts.globals import CurrentConfig

# 策略页 HTML 引用组根共享的 static/echarts.min.js（页面在组根下一级子目录，js_host="../static/"，
# 下载失败时退化为在线 CDN）；必须在 charts 导入前设置
CurrentConfig.ONLINE_HOST = "./static/"

from pyecharts import options as opts
from pyecharts.charts import Grid, Kline, Line, Page, Scatter
from pyecharts.charts.base import Base as _PBase, default as _pdefault
from pyecharts.commons import utils as _putils
from pyecharts.commons.utils import JsCode
from pyecharts.components import Table


# 紧凑 JSON 补丁：官方 indent=4 会让上万根 K 线的页面体积膨胀数倍
def _compact_dump(self):
    return _putils.replace_placeholder(
        _sj.dumps(self.get_options(), default=_pdefault, ignore_nan=True,
                  separators=(",", ":")))


_PBase.dump_options = _compact_dump


def _log(msg: str) -> None:
    """渲染进度/结果打印：带时间戳的 [render] 前缀单行输出（与回测端 log 风格一致）"""
    print(f"[render] {datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


# ==================== 常量 ====================

SCRIPT_DIR = Path(__file__).resolve().parent
CDN_HOST = "https://assets.pyecharts.org/assets/v5/"
JS_URLS = [
    CDN_HOST + "echarts.min.js",
    "https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js",
    "https://cdnjs.cloudflare.com/ajax/libs/echarts/5.4.3/echarts.min.js",
    "https://cdn.bootcdn.net/ajax/libs/echarts/5.4.3/echarts.min.js",
]
# 仓库内已有副本（results 渲染产物组根共享的 static/echarts.min.js），优先复用避免依赖网络
_LOCAL_JS_SOURCES = [SCRIPT_DIR.parent / "results" / "15min" / "strategy_combo_plot" / "static" / "echarts.min.js"]
_MIN_JS_BYTES = 100_000

BG, PANEL, FG = "#121212", "#1E1E1E", "#E0E0E0"
GRID_LINE = "rgba(224, 224, 224, 0.15)"
UP, DOWN = "#ef232a", "#14b143"                 # K 线涨/跌色
COLOR_LONG, COLOR_SHORT = "#00E676", "#FF1744"  # 开多/平空 绿，开空/平多 红
FILTER_FILL = "rgba(73, 146, 255, 0.2)"         # K线行 all_filters 交集阶梯填充（蓝色）
DD_LINE = "rgba(255, 23, 68, 0.5)"              # 最大回撤曲线（COLOR_SHORT 加 50% 透明度）
DD_FILL = "rgba(255, 23, 68, 0.1)"              # 最大回撤悬垂填充（原 0.2 再加 50% 透明度）
AREA_LONG = "rgba(0, 230, 118, 0.1)"           # 净值行每笔交易的持仓背景色（亮绿）
AREA_SHORT = "rgba(0, 230, 118, 0.1)"          # 同上：持仓区间统一亮绿（需区分多空时改回红色即可）
PALETTE = ["#4992ff", "#7cffb2", "#fddd60", "#ff6e76", "#58d9f9", "#05c091", "#8d48e3", "#dd79ff"]
MARKER_TRIANGLE_UP = "path://M0,10 L6,0 L12,10 Z"   # 正三角开多标记
MARKER_TRIANGLE_DOWN = "path://M0,0 L12,0 L6,10 Z"  # 倒三角开空标记
AXIS_POINTER_TYPE = "cross"                     # 悬停辅助线（"line": 单竖线, "cross": 竖+横十字）

ROW_WEIGHTS = {"net": 14, "kline": 32, "factor": 12}  # 各行高度权重（百分比归一化）
TOP_PCT, GAP_PCT, ZOOM_PCT = 2.0, 2.2, 8.5            # 顶部留白 / 行间距 / 底部 slider+刻度预留（占容器高 %）
TABLE_RESERVE_PX = 110                                 # 统计表格估算高度（容器初始高度 = 一屏 - 表格）
POS_LEFT, POS_RIGHT = "14%", "6%"                      # 左侧 14% 留给竖排 legend
LEGEND_NAME_MAX = 18                                   # 名称显示前段长度：图例与 tooltip 统一截断
LEGEND_NAME_TAIL = 10                                  # 超长名称保留的后段长度（前18…后10）
EXTEND_FUTURE_PCT = 5.0                                # x 轴向未来延伸的空白段（占总 bar 数 %）
_NO_LABEL = opts.LabelOpts(is_show=False)              # 数据点数值标签常驻关闭


# ==================== 布局与轴索引 ====================

class _AxisAlloc:
    """Grid 全局轴索引分配器（每行 add 前取号，规避 _axis_index 按 add 次数计数的坑）"""

    def __init__(self):
        self.x = 0
        self.y = 0

    def take_x(self) -> int:
        v = self.x
        self.x += 1
        return v

    def take_y(self, n: int) -> int:
        v = self.y
        self.y += n
        return v


def _layout(weights: List[int]) -> List[Tuple[float, float]]:
    """按权重把容器高度(%)分配给各行，返回 [(top%, height%)]"""
    usable = 100.0 - TOP_PCT - ZOOM_PCT - GAP_PCT * (len(weights) - 1)
    total_w = sum(weights)
    rects: List[Tuple[float, float]] = []
    top = TOP_PCT
    for w in weights:
        hp = usable * w / total_w
        rects.append((top, hp))
        top += hp + GAP_PCT
    return rects


def _bind_axes(chart, gx: int, gy_base: int, series_y: Sequence[int]) -> None:
    """is_control_axis_index=True 模式下，手动把每个 series 绑到全局轴索引"""
    for s, local_y in zip(chart.options.get("series", []), series_y):
        s["xAxisIndex"] = gx
        s["yAxisIndex"] = gy_base + local_y


def _xaxis_opts(show_labels: bool) -> opts.AxisOpts:
    return opts.AxisOpts(
        type_="category",
        boundary_gap=True,  # 与 K 线列对齐（所有行必须一致，否则跨行列错位）
        axislabel_opts=opts.LabelOpts(is_show=show_labels, color=FG, font_size=10),
        axisline_opts=opts.AxisLineOpts(linestyle_opts=opts.LineStyleOpts(color=FG, opacity=0.4)),
        splitline_opts=opts.SplitLineOpts(is_show=False),
    )


def _yaxis_opts() -> opts.AxisOpts:
    return opts.AxisOpts(
        type_="value",
        is_scale=True,  # 缩放后纵轴按可见窗口数据自适应
        axislabel_opts=opts.LabelOpts(color=FG, font_size=10),
        axisline_opts=opts.AxisLineOpts(is_show=False),
        splitline_opts=opts.SplitLineOpts(is_show=True, linestyle_opts=opts.LineStyleOpts(color=GRID_LINE)),
    )


def _legend_opts(legend_top: str) -> opts.LegendOpts:
    return opts.LegendOpts(
        orient="vertical", type_="scroll", pos_left="0.5%", pos_top=legend_top,
        textstyle_opts=opts.TextStyleOpts(color=FG, font_size=10),
    )


# 图例名截断 formatter（聚合 tooltip 的名称截断在 _AGG_HELPERS_JS 内用同一上限；隐式拼接保证单行）
_LEGEND_FORMATTER = JsCode(
    "function(name){return name.length > %d ? name.slice(0, %d) + '…' + name.slice(-%d) : name;}"
    % (LEGEND_NAME_MAX + LEGEND_NAME_TAIL + 1, LEGEND_NAME_MAX, LEGEND_NAME_TAIL))
# 悬停图例项时的 tooltip formatter：返回 series 全名（legend.tooltip 为 ECharts 5.1+ 特性）
_LEGEND_TOOLTIP_FORMATTER = JsCode("function(params){return params.seriesName || params.name || '';}")
# 最大回撤轴刻度 formatter：值 ×100 转百分数并加 "%" 后缀
_DD_AXIS_FORMATTER = JsCode("function(v){return parseFloat((v * 100).toFixed(2)) + '%';}")


def _finish_row(ch, legend_top: str, show_x: bool,
                legend_selected: Optional[Dict[str, bool]] = None) -> None:
    """行末公共配置：x/y 轴 + 图例（+ 可选的图例默认选中态：过滤行默认隐藏、入场默认显示）"""
    ch.set_global_opts(xaxis_opts=_xaxis_opts(show_x), yaxis_opts=_yaxis_opts(),
                       legend_opts=_legend_opts(legend_top))
    for item in ch.options.get("legend") or []:  # LegendOpts 无 formatter/tooltip/selected 参数，dump 前直写
        item["formatter"] = _LEGEND_FORMATTER
        item["tooltip"] = {"show": True, "formatter": _LEGEND_TOOLTIP_FORMATTER}
        if legend_selected is not None:
            item["selected"] = legend_selected


def _step_end(chart, series_idx: int) -> None:
    """覆写 pyecharts step:True 为 step:'end'：信号平台从第一个 1 延伸至第一个 0（区间语义）"""
    chart.options["series"][series_idx]["step"] = "end"


def _area_fill_to_end(chart, series_idx: int) -> None:
    """面积填充朝轴 max 一侧（最大回撤轴 max=0 位于行顶，实现悬垂式凹陷填充）"""
    chart.options["series"][series_idx]["areaStyle"].opts["origin"] = "end"


def _vline_markline(idx: Sequence[int]) -> Optional[opts.MarkLineOpts]:
    """信号点 x 序号 -> 纵向虚线 markLine（挂在行内首个 series）；无信号返回 None"""
    if len(idx) == 0:
        return None
    return opts.MarkLineOpts(
        is_silent=True,
        symbol=["none", "none"],
        label_opts=_NO_LABEL,
        linestyle_opts=opts.LineStyleOpts(type_="dashed", color=FG, width=1, opacity=0.3),
        data=[opts.MarkLineItem(x=int(i)) for i in idx],
    )


# ==================== 数据准备（向量化 + 缺失值安全网） ====================

def _bool_mask(arr) -> np.ndarray:
    """任意 signal_bool 序列 -> 纯 bool ndarray；object 化列中的 None/nan 统一按 False（无信号）"""
    a = np.asarray(arr)
    if a.dtype == object:
        ao = a.copy()
        ao[pd.isna(ao)] = False
        return ao.astype(bool)
    return a.astype(bool)


def _bool_list(arr, mult: int = 1) -> List[int]:
    """signal_bool 序列 -> 0/1 整数列表（可乘 mult 分离多个 bool 的阶梯平台），缺失值同 _bool_mask"""
    return (_bool_mask(arr).astype(int) * mult).tolist()


def _xy_data(df: pd.DataFrame) -> Tuple[List[str], List[list]]:
    """x = 紧凑日期字符串列表；k_data = ECharts K 线格式 [open, close, low, high]（向量化）"""
    x = pd.to_datetime(df["datetime"]).dt.strftime("%y-%m-%d %H:%M").tolist()
    k = np.round(df[["open", "close", "low", "high"]].to_numpy(dtype=float), 2).tolist()
    return x, k


def _extend_future_x(x: List[str], pct: float = EXTEND_FUTURE_PCT) -> List[str]:
    """时间轴向未来延伸约 pct% 的空白 bar：按现有 bar 间隔中位数外推未来时间戳，仅追加 x 标签"""
    n = int(round(len(x) * pct / 100.0))
    if n <= 0 or len(x) < 2:
        return x
    dt = pd.to_datetime(pd.Series(x), format="%y-%m-%d %H:%M")
    step = dt.diff().median()
    if pd.isna(step) or step <= pd.Timedelta(0):
        return x
    last = dt.iloc[-1]
    return x + [(last + step * i).strftime("%y-%m-%d %H:%M") for i in range(1, n + 1)]


def _py_floats(arr, digits: int = 6) -> List[Optional[float]]:
    """np 数组/Series -> python float 列表（向量化）：round 到 digits 位，非有限值经 ignore_nan 序列化为 null"""
    a = np.round(np.asarray(arr, dtype=float), digits)
    a = np.where(np.isfinite(a), a, np.nan)
    return a.tolist()


def _marker_y(mask, values, offset: float) -> List[Optional[float]]:
    """信号掩码 -> 等长标记 y 数组（向量化）：命中处 price±offset（round 2 位），其余 NaN->null"""
    mask = np.asarray(mask, dtype=bool)
    vals = np.asarray(values, dtype=float)
    out = np.full(len(mask), np.nan)
    idx = np.flatnonzero(mask)
    out[idx] = np.round(vals[idx] + offset, 2)
    return out.tolist()


def _entry_exit_y(mask, df: pd.DataFrame, direction_long: bool, is_exit: bool, offset: float) -> List[Optional[float]]:
    """信号圆点 y：入场在 K 线下侧，出场在上侧（随方向翻转）"""
    below = (not is_exit) if direction_long else is_exit
    if below:
        return _marker_y(mask, df["low"], -offset * 2)
    return _marker_y(mask, df["high"], offset * 2)


def _metrics_table(metrics: Union[Dict, pd.Series], title: str) -> Table:
    """统计表格组件（HTML 表格，置于图表上方）"""
    if metrics is None or len(metrics) == 0:
        headers, rows = ["指标"], [["-"]]
    else:
        if isinstance(metrics, dict):  # 回测端直接传指标 dict，统一转 Series 按 index/values 取
            new_metrics = {}
            for k, v in metrics.items():
                if (k in ['code_id', 'frequency', 'strategy_name',"策略名称"]) or ("+" in k):
                    continue
                else:
                    new_metrics[k] = v
            metrics = pd.Series(new_metrics)

        # metrics = metrics[3:]
        headers = [str(c) for c in metrics.index]
        rows = [["" if pd.isna(v) else str(v)[:10] for v in metrics.values]]
    t = Table()
    t.add(headers, rows)
    t.set_global_opts(title_opts=opts.ComponentTitleOpts(
        title=title,
        title_style={"style": "color:#E0E0E0;font-size:14px;font-weight:bold;text-align:center;margin:6px 0 2px 0;"},
    ))
    return t


# ==================== 各行构建 ====================

def _row_net_dd(x: List[str], jz: List, dd: List, dd_min: float,
                legend_top: int, show_x: bool, vlines: Sequence[int] = (),
                trade_areas: Sequence[Tuple[int, int, int]] = ()) -> Dict:
    """净值线 + 最大回撤（副轴：[-maxdd, 0] 右缘、百分数刻度，0 线在行顶，悬垂填充）+ 开平仓竖虚线"""
    ch = (Line()
          .add_xaxis(x)
          .add_yaxis("累计净值", jz, is_symbol_show=False, symbol_size=0, color=FG,
                     label_opts=_NO_LABEL,
                     linestyle_opts=opts.LineStyleOpts(width=2, color=FG),
                     areastyle_opts=None,
                     markline_opts=_vline_markline(vlines))
          .extend_axis(yaxis=opts.AxisOpts(
              type_="value", min_=dd_min, max_=0, is_show=True,
              axislabel_opts=opts.LabelOpts(color=FG, font_size=10, formatter=_DD_AXIS_FORMATTER),
              axisline_opts=opts.AxisLineOpts(is_show=False),
              splitline_opts=opts.SplitLineOpts(is_show=False)))
          .add_yaxis("最大回撤", dd, yaxis_index=1, is_symbol_show=False, color=DD_LINE,
                     label_opts=_NO_LABEL,
                     linestyle_opts=opts.LineStyleOpts(width=1.2, color=DD_LINE),
                     areastyle_opts=opts.AreaStyleOpts(color=DD_FILL, opacity=1)))
    _area_fill_to_end(ch, 1)
    if trade_areas:  # 每笔交易的持仓区间背景（挂净值 series；category 轴 x 用类目序号）
        ch.options["series"][0]["markArea"] = {
            "silent": True,
            "label": {"show": False},
            "data": [[{"xAxis": int(s), "itemStyle": {"color": AREA_LONG if d > 0 else AREA_SHORT}},
                      {"xAxis": int(e)}]
                     for s, e, d in trade_areas],
        }
    _finish_row(ch, legend_top, show_x)
    meta = [{"name": "累计净值", "color": FG, "d": 4},
            {"name": "最大回撤", "color": DD_LINE, "d": 4}]
    return {"chart": ch, "n_y": 2, "meta": meta, "series_y": [0, 1]}


def _row_kline(x: List[str], k_data: List[list], markers: List[tuple], points: List[tuple],
               lines: List[tuple], step_fills: List[tuple], legend_top: int, show_x: bool,
               vlines: Sequence[int] = ()) -> Dict:
    """K 线 + 开平仓标记 + 信号圆点 + 叠加线 + 副轴阶梯填充 + 信号竖虚线

    markers/points 元组: (name, ys, symbol, rotate, color, size, digits, has_border)
    lines 元组: (name, ys, color, width, digits)
    step_fills 元组: (name, ys, color)
    """
    ch = (Kline()
          .add_xaxis(x)
          .add_yaxis("K线", k_data,
                     itemstyle_opts=opts.ItemStyleOpts(color=UP, color0=DOWN,
                                                       border_color=UP, border_color0=DOWN),
                     markline_opts=_vline_markline(vlines)))
    meta: List[Dict] = [{"name": "K线", "color": UP, "d": 2, "kind": "kline"}]
    series_y = [0]
    for name, ys, symbol, rotate, color, size, d, has_border in list(markers) + list(points):
        ch = ch.overlap(Scatter().add_xaxis(x).add_yaxis(
            name, ys, symbol=symbol, symbol_size=size, symbol_rotate=rotate or None, color=color,
            label_opts=_NO_LABEL,
            itemstyle_opts=opts.ItemStyleOpts(
                color=color,
                border_color="#FFFFFF" if has_border else None,
                border_width=1.2 if has_border else None)))
        meta.append({"name": name, "color": color, "d": d})
        series_y.append(0)
    for name, ys, color, width, d in lines:
        ch = ch.overlap(Line().add_xaxis(x).add_yaxis(
            name, ys, is_symbol_show=False, color=color,
            label_opts=_NO_LABEL,
            linestyle_opts=opts.LineStyleOpts(width=width, color=color),
            areastyle_opts=None))
        meta.append({"name": name, "color": color, "d": d})
        series_y.append(0)
    if step_fills:
        ch = ch.extend_axis(yaxis=opts.AxisOpts(type_="value", min_=0, max_=1, is_show=False,
                                                splitline_opts=opts.SplitLineOpts(is_show=False)))
        for name, ys, color in step_fills:
            ch = ch.overlap(Line().add_xaxis(x).add_yaxis(
                name, ys, yaxis_index=1, is_step=True, is_symbol_show=False, color=color,
                label_opts=_NO_LABEL,
                linestyle_opts=opts.LineStyleOpts(width=0, opacity=0),
                areastyle_opts=opts.AreaStyleOpts(color=color, opacity=1)))
            _step_end(ch, -1)
            meta.append({"name": name, "color": color, "d": 0})
            series_y.append(1)
    _finish_row(ch, legend_top, show_x)
    return {"chart": ch, "n_y": 2 if step_fills else 1, "meta": meta, "series_y": series_y}


def _row_factor(x: List[str], entries: List[tuple], legend_top: int, show_x: bool,
                vlines: Sequence[int] = (),
                legend_selected: Optional[Dict[str, bool]] = None) -> Dict:
    """因子行：多 series 阶梯/曲线 + 可选图例默认选中态（过滤默认隐藏、入场默认显示）

    entries 元组: (name, ys, color, is_step)
    开平仓竖虚线挂到首个"默认显示"的 series（过滤默认隐藏，若挂其上会随图例一起消失）。
    """
    ch = Line().add_xaxis(x)
    meta: List[Dict] = []
    series_y: List[int] = []
    # 竖虚线锚定 series：优先取默认显示（入场）的首个，全隐藏则回退第 0 个
    vline_anchor = 0
    if legend_selected:
        for s_idx, (name, *_rest) in enumerate(entries):
            if legend_selected.get(name, True):
                vline_anchor = s_idx
                break
    for s_idx, (name, ys, color, is_step) in enumerate(entries):
        ch = ch.add_yaxis(
            name, ys, is_step=is_step, is_symbol_show=False, color=color,
            label_opts=_NO_LABEL,
            linestyle_opts=opts.LineStyleOpts(width=0, opacity=0) if is_step
            else opts.LineStyleOpts(width=1.2, color=color, opacity=0.9),
            areastyle_opts=opts.AreaStyleOpts(color=color, opacity=0.18) if is_step else None,
            markline_opts=_vline_markline(vlines) if s_idx == vline_anchor else None)
        if is_step:
            _step_end(ch, -1)
        meta.append({"name": name, "color": color, "d": 0 if is_step else 4})
        series_y.append(0)
    _finish_row(ch, legend_top, show_x, legend_selected=legend_selected)
    return {"chart": ch, "n_y": 1, "meta": meta, "series_y": series_y}


def _exit_pos_overlay(fname: Optional[str], sd: Optional[Dict[str, Any]], df: pd.DataFrame,
                      direction_long: bool, open_offset: float,
                      color_iter) -> Tuple[List[tuple], List[tuple], List[Tuple[str, tuple]]]:
    """ExitPositions 因子（至多 1 个，基于持仓出场）数据 dict -> (K线叠加线, 出场圆点, 附加因子行)。

    price^signal_bool 画出出场圆点，其余 price^* 为 K 线叠加线（如移动止损带），
    非 price 组各生成一行（label 前缀因子函数名）。fname/sd 为空时返回三个空列表。
    """
    klines: List[tuple] = []
    points: List[tuple] = []
    rows: List[Tuple[str, tuple]] = []
    if not fname or not sd:
        return klines, points, rows
    func_name = fname.split("^", 1)[0]
    group_keys: Dict[str, List[str]] = {}
    for key in sd.keys():
        if key == "price^signal_bool":
            points.append((fname, _entry_exit_y(sd[key], df, direction_long, True, open_offset),
                           next(color_iter)))
        elif key.split("^")[0] == "price":
            klines.append((key, _py_floats(sd[key], 2), next(color_iter), 1.5, 2))
        else:
            group_keys.setdefault(key.split("^")[0], []).append(key)
    for fig_id, keys in group_keys.items():
        entries = []
        for key in keys:
            series = sd[key]
            if isinstance(series, (int, float)):
                entries.append((key, [float(series)] * len(df), next(color_iter), False))
            else:
                entries.append((key, _py_floats(series, 4), next(color_iter), False))
        rows.append((f"{func_name}:{fig_id}", tuple(entries)))
    return klines, points, rows


def _signal_points(pre: Sequence[Dict[str, Any]], stg_params: Dict[str, Any], df: pd.DataFrame,
                   direction_long: bool, open_offset: float, color_iter) -> List[tuple]:
    """EntrySignals（入场圆点，悬于下侧）与 ExitSignals（出场圆点，悬于上侧）的 price^signal_bool 序列"""
    points: List[tuple] = []
    for group_idx, names, is_exit in ((1, "EntrySignals", False), (2, "ExitSignals", True)):
        for fname in stg_params[names]:
            if fname not in ["is_true_signal", "is_false_signal",'is_use_filter_entry','is_use_filter_exit']:
                points.append((fname, _entry_exit_y(_bool_mask(pre[group_idx][fname]["price^signal_bool"]),
                                                    df, direction_long, is_exit, open_offset),
                               next(color_iter)))
    return points


# ==================== tooltip / 组装 ====================

# 聚合 tooltip：悬停任意行时按 dataIndex 从页面全局 option_ 读取所有 series 的原始值（零复制）。
# __GRID_ID__ / __META_JSON__ / __NAME_MAX__ 由 _assemble 用 Python 占位替换。
_AGG_HELPERS_JS = """
window.__SERIES_META = __META_JSON__;
window.__aggTooltip = function (params) {
  function f(x, d) { return (typeof x === 'number') ? x.toFixed(d == null ? 4 : d) : x; }
  try {
    if (!params || !params.length) { return ""; }
    var opt = window["option___GRID_ID__"];
    if (!opt || !opt.series) { return ""; }
    var di = params[0].dataIndex;
    if (di == null || di < 0) {
      var nm = (params[0].seriesName || params[0].name || '');
      return nm ? '<div style="font-size:12px;line-height:1.55;white-space:nowrap"><b>' + nm + '</b></div>' : '';
    }
    var label = (params[0].axisValue != null) ? params[0].axisValue : params[0].name;
    var html = ['<div style="font-size:12px;line-height:1.55;white-space:nowrap"><b>' + label + '</b> #' + di];
    for (var i = 0; i < window.__SERIES_META.length; i++) {
      var m = window.__SERIES_META[i];
      var disp = (m.name.length > __NAME_MAX__ + __NAME_TAIL__ + 1)
        ? m.name.slice(0, __NAME_MAX__) + '…' + m.name.slice(-__NAME_TAIL__) : m.name;
      var arr = opt.series[i] && opt.series[i].data;
      if (!arr || di >= arr.length) { continue; }
      var it = arr[di];
      if (it === null || it === undefined) { continue; }
      var v = (it.constructor === Array) ? it[it.length - 1] : it;
      if (v === null || v === undefined || (typeof v === 'number' && isNaN(v))) { continue; }
      var t;
      if (m.kind === 'kline' && it.length >= 4) {
        t = 'O ' + f(it[0], m.d) + ' | C ' + f(it[1], m.d) + ' | L ' + f(it[2], m.d) + ' | H ' + f(it[3], m.d);
      } else {
        t = f(v, m.d);
      }
      html.push('<div><span style="display:inline-block;width:8px;height:8px;margin-right:5px;'
        + 'border-radius:2px;background:' + m.color + '"></span>' + disp + ': <b>' + t + '</b></div>');
    }
    html.push('</div>');
    return html.join('');
  } catch (e) {
    var out = ['<div style="font-size:12px;line-height:1.55;white-space:nowrap"><b>'
      + (params && params[0] ? (params[0].axisValue || params[0].name || '') : '') + '</b>'];
    if (params) {
      for (var k = 0; k < params.length; k++) {
        var p = params[k];
        if (p && p.seriesName) { out.push('<div>' + p.seriesName + ': <b>' + p.value + '</b></div>'); }
      }
    }
    out.push('</div>');
    return out.join('');
  }
};
"""

# fl-table 为 pyecharts 表格模板硬编码的浅色样式，页尾注入 CSS 覆盖为暗色
_DARK_CSS_JS = (
    "document.head.insertAdjacentHTML('beforeend', '<style>"
    "body{background:#121212 !important;margin:0;}"
    ".fl-table{background:transparent !important;color:#E0E0E0 !important;border:none;}"
    ".fl-table td,.fl-table th{border-color:#333 !important;background:transparent !important;"
    "color:#E0E0E0 !important;font-size:11px;padding:2px 6px;white-space:nowrap;}"
    ".fl-table tr:nth-child(even){background:#1E1E1E !important;}"
    "</style>');"
)

# 量取表格实际高度，把图表容器精确设为"一屏-表格"，窗口缩放时同步 resize
_FIT_HEIGHT_JS = """
(function () {
  function fit() {
    var ds = document.querySelectorAll('.chart-container');
    if (ds.length < 2 || !window.echarts) { return; }
    var h = window.innerHeight - ds[0].offsetHeight - 30;
    if (h > 300) { ds[1].style.height = h + 'px'; }
    var inst = echarts.getInstanceByDom(ds[1]);
    if (inst) { inst.resize(); }
  }
  window.addEventListener('resize', fit);
  setTimeout(fit, 60);
})();
"""

# 因子组批量开关工具条：在"过滤/入场指标"行标题旁注入按钮组（1过滤/2过滤/1入场/...），
# 点按钮整组显隐（legendSelect/legendUnSelect 批量下发），单条 series 仍由图例精调。
# __GROUPS_JSON__ = {组前缀: [series名...]}，__BTN_TOP__ = 按钮条 top%（与该行标题同高）。
_FACTOR_GROUP_JS = """
window.__FACTOR_GROUPS = __GROUPS_JSON__;
(function () {
  function setup() {
    var ds = document.querySelectorAll('.chart-container');
    if (ds.length < 2 || !window.echarts) { return setTimeout(setup, 100); }
    var cont = ds[1];
    var inst = echarts.getInstanceByDom(cont);
    if (!inst) { return setTimeout(setup, 100); }
    if (document.getElementById('factorGroupBtns')) { return; }
    var bar = document.createElement('div');
    bar.id = 'factorGroupBtns';
    bar.style.cssText = 'position:absolute;z-index:20;left:14%;top:__BTN_TOP__%;'
      + 'display:flex;gap:4px;';
    Object.keys(window.__FACTOR_GROUPS).forEach(function (g) {
      var names = window.__FACTOR_GROUPS[g];
      var b = document.createElement('button');
      b.textContent = g;
      b.title = '整组切换 ' + names.length + ' 条指标（单条仍可点图例精调）';
      b.style.cssText = 'background:#1E1E1E;color:#E0E0E0;border:1px solid #333;border-radius:4px;'
        + 'padding:2px 8px;font-size:11px;cursor:pointer;';
      var on = names.some(function (n) {  // 初始态跟图例默认（入场=亮、过滤=暗）
        var sel = (inst.getOption().legend[0] || {}).selected || {};
        return sel[n] !== false;
      });
      function refresh() {
        b.style.background = on ? '#2f6fdb' : '#1E1E1E';
        b.style.borderColor = on ? '#2f6fdb' : '#333';
        b.style.color = on ? '#fff' : '#9aa0a6';
      }
      b.onclick = function () {
        on = !on;
        names.forEach(function (n) {
          inst.dispatchAction({type: on ? 'legendSelect' : 'legendUnSelect', name: n});
        });
        refresh();
      };
      refresh();
      bar.appendChild(b);
    });
    cont.style.position = 'relative';
    cont.appendChild(bar);
  }
  setTimeout(setup, 120);
})();
"""


def _assemble(specs: List[Dict[str, Any]]) -> Tuple[Grid, List[Dict]]:
    """按行规格构建 Grid（含全局 tooltip/axisPointer/dataZoom、行标题、聚合 tooltip JS）

    specs 元素: {"weight": int, "label": str, "build": Callable[[legend_top, show_x], RowDict]}
    """
    rects = _layout([s["weight"] for s in specs])
    n_rows = len(specs)
    g = Grid(init_opts=opts.InitOpts(width="100%", height=f"calc(100vh - {TABLE_RESERVE_PX}px)", bg_color=BG))
    alloc = _AxisAlloc()
    all_meta: List[Dict] = []
    titles = []
    for i, (spec, (top, hp)) in enumerate(zip(specs, rects)):
        row = spec["build"](f"{top:.2f}%", i == n_rows - 1)
        chart = row["chart"]
        _bind_axes(chart, alloc.take_x(), alloc.take_y(row["n_y"]), row["series_y"])
        if i == 0:  # Grid 只认第一个 add 的 chart 的全局配置：tooltip / axisPointer / dataZoom
            chart.set_global_opts(
                tooltip_opts=opts.TooltipOpts(
                    trigger="axis", axis_pointer_type=AXIS_POINTER_TYPE,
                    formatter=JsCode("__aggTooltip"),
                    background_color="rgba(30, 30, 30, 0.5)",
                    border_color="#444",
                    textstyle_opts=opts.TextStyleOpts(color=FG),
                    is_confine=True, transition_duration=0.1,
                    extra_css_text="max-height:60vh;overflow-y:auto;"),
                axispointer_opts=opts.AxisPointerOpts(
                    is_show=True, type_=AXIS_POINTER_TYPE, link=[{"xAxisIndex": "all"}]),
                datazoom_opts=[
                    opts.DataZoomOpts(type_="inside", xaxis_index=list(range(n_rows)),
                                      range_start=0, range_end=100, filter_mode="filter"),
                    opts.DataZoomOpts(type_="slider", xaxis_index=list(range(n_rows)),
                                      range_start=0, range_end=100, filter_mode="filter",
                                      pos_bottom="8px", height=22, is_show_data_shadow=False),
                ],
            )
        g.add(chart, grid_opts=opts.GridOpts(pos_left=POS_LEFT, pos_right=POS_RIGHT,
                                             pos_top=f"{top:.2f}%", height=f"{hp:.2f}%"),
              is_control_axis_index=True)
        all_meta.extend(row["meta"])
        titles.append(opts.TitleOpts(
            title=spec["label"], pos_left=POS_LEFT, pos_top=f"{max(top - GAP_PCT * 0.55, 0.3):.2f}%",
            title_textstyle_opts=opts.TextStyleOpts(color=FG, font_size=11)))
        # 指定 title_center 的行（过滤/入场合集行）：标题水平居中于图表中部
        if spec.get("title_center"):
            title_dicts_center = titles[-1].opts[0] if isinstance(titles[-1].opts, list) else titles[-1].opts
            title_dicts_center["left"] = "center"
    title_dicts: List[Dict] = []
    for t in titles:
        title_dicts.extend(t.opts if isinstance(t.opts, list) else [t.opts])
    g.options["title"] = title_dicts
    g.add_js_funcs(_AGG_HELPERS_JS
                   .replace("__GRID_ID__", g.chart_id)
                   .replace("__META_JSON__", _sj.dumps(all_meta, separators=(",", ":")))
                   .replace("__NAME_MAX__", str(LEGEND_NAME_MAX))
                   .replace("__NAME_TAIL__", str(LEGEND_NAME_TAIL)))
    return g, all_meta


# ==================== 落盘 ====================

# echarts.min.js 就绪判定缓存：{组根目录str: CDN_HOST或None}——同组多策略只判定一次
_JS_READY_CACHE: Dict[str, Optional[str]] = {}


def _ensure_echarts_js(outdir: Path) -> Optional[str]:
    """确保本地存在 echarts.min.js；返回 None 表示本地就绪，失败时返回在线 CDN 主机。结果按目录缓存。"""
    key = str(outdir)
    if key in _JS_READY_CACHE:
        return _JS_READY_CACHE[key]
    result = _ensure_echarts_js_uncached(outdir)
    _JS_READY_CACHE[key] = result
    return result


def _ensure_echarts_js_uncached(outdir: Path) -> Optional[str]:
    js = outdir / "static" / "echarts.min.js"
    if js.exists() and js.stat().st_size >= _MIN_JS_BYTES:
        return None
    js.parent.mkdir(parents=True, exist_ok=True)
    tmp = js.with_suffix(f".{os.getpid()}.tmp")
    for src in _LOCAL_JS_SOURCES:  # 复用仓库内已有副本
        if src.exists() and src.stat().st_size >= _MIN_JS_BYTES:
            shutil.copyfile(src, tmp)
            os.replace(tmp, js)
            return None
    for url in JS_URLS:
        for ctx in (None, ssl._create_unverified_context()):  # 刻意降级：仅下载 echarts.min.js 静态资源
            try:
                data = urllib.request.urlopen(url, timeout=30, context=ctx).read()
                if len(data) >= _MIN_JS_BYTES:
                    tmp.write_bytes(data)
                    os.replace(tmp, js)
                    return None
            except Exception:
                continue
    if tmp.exists():
        tmp.unlink()
    return CDN_HOST  # 全部失败：页面退化为在线 CDN 引用（需联网打开）


def _signal_param_of(stg_params: Dict[str, Any]) -> str:
    """策略全部因子（除因子函数名）的后缀参数组成，如 "50^300^0.5^True&59^24^SMA^59^2.1"。"""
    suffixes = []
    for group in ("EntryFilters", "EntrySignals", "ExitSignals", "ExitPositions"):
        for factor in stg_params.get(group, []):
            suffix = factor.split("^", 1)[1] if "^" in factor else ""
            suffixes.append(suffix)
    return "&".join(suffixes)


def _safe_base_name(code_id: str, frequency: str, direction: str,
                    stg_params: Dict[str, Any], stg_name: str = "") -> str:
    """策略短命名：{CODE_ID}_{FREQUENCY}_{direction}_{signal_param}（全空则回退策略名 md5 前缀）"""
    signal_param = _signal_param_of(stg_params)
    if not signal_param:
        signal_param = hashlib.md5(stg_name.encode("utf-8")).hexdigest()[:8]
    return f"{code_id}_{frequency}_{direction}_{signal_param}"


# ==================== 主图渲染 ====================

def _render_main(params: Dict[str, Any], shared: Dict[str, Any]) -> None:
    """渲染纯主图并落盘（v3 唯一的视图）：净值/回撤行 + K线行(标记/圆点/ExitPositions叠加) +
    底部「过滤/入场指标合集」行（每因子一条阶梯 series；过滤默认隐藏、入场默认显示，图例可切换）。

    失败时直接抛异常（由 _render_strategy 统一打印完整上下文 + traceback 并转错误串）。
    """
    t0 = time.perf_counter()
    stg = params["strategy_name"]
    stg_params = params["stg_params"]
    pre = [params["entry_filter"], params["entry_signals"], params["exit_signals"]]
    df = params["market_data"]
    x, k_data = shared["x"], shared["k_data"]
    direction_long = stg_params["Direction"] == "long"
    exit_fname = stg_params["ExitPositions"][0] if stg_params["ExitPositions"] else None
    exit_sd = params["exit_position"].get(exit_fname) if exit_fname else None

    # 信号竖虚线：Entry/Exit/ExitPositions 触发点并集（仅 K 线行）
    vmask = np.zeros(len(df), dtype=bool)
    for g, names in ((1, stg_params["EntrySignals"]), (2, stg_params["ExitSignals"])):
        for fname in names:
            if fname not in ['is_true_signal','is_use_filter_entry','is_use_filter_exit', "is_false_signal"]:
                vmask |= _bool_mask(pre[g][fname]["price^signal_bool"])
    if exit_sd is not None:
        vmask |= _bool_mask(exit_sd["price^signal_bool"])
    vlines = [int(i) for i in np.flatnonzero(vmask)]

    # K 线行：开平仓标记 + Entry/Exit 圆点 + ExitPositions 叠加线/圆点 + all_filters 交集
    color_iter = cycle(PALETTE)
    points = _signal_points(pre, stg_params, df, direction_long, shared["open_offset"], color_iter)
    klines: List[tuple] = []
    ep_klines, ep_points, ep_rows = _exit_pos_overlay(exit_fname, exit_sd, df, direction_long,
                                                      shared["open_offset"], color_iter)
    points.extend(ep_points)
    klines.extend(ep_klines)
    # ExitSignals 因子的非 price^signal_bool 指标列：overlap 叠加到 K 线行（默认显示）。
    # nan 一律不转换、保留 null（断线，nan 处无任何标记）：bool 列也走 float 路径而非 0 阶梯。
    exit_names = [n for n in stg_params["ExitSignals"]
                  if n not in ['is_true_signal', 'is_use_filter_entry', 'is_use_filter_exit', "is_false_signal"]]
    exit_multi = len(exit_names) > 1  # 多出场因子时加序号前缀（1出场/2出场）
    # for fi, fname in enumerate(exit_names, start=1):
    for fi, fname in enumerate([], start=1):
        sd_ex = pre[2].get(fname) or {}
        for key, series in sd_ex.items():
            if key == "price^signal_bool":  # 已画出场圆点，不重复
                continue
            name = f"{f'{fi}出场:' if exit_multi else '出场:'}{fname}:{key}"
            color = next(color_iter)
            if isinstance(series, (int, float)):  # 标量参数 -> 常数线
                klines.append((name, [float(series)] * len(df), color, 1.5, 2))
            else:  # 数值/bool 列统一 float：nan 保留为 null（断线，无标记，不转 0）
                klines.append((name, _py_floats(np.asarray(series, dtype=float), 2), color, 1.5, 2))
    step_fills: List[tuple] = []
    if shared["filters_fill"]:
        step_fills.append(shared["filters_fill"])
    points_t = tuple((n, y, "circle", 0, c, 8, 2, False) for n, y, c in points)  # 圆点无边框
    specs: List[Dict[str, Any]] = [
        {"weight": ROW_WEIGHTS["net"], "label": "累计净值 / 最大回撤",
         "build": lambda lt, sx, _v=tuple(shared["pos_vlines"]):
                  _row_net_dd(x, shared["jz"], shared["dd"], shared["dd_min"], lt, sx, vlines=list(_v),
                              trade_areas=tuple(shared["trade_areas"]))},
        {"weight": ROW_WEIGHTS["kline"], "label": "价格与交易信号",
         "build": lambda lt, sx, _m=tuple(shared["trade_markers"]), _p=points_t, _l=tuple(klines),
                         _f=tuple(step_fills), _v=tuple(vlines):
                  _row_kline(x, k_data, list(_m), list(_p), list(_l), list(_f), lt, sx, vlines=list(_v))},
    ]

    # 底部行：过滤 + 入场指标合集——每个因子的全部指标子键（除 price 组，其挂在 K 线行）各一条
    # series（bool→×行内序号阶梯 / 数值→普通线 / 标量→常数线），多过滤/多入场取全部并集；
    # 入场指标默认显示、过滤指标默认隐藏（图例点选切换）。
    entries: List[tuple] = []
    legend_selected: Dict[str, bool] = {}
    bool_seq = 0
    for group_idx, tag, names, default_on in (
            (0, "过滤", stg_params["EntryFilters"], False),
            (1, "入场", [n for n in stg_params["EntrySignals"]
                         if n not in ['is_true_signal', 'is_use_filter_entry', 'is_use_filter_exit', "is_false_signal"]], True)):
        multi = len(names) > 1  # 多过滤/多入场时加序号前缀区分（1过滤/2过滤、1入场/2入场）
        for fi, fname in enumerate(names, start=1):
            sd = pre[group_idx].get(fname) or {}
            for key, series in sd.items():
                if key.split("^")[0] == "price":  # price 组挂 K 线行，不进指标行
                    continue
                name = f"{f'{fi}{tag}:' if multi else f'{tag}:'}{fname}:{key}"
                color = next(color_iter)
                if isinstance(series, (int, float)):  # 标量参数 -> 常数线
                    entries.append((name, [float(series)] * len(df), color, False))
                elif isinstance(series, np.ndarray) and series.dtype == bool:
                    bool_seq += 1  # ×行内序号分离多个 bool 的阶梯平台
                    entries.append((name, _bool_list(series, bool_seq), color, True))
                else:
                    entries.append((name, _py_floats(series, 4), color, False))
                legend_selected[name] = default_on
    if entries:
        specs.append({"weight": ROW_WEIGHTS["factor"], "label": "过滤/入场指标", "title_center": True,
                      "build": lambda lt, sx, _e=tuple(entries), _s=dict(legend_selected),
                               _v=tuple(shared["pos_vlines"]):
                               _row_factor(x, list(_e), lt, sx, vlines=list(_v), legend_selected=_s)})

    for label, row_entries in ep_rows:  # ExitPositions 因子的非 price 组附加行
        specs.append({"weight": ROW_WEIGHTS["factor"], "label": label,
                      "build": lambda lt, sx, _e=row_entries:
                               _row_factor(x, list(_e), lt, sx)})

    grid, _all_meta = _assemble(specs)

    # 逗号后多个空格宽的间隔：连续 ASCII 空格会被 HTML 折叠成一个，用 chr(160)（不折叠）补足
    sep = ", " + chr(160) * 5
    title = (f"CODE_ID: {params['code_id']}{sep}Frequency: {params['frequency']}{sep}"
             f"DirectionLong: {direction_long}{sep}StrategyName: {stg}")
    table = _metrics_table(params["metrics"], title)

    out_path = Path(params["output_path"])
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cdn_host = _ensure_echarts_js(out_dir.parent)  # echarts.min.js 组内共享一份（组根/static/）
    page = Page(page_title=stg[:60], page_border_color=BG, is_remove_br=True,
                js_host=cdn_host or "../static/")
    page.add(table, grid)
    page.add_js_funcs(_DARK_CSS_JS, _FIT_HEIGHT_JS)
    if entries:  # 因子组批量开关工具条：按 series 名首段（1过滤/2过滤/1入场/...）聚合
        groups: Dict[str, List[str]] = {}
        for name, *_ in entries:
            groups.setdefault(name.split(":", 1)[0], []).append(name)
        btn_top = max(_layout([s["weight"] for s in specs])[-1][0] - GAP_PCT * 0.55, 0.3)
        page.add_js_funcs(_FACTOR_GROUP_JS
                          .replace("__GROUPS_JSON__", _sj.dumps(groups, ensure_ascii=False,
                                                                separators=(",", ":")))
                          .replace("__BTN_TOP__", f"{btn_top:.2f}"))
    page.render(str(out_path))
    _log(f"{stg} 主图 | {out_path.name} | {out_path.stat().st_size / 1024:.0f}KB | "
         f"{time.perf_counter() - t0:.1f}s | {out_path}")


def _render_strategy(params: Dict[str, Any]) -> Tuple[str, str]:
    """为一个策略渲染纯主图页面（index.html 即主图，无选择器/无因子图）。

    params: {strategy_name, stg_params, metrics, signal_series, jz_series,
             market_data, entry_filter, entry_signals, exit_signals, exit_position,
             code_id, frequency,
             output_dir(必传，策略落盘目录，由组流程 _plan_strategy_dirs 统一命名),
             save_plot_dir(非空=保存模式静默；空=浏览模式),
             open_browser(是否弹浏览器，缺省随 save_plot_dir 为空而开启)}

    Returns:
        (策略名, 错误信息)；成功时错误信息为空字符串。
    """
    stg_name = params["strategy_name"]
    try:
        stg_params = params["stg_params"]
        pre = [params["entry_filter"], params["entry_signals"], params["exit_signals"]]
        df = params["market_data"]
        signal_series = np.asarray(params["signal_series"])  # 持仓信号序列（1=多, -1=空, 0=空仓）

        # 跨视图共享数据只算一次
        prev_signal = np.concatenate([[0], signal_series[:-1]])  # 前移一位（等效 Series.shift()，首位补 0）
        long_signals = (signal_series == 1) & (prev_signal != 1)
        short_signals = (signal_series == -1) & (prev_signal != -1)
        close_long_signals = (signal_series == 0) & (prev_signal == 1)
        close_short_signals = (signal_series == 0) & (prev_signal == -1)
        long_or_close_short = long_signals | close_short_signals
        short_or_close_long = short_signals | close_long_signals
        x, k_data = _xy_data(df)
        x = _extend_future_x(x)  # 时间轴向未来延伸空白段：曲线原末端收笔
        open_offset = (df["high"] - df["low"]).mean() * 3.5  # K 线平均波幅，标记悬空在外侧
        trade_markers = [
            ("看多", _marker_y(long_or_close_short, df["low"], -open_offset), MARKER_TRIANGLE_UP, 0, COLOR_LONG, 12, 2, True),
            ("看空", _marker_y(short_or_close_long, df["high"], open_offset), MARKER_TRIANGLE_DOWN, 0, COLOR_SHORT, 12, 2, True),
        ]
        # 全部 EntryFilters 信号区间的交集（逐 bar 逻辑与；_bool_mask 统一缺失值语义：None/nan 按 False）
        filters_fill = None
        if stg_params["EntryFilters"]:
            inter = _bool_mask(pre[0][stg_params["EntryFilters"][0]]["price^signal_bool"])
            for fname in stg_params["EntryFilters"][1:]:
                inter &= _bool_mask(pre[0][fname]["price^signal_bool"])
            filters_fill = ("all_filters 交集", _bool_list(inter), FILTER_FILL)
        # 最大回撤序列与副轴下界：相对历史净值峰值的回撤，<=0 悬垂绘制；无回撤时回退 -0.05 防退化轴
        jz_arr = np.asarray(params["jz_series"], dtype=float)
        peak = pd.Series(jz_arr).cummax().to_numpy()
        dd_neg = jz_arr / np.where(peak > 0, peak, np.nan) - 1.0
        finite = dd_neg[np.isfinite(dd_neg)]
        depth = float(-finite.min()) if finite.size else 0.0
        pos_vlines = [int(i) for i in np.flatnonzero(
            long_signals | short_signals | close_long_signals | close_short_signals)]
        # 每笔交易的持仓区间 [(起bar, 止bar, 方向)]：净值行 markArea 背景色用（开仓bar 至 平仓bar）
        # 持仓序列可能混入 NaN（上游转换产物）：先归零（视为空仓）再提区间
        pos_arr = np.nan_to_num(np.asarray(signal_series, dtype=float), nan=0.0)
        trade_areas: List[Tuple[int, int, int]] = []
        seg_start: Optional[int] = None
        seg_dir = 0
        for i, v in enumerate(pos_arr):
            if v != 0 and seg_start is None:
                seg_start, seg_dir = i, int(np.sign(v))
            elif v == 0 and seg_start is not None:
                trade_areas.append((seg_start, i - 1, seg_dir))
                seg_start = None
        if seg_start is not None:  # 收盘仍持仓：区间到最后一根 bar
            trade_areas.append((seg_start, len(pos_arr) - 1, seg_dir))
        shared = {"x": x, "k_data": k_data, "open_offset": open_offset,
                  "trade_markers": trade_markers, "filters_fill": filters_fill,
                  "jz": _py_floats(params["jz_series"]),
                  "pos_vlines": pos_vlines, "trade_areas": trade_areas,
                  "dd": _py_floats(dd_neg, 4), "dd_min": -max(depth, 0.05)}

        strategy_dir = Path(params["output_dir"])  # 必传
        strategy_dir.mkdir(parents=True, exist_ok=True)
        out_path = strategy_dir / "index.html"  # index.html 即主图（无选择器外壳）

        t_stg = time.perf_counter()
        try:
            _render_main(dict(params, output_path=str(out_path)), shared)
        except Exception:
            _log(f"错误 >>> 策略: {stg_name} | 视图: 主图 | 路径: {out_path}")
            _log(traceback.format_exc())
            return stg_name, traceback.format_exc()
        _log(f"策略完成: {stg_name} | 总耗时 {time.perf_counter() - t_stg:.1f}s | 目录: {strategy_dir}")

        if params.get("open_browser", not params.get("save_plot_dir", "")):
            webbrowser.open(out_path.as_uri())
        return stg_name, ""
    except Exception:
        _log(f"错误 >>> 策略: {stg_name} | 阶段: 共享数据准备")
        _log(traceback.format_exc())
        return stg_name, traceback.format_exc()


# ==================== 策略组（类别）入口页 ====================

def _sanitize_name(name: str) -> str:
    """文件名/目录名净化：字母数字、下划线、连字符以外的字符替换为 _。"""
    return "".join(c if (c.isalnum() or c in "_-") else "_" for c in name)


def _group_dir_name(category_name: str) -> str:
    """类别目录名：净化 + 去首尾下划线 + 截断到 60 字符。同名类别重复运行命中同一目录（确定性）。"""
    return _sanitize_name(category_name.strip()).strip("_")[:60] or "group"


def _plan_strategy_dirs(group_dir: Path,
                        params_list: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Path]]:
    """确定各策略在 group_dir 下的子目录（组流程唯一的目录命名实现）。

    目录名为短命名 {CODE_ID}_{FREQUENCY}_{direction}_{signal_param}；同名目录已存在时
    插入策略名 md5 前 8 位消歧；同策略重复运行命中同一目录、覆盖自身上次输出（确定性）。
    """
    claimed: set = set()
    plans: List[Tuple[Dict[str, Any], Path]] = []
    for p in params_list:
        stg_params = p["stg_params"]
        stg_name = p["strategy_name"]
        direction = stg_params.get("Direction", "long")
        plain = group_dir / _safe_base_name(p.get("code_id", "CODE"), p.get("frequency", "FREQ"),
                                            direction, stg_params, stg_name)
        if plain.exists() or plain.name in claimed:
            root, ext = os.path.splitext(str(plain))
            final = Path(f"{root}_{hashlib.md5(stg_name.encode('utf-8')).hexdigest()[:8]}{ext}")
        else:
            final = plain
        claimed.add(final.name)
        plans.append((p, final))
    return plans


_GROUP_PAGE_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>策略组 | __TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; background: #121212; color: #E0E0E0;
    font-family: 'Microsoft YaHei', sans-serif; overflow: hidden; }
  body { display: flex; flex-direction: column; }
  #top { flex: none; max-height: 35%; overflow-y: auto; background: #161616;
    border-bottom: 1px solid #333; padding: 6px 10px 4px; box-sizing: border-box; }
  .row { display: flex; align-items: center; gap: 8px; margin: 3px 0; }
  .cat { flex: none; max-width: 320px; font-size: 13px; font-weight: bold;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .tag { flex: none; font-size: 12px; color: #9aa0a6; }
  .btns { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; min-width: 0; }
  button { background: #1E1E1E; color: #E0E0E0; border: 1px solid #333; border-radius: 4px;
    padding: 5px 12px; font-size: 12px; cursor: pointer; max-width: 360px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  button:hover { background: #2a2a2a; }
  button.active { background: #2f6fdb; border-color: #2f6fdb; color: #fff; }
  #view { flex: 1; min-height: 0; width: 100%; border: none; background: #121212; }
</style>
</head>
<body>
<div id="top">
  <div class="row"><span class="cat" title="__TITLE__">__TITLE__</span></div>
  <div class="row"><span class="tag">策略</span><span id="stgBtns" class="btns"></span></div>
</div>
<iframe id="view"></iframe>
<script>
var GROUP = __DATA__;
var stgBtns = document.getElementById('stgBtns');
var frame = document.getElementById('view');

function mkBtn(text) {
  var b = document.createElement('button');
  b.textContent = text;
  b.title = text;
  return b;
}

function showStrategy(idx) {  // 点击策略按钮直开其主图（index.html 即主图）
  var bs = stgBtns.querySelectorAll('button');
  for (var k = 0; k < bs.length; k++) { bs[k].classList.toggle('active', k === idx); }
  frame.src = encodeURI(GROUP[idx].dir + '/index.html');
}

for (var i = 0; i < GROUP.length; i++) {
  var b = mkBtn(GROUP[i].label || GROUP[i].name);  // 按钮显示因子后缀参数，无则回退策略名
  b.title = GROUP[i].name;                         // 悬停显示完整策略名
  b.onclick = (function (idx) { return function () { showStrategy(idx); }; })(i);
  stgBtns.appendChild(b);
}
showStrategy(0);
</script>
</body>
</html>
"""


def _group_page_name(params_list: List[Dict[str, Any]]) -> str:
    """组入口页文件名：{CODE_ID}_{FREQUENCY}_{direction}.html（方向取组内去重列表）。"""
    first = params_list[0]
    code_id = _sanitize_name(str(first.get("code_id", "CODE"))) or "NA"
    frequency = _sanitize_name(str(first.get("frequency", "FREQ"))) or "NA"
    directions: List[str] = []
    for p in params_list:
        d = _sanitize_name(str(p.get("stg_params", {}).get("Direction", "long"))) or "NA"
        if d not in directions:
            directions.append(d)
    return f"{code_id}_{frequency}_{'-'.join(directions)}.html"


def _write_group_page(group_dir: Path, category_name: str, entries: List[Dict[str, Any]],
                      page_name: str) -> None:
    """生成策略组入口页：顶部（类别名 + 策略按钮行）+ iframe 内容区（点击策略直开其主图）。

    entries 元素: {"name": 策略名, "label": 策略按钮显示名（因子后缀参数）, "dir": 策略子目录名}
    """
    page_title = _html.escape(category_name[:80], quote=True)
    # 先替换 __TITLE__ 再替换 __DATA__：策略名理论上可能含占位符字样，保证不再被二次替换
    data_json = (_sj.dumps(entries, ensure_ascii=False, separators=(",", ":"))
                 .replace("</", "<\\/"))  # 防策略名含 </script> 提前闭合脚本块
    html_text = (_GROUP_PAGE_TEMPLATE
                 .replace("__TITLE__", page_title)
                 .replace("__DATA__", data_json))
    (group_dir / page_name).write_text(html_text, encoding="utf-8")


def render_strategy_group_with_selector(params_list: List[Dict[str, Any]],
                                        category_name: str = "策略组",
                                        save_plot_dir: str = "") -> List[Tuple[str, str]]:
    """为一个类别（多个策略）渲染纯主图页面 + 组入口页。

    逐策略调用 _render_strategy 落盘其主图（{策略子目录}/index.html），再生成组入口页
    {CODE_ID}_{FREQUENCY}_{direction}.html（点击策略按钮 iframe 直开其主图）。
    目录：save_plot_dir 非空=保存模式（静默落盘），空=浏览模式（写系统临时目录，仅弹组入口页）。
    渲染失败的策略不进入入口页。

    params_list 元素与 _render_strategy 的 params 一致。

    Returns:
        [(策略名, 错误信息), ...]（顺序同 params_list；成功时错误信息为空字符串）。
    """
    results: List[Tuple[str, str]] = []
    if not params_list:
        return results

    if save_plot_dir:
        base = Path(save_plot_dir)
    else:
        base = Path(tempfile.gettempdir()) / "quick_backtest_echarts"
    group_dir = base / _group_dir_name(category_name)
    group_dir.mkdir(parents=True, exist_ok=True)

    plans = _plan_strategy_dirs(group_dir, params_list)
    t_grp = time.perf_counter()
    entries: List[Dict[str, Any]] = []
    for p, strategy_dir in plans:
        stg_name = p["strategy_name"]
        _, err = _render_strategy(
            dict(p, output_dir=str(strategy_dir), save_plot_dir=save_plot_dir,
                 open_browser=False))  # 浏览模式只弹组入口页，不逐策略弹窗
        if err:
            results.append((stg_name, err))
            continue
        entries.append({"name": stg_name,
                        "label": _signal_param_of(p["stg_params"]) or stg_name,  # 按钮显示名（无后缀参数回退策略名）
                        "dir": strategy_dir.name})
        results.append((stg_name, ""))

    page_name = ""
    if entries:
        page_name = _group_page_name(params_list)
        _write_group_page(group_dir, category_name, entries, page_name)
        if not save_plot_dir:
            webbrowser.open((group_dir / page_name).as_uri())
    n_ok = len(entries)
    n_err = len(results) - n_ok
    _log(f"组完成: {category_name} | 策略 {n_ok}/{len(results)} 成功"
         + (f" | 失败 {n_err}: {[n for n, e in results if e]}" if n_err else "")
         + f" | 入口页: {group_dir / (page_name if entries else '(无,全部失败)')}"
         + f" | 总耗时 {time.perf_counter() - t_grp:.1f}s")

    return results


def get_decode_parame(p):
    if isinstance(p, str):
        enf, ens, exs, exp, direction = p.split('&')
        enf = [i for i in enf.split('|') if i != ""]
        ens = [i for i in ens.split('|') if i != ""]
        exs = [i for i in exs.split('|') if i != ""]
        exp = [i for i in exp.split('|') if i != ""]
        s_name = p
    else:
        enf = p.get("EntryFilters", [])
        ens = p.get("EntrySignals", [])
        exs = p.get("ExitSignals", [])
        exp = p.get("ExitPositions", [])
        direction = p.get("Direction")
        s_name = f"{'|'.join(enf)}&{'|'.join(ens)}&{'|'.join(exs)}&{'|'.join(exp)}&{direction}"
    if direction not in ["long", "short","both"]:
        raise ValueError("direction 必须为 long 或 short 或 both")

    stg_decode_dict = {"StrategyName": s_name, "EntryFilters": enf, "EntrySignals": ens, "ExitSignals": exs,
                           "ExitPositions": exp, "Direction": direction}
    return stg_decode_dict


def render_strategy_group(all_stg_result: Dict[str, Dict[str, Any]], category_name: str, output_dir: str) -> Tuple[str, List[Tuple[str, str]]]:
        """为一个类别（多个策略）渲染纯主图组网页（输入为 run_multi_strategy 的回测结果）。

        输入为 策略名 → 回测产物字典，逐策略组装轻量 params 交给组渲染器
        （内部已按策略隔离异常并回传逐策略错误信息）。
        output_dir 非空为保存模式（静默落盘），空为浏览模式（临时目录 + 弹组入口页）。

        Returns:
            (类别名, [(策略名, 错误信息), ...]（顺序同 all_stg_result；成功时错误信息为空字符串）。
        """
        stg_names = list(all_stg_result.keys())
        try:
            params_list: List[Dict[str, Any]] = [
                {**stg_result, **{"stg_params": get_decode_parame(stg_name)} }
                for stg_name, stg_result in all_stg_result.items()]

            return category_name, render_strategy_group_with_selector(
                params_list, category_name=category_name, save_plot_dir=output_dir)

        except Exception:  # 组渲染器自身异常（内部已按策略隔离，此处兜底）：整组报同一错误
            err = traceback.format_exc()
            _log(f"错误 >>> 组: {category_name} | 阶段: params组装")
            _log(err)
            return category_name, [(n, err) for n in stg_names]

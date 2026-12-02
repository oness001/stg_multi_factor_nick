# -*- coding: utf-8 -*-
"""
策略池 净值 / 持仓 可视化
画布: 宽 2000px, 最小高 1200px
布局:
  div1 (左右 2% 空余)
    图1 净值 (benchmark 同轴) 高 800px
    图2 持仓 (独立 y 轴)       高 400px   -> 图1:图2 = 2:1
    两图在同一个 Grid 内，共用一条 dataZoom（xaxis_index=[0,1]）
  div2 (左右 2% 空余, 高 600px, 内部滚动)
    div21 (0.8): 统计表1 + 映射表2 纵向挨个排
    div22 (0.2): 文字区(独立背景)
  间距 30px
"""
import os
import shutil
import ssl
import urllib.request
from itertools import cycle
from pathlib import Path
from pickle import FALSE
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import simplejson as _sj

from pyecharts import options as opts
from pyecharts.charts import Grid, Line
from pyecharts.charts.base import Base as _PBase, default as _pdefault
from pyecharts.commons import utils as _putils
from pyecharts.commons.utils import JsCode

# ==================== Pandas 显示配置 ====================
pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 10000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)


# ==================== 紧凑 JSON 补丁 ====================
def _compact_dump(self):
    return _putils.replace_placeholder(
        _sj.dumps(self.get_options(), default=_pdefault, ignore_nan=True,
                  separators=(",", ":")))


_PBase.dump_options = _compact_dump


# ==================== 画布 / 布局参数 ====================
PAGE_W, PAGE_H   = 2500, 1000
SIDE_PAD_PCT     = 0.02
FIG1_H, FIG2_H   = 800, 400          # 2:1
DIV2_H           = 600
GAP_H            = 30


# ==================== 常量 ====================
SCRIPT_DIR = Path(__file__).resolve().parent
CDN_HOST = "https://assets.pyecharts.org/assets/v5/"
JS_URLS = [
    CDN_HOST + "echarts.min.js",
    "https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js",
    "https://cdnjs.cloudflare.com/ajax/libs/echarts/5.4.3/echarts.min.js",
    "https://cdn.bootcdn.net/ajax/libs/echarts/5.4.3/echarts.min.js",
]
_LOCAL_JS_SOURCES = [SCRIPT_DIR / "factor" / "echarts_save" / "static" / "echarts.min.js"]
_MIN_JS_BYTES = 100_000

BG, PANEL, FG = "#121212", "#1E1E1E", "#E0E0E0"
GRID_LINE = "rgba(224, 224, 224, 0.15)"
COLOR_LONG = "#00E676"
POS_FILL = "rgba(0, 255, 0, 0.2)"
PALETTE = ["#4992ff", "#7cffb2", "#fddd60", "#ff6e76", "#58d9f9", "#05c091", "#8d48e3", "#dd79ff"]

SHARE_COLUMNS = {"candle_begin_time", "open", "high", "low", "close", "volume"}
BENCH_NAME = "benchmark"
CLOSE_COLOR = "#FF8F00"
JZ_LINE_OPACITY = 0.55
MEAN_COLOR = "#FFFFFF"
MEAN_WIDTH = 2.5
BENCH_WIDTH = 2.0
TOOLTIP_BG = "rgba(30, 30, 30, 0.5)"
LEGEND_NAME_MAX = 18
X_FMT = "%y-%m-%d %H:%M"
POS_LEFT, POS_RIGHT = "14%", "6%"
TOP_PCT, GAP_PCT, ZOOM_PCT = 2.0, 2.2, 8.5

_LEGEND_FORMATTER = JsCode(
    "function(name){return name.length > %d ? name.slice(0, %d) + '…' : name;}"
    % (LEGEND_NAME_MAX, LEGEND_NAME_MAX - 1))


# ==================== 布局 / 轴 ====================
class _AxisAlloc:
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


def _layout(weights: List[int]) -> List[tuple]:
    usable = 100.0 - TOP_PCT - ZOOM_PCT - GAP_PCT * (len(weights) - 1)
    total_w = sum(weights)
    rects = []
    top = TOP_PCT
    for w in weights:
        hp = usable * w / total_w
        rects.append((top, hp))
        top += hp + GAP_PCT
    return rects


def _bind_axes(chart, gx: int, gy_base: int, series_y: Sequence[int]) -> None:
    for s, local_y in zip(chart.options.get("series", []), series_y):
        s["xAxisIndex"] = gx
        s["yAxisIndex"] = gy_base + local_y


def _xaxis_opts(show_labels: bool) -> opts.AxisOpts:
    return opts.AxisOpts(
        type_="category",
        boundary_gap=True,
        axislabel_opts=opts.LabelOpts(is_show=show_labels, color=FG, font_size=10),
        axisline_opts=opts.AxisLineOpts(linestyle_opts=opts.LineStyleOpts(color=FG, opacity=0.4)),
        splitline_opts=opts.SplitLineOpts(is_show=False),
    )


def _yaxis_opts() -> opts.AxisOpts:
    return opts.AxisOpts(
        type_="value",
        is_scale=True,
        axislabel_opts=opts.LabelOpts(color=FG, font_size=10),
        axisline_opts=opts.AxisLineOpts(is_show=False),
        splitline_opts=opts.SplitLineOpts(is_show=True,
                                          linestyle_opts=opts.LineStyleOpts(color=GRID_LINE)),
    )


def _legend_left(legend_top: str) -> opts.LegendOpts:
    return opts.LegendOpts(
        orient="vertical", type_="scroll", pos_left="0.5%", pos_top=legend_top,
        textstyle_opts=opts.TextStyleOpts(color=FG, font_size=10),
    )


def _set_row_global_opts(ch, legend_top: str, show_x: bool) -> None:
    ch.set_global_opts(
        xaxis_opts=_xaxis_opts(show_x),
        yaxis_opts=_yaxis_opts(),
        legend_opts=_legend_left(legend_top),
    )
    for item in ch.options.get("legend") or []:
        item["formatter"] = _LEGEND_FORMATTER


def _step_end(chart, series_idx: int) -> None:
    chart.options["series"][series_idx]["step"] = "end"


# ==================== echarts.min.js 落盘 ====================
def _ensure_echarts_js(outdir: Path) -> Optional[str]:
    js = outdir / "static" / "echarts.min.js"
    if js.exists() and js.stat().st_size >= _MIN_JS_BYTES:
        return None
    js.parent.mkdir(parents=True, exist_ok=True)
    tmp = js.with_suffix(f".{os.getpid()}.tmp")
    for src in _LOCAL_JS_SOURCES:
        if src.exists() and src.stat().st_size >= _MIN_JS_BYTES:
            shutil.copyfile(src, tmp)
            os.replace(tmp, js)
            return None
    for url in JS_URLS:
        for ctx in (None, ssl._create_unverified_context()):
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
    return CDN_HOST


# ==================== tooltip JS ====================
_AGG_HELPERS_JS = """
window.__SERIES_META = __META_JSON__;
window.__aggTooltip = function (params) {
  function f(x, d) { return (typeof x === 'number') ? x.toFixed(d == null ? 4 : d) : x; }
  try {
    if (!params || !params.length) { return ""; }
    var opt = window["option___GRID_ID__"];
    if (!opt || !opt.series) { return ""; }
    var di = params[0].dataIndex;
    var label = (params[0].axisValue != null) ? params[0].axisValue : params[0].name;
    var html = ['<div style="font-size:12px;line-height:1.55;white-space:nowrap"><b>' + label + '</b> #' + di];
    for (var i = 0; i < window.__SERIES_META.length; i++) {
      var m = window.__SERIES_META[i];
      var arr = opt.series[i] && opt.series[i].data;
      if (!arr || di >= arr.length) { continue; }
      var it = arr[di];
      if (it === null || it === undefined) { continue; }
      var v = (it.constructor === Array) ? it[it.length - 1] : it;
      if (v === null || v === undefined || (typeof v === 'number' && isNaN(v))) { continue; }
      html.push('<div><span style="display:inline-block;width:8px;height:8px;margin-right:5px;'
        + 'border-radius:2px;background:' + m.color + '"></span>' + m.name + ': <b>' + f(v, m.d) + '</b></div>');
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


# ==================== 数据准备 ====================
def _time_labels(df: pd.DataFrame) -> List[str]:
    t = df["candle_begin_time"] if "candle_begin_time" in df.columns else df.index.to_series()
    try:
        return pd.to_datetime(t).dt.strftime(X_FMT).tolist()
    except (TypeError, ValueError):
        return t.astype(str).tolist()


def _py_floats(arr, digits: int = 6) -> List[Optional[float]]:
    return [None if not np.isfinite(v) else round(float(v), digits)
            for v in np.asarray(arr, dtype=float)]


def _normalized_bench(close: pd.Series) -> Optional[List[Optional[float]]]:
    s = pd.to_numeric(close, errors="coerce")
    valid = s.dropna()
    if valid.empty or float(valid.iloc[0]) == 0:
        return None
    return _py_floats(s / float(valid.iloc[0]))


def _prepare(jz_df: pd.DataFrame, pos_df: pd.DataFrame) -> Dict[str, Any]:
    if len(jz_df) != len(pos_df):
        raise ValueError(f"jz_df 与 pos_df 行数不一致: {len(jz_df)} vs {len(pos_df)}")
    jz_columns = [c for c in jz_df.columns if c not in SHARE_COLUMNS]
    pos_columns = [c for c in pos_df.columns if c not in SHARE_COLUMNS]
    jz_df[jz_columns] = jz_df[jz_columns].apply( lambda v: v if np.mean(v) != 0 else np.ones_like(v))
    if not jz_columns:
        raise ValueError("jz_df 中未找到策略净值列")
    return {
        "x": _time_labels(jz_df),
        "jz_columns": jz_columns,
        "jz_ys": {c: _py_floats(jz_df[c]) for c in jz_columns},
        "mean_jz": _py_floats(jz_df[jz_columns].astype(float).mean(axis=1).ffill().fillna(1),5),
        "bench": _normalized_bench(jz_df["close"]) if "close" in jz_df.columns else None,
        "total_pos": _py_floats(pos_df[pos_columns].astype(float).sum(axis=1).ffill().fillna(0), 2),
    }


# ==================== 图1：净值 ====================
def _row_jz(x, d, legend_top, show_x) -> Dict:
    ch = Line().add_xaxis(x)
    meta: List[Dict] = []
    series_y: List[int] = []
    color_iter = cycle(PALETTE)

    for c in d["jz_columns"]:
        color = next(color_iter)
        ch = ch.add_yaxis(c, d["jz_ys"][c], is_symbol_show=False, color=color,
                          linestyle_opts=opts.LineStyleOpts(width=1, color=color, opacity=JZ_LINE_OPACITY),
                          areastyle_opts=None)
        meta.append({"name": str(c)[:10] + str(c)[-10:], "color": color, "d": 4})
        series_y.append(0)

    ch = ch.add_yaxis("mean", d["mean_jz"], is_symbol_show=False, color=MEAN_COLOR,
                      linestyle_opts=opts.LineStyleOpts(width=MEAN_WIDTH, color=MEAN_COLOR),
                      areastyle_opts=None)
    meta.append({"name": "mean", "color": MEAN_COLOR, "d": 4})
    series_y.append(0)

    if d["bench"] is not None:
        ch = ch.add_yaxis(BENCH_NAME, d["bench"], is_symbol_show=False, color=CLOSE_COLOR,
                          linestyle_opts=opts.LineStyleOpts(width=BENCH_WIDTH, color=CLOSE_COLOR),
                          areastyle_opts=None)
        meta.append({"name": BENCH_NAME, "color": CLOSE_COLOR, "d": 4})
        series_y.append(0)

    _set_row_global_opts(ch, legend_top, show_x)
    return {"chart": ch, "n_y": 1, "meta": meta, "series_y": series_y}


# ==================== 图2：持仓 ====================
def _row_pos(x, d, legend_top, show_x) -> Dict:
    ch = (Line().add_xaxis(x)
          .add_yaxis("总持仓", d["total_pos"], is_step=True, is_symbol_show=False, color=COLOR_LONG,
                     linestyle_opts=opts.LineStyleOpts(width=1.5, color=COLOR_LONG),
                     areastyle_opts=opts.AreaStyleOpts(color=POS_FILL, opacity=1)))
    _step_end(ch, 0)
    _set_row_global_opts(ch, legend_top, show_x)
    return {"chart": ch, "n_y": 1,
            "meta": [{"name": "总持仓", "color": COLOR_LONG, "d": 0}],
            "series_y": [0]}


# ==================== 组装：单 Grid 两行，共用一条 dataZoom ====================
def _assemble(d: Dict[str, Any], title_name="策略净值 / benchmark") -> Grid:
    specs = [
        {"weight": FIG1_H, "label": title_name,
         "build": lambda lt, sx: _row_jz(d["x"], d, lt, sx)},
        {"weight": FIG2_H, "label": "池总持仓",
         "build": lambda lt, sx: _row_pos(d["x"], d, lt, sx)},
    ]
    rects = _layout([s["weight"] for s in specs])
    n_rows = len(specs)
    g = Grid(init_opts=opts.InitOpts(width="100%", height="100%", bg_color=BG))
    alloc = _AxisAlloc()
    all_meta: List[Dict] = []
    titles = []

    for i, (spec, (top, hp)) in enumerate(zip(specs, rects)):
        row = spec["build"](f"{top:.2f}%", i == n_rows - 1)
        chart = row["chart"]
        _bind_axes(chart, alloc.take_x(), alloc.take_y(row["n_y"]), row["series_y"])

        if i == 0:
            # 唯一滑块 + inside，xaxis_index 同时覆盖两行 -> 物理共用一个 zoom
            chart.set_global_opts(
                tooltip_opts=opts.TooltipOpts(
                    trigger="axis", axis_pointer_type="cross",
                    formatter=JsCode("__aggTooltip"),
                    background_color=TOOLTIP_BG, border_color="#444",
                    textstyle_opts=opts.TextStyleOpts(color=FG),
                    is_confine=True, transition_duration=0.1,
                    extra_css_text="max-height:60vh;overflow-y:auto;"),
                axispointer_opts=opts.AxisPointerOpts(
                    is_show=True, type_="cross", link=[{"xAxisIndex": "all"}]),
                datazoom_opts=[
                    opts.DataZoomOpts(type_="inside", xaxis_index=list(range(n_rows)),
                                      range_start=0, range_end=100, filter_mode="filter"),
                    opts.DataZoomOpts(type_="slider", xaxis_index=list(range(n_rows)),
                                      range_start=0, range_end=100, filter_mode="filter",
                                      pos_bottom="8px", is_show_data_shadow=False),
                ],
            )

        g.add(chart,
              grid_opts=opts.GridOpts(pos_left=POS_LEFT, pos_right=POS_RIGHT,
                                      pos_top=f"{top:.2f}%", height=f"{hp:.2f}%"),
              is_control_axis_index=True)
        all_meta.extend(row["meta"])
        titles.append(opts.TitleOpts(
            title=spec["label"], pos_left=POS_LEFT,
            pos_top=f"{max(top - GAP_PCT * 0.55, 0.3):.2f}%",
            title_textstyle_opts=opts.TextStyleOpts(color=FG, font_size=11)))

    title_dicts: List[Dict] = []
    for t in titles:
        title_dicts.extend(t.opts if isinstance(t.opts, list) else [t.opts])
    g.options["title"] = title_dicts

    g.add_js_funcs(_AGG_HELPERS_JS
                   .replace("__GRID_ID__", g.chart_id)
                   .replace("__META_JSON__", _sj.dumps(all_meta, separators=(",", ":"))))
    return g


# ==================== 表格组件 ====================
def create_table(res_df, cl_list=None, title="all_stg"):
    from pyecharts.components import Table

    if cl_list is None:
        cl_list = ['策略名称', '开始时间', '结束时间', '累计收益率%', '年化收益率%',
                   '最大回撤%', '最大回撤持续天数', 'sharpe比率',
                   'sortino比率', 'calmar比率', '年化波动率%',
                   '持仓稳定性', '持仓比率%', '均持bars', '交易次数',
                   '均持天数', '交易胜率%', '盈亏比', 'ln盈亏比',
                   '分段胜率%', 'bar胜率%', '最大连续盈利次数',
                   '最大连续亏损次数', '交易成本占比%']

    if res_df is None or res_df.empty:
        return None

    res_df = res_df[res_df['策略名称'].notnull()].copy()
    valid_cols = [c for c in cl_list if c in res_df.columns]
    if not valid_cols:
        valid_cols = res_df.columns.tolist()

    for c in valid_cols:
        if c in ['开始时间', '结束时间']:
            res_df[c] = res_df[c].astype(str).str[:11]
        elif c in ['策略名称', '策略名称_raw', '映射']:
            res_df[c] = res_df[c].astype(str)
        else:
            res_df[c] = pd.to_numeric(res_df[c], errors='coerce').fillna(0).round(3)

    table = Table()
    table.add([i.strip("") for i in valid_cols], res_df[valid_cols].values.tolist(),
              attributes={"class": "custom-dark-table"})
    table.set_global_opts(title_opts=opts.ComponentTitleOpts(title=title))
    return table


# ==================== 页面 CSS ====================
_DARK_CSS = f"""
  * {{ box-sizing: border-box; }}
  html, body {{ margin:0; padding:0; background:{BG}; color:{FG};
      font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
      display:flex; justify-content:center; }}

  /* 统一的外层画布 */
  #page {{ width:{PAGE_W}px; min-height:{PAGE_H}px; height:auto;
           position:relative; overflow:visible; 
           padding: 20px {SIDE_PAD_PCT * 100}%; }}

  /* ---------- div1：图表区 ---------- */
  #div1 {{ width:100%; 
           height:{FIG1_H + FIG2_H}px; position:relative; 
           border:1px solid #444; border-radius:6px; padding:4px; }}

  #div1 > .chart-shell {{ position:absolute; inset:4px; }}

  /* ---------- div2：左右分栏 8:2 ---------- */
  #div2 {{ width:100%; margin-top:{GAP_H}px;
           display:flex; align-items:flex-start; gap:10px; }}

  /* 左侧表格区：严格 80% 宽 */
  #div21 {{ flex: 0 0 calc(80% - 5px); width: calc(80% - 5px); max-width: calc(80% - 5px); 
            overflow-x: auto;
            display: flex; flex-direction: column;
            border:1px solid #444; border-radius:6px; padding:10px; }}

  #div21 .table-block {{ width: 100%; margin-bottom:15px; }}
  #div21 .table-block:last-child {{ margin-bottom:0; }}

  /* 右侧文字区：严格 20% 宽 */
  #div22 {{ flex: 0 0 calc(20% - 5px); width: calc(20% - 5px); max-width: calc(20% - 5px); 
            padding:10px 14px;
            background:#0A0A0A; border-radius:6px;
            white-space:pre-wrap; font-size:15px; line-height:1.7; color:#BBBBBB;
            border:1px solid #444; }}

  /* ---------- 表格样式（固定 10 字符列宽） ---------- */
  .custom-dark-table {{ width:100% !important; margin:0; font-size:11px;
      border-collapse:collapse; background:{PANEL}; color:{FG};
      border-radius:4px; overflow:hidden; border:1px solid #333; table-layout:fixed; }}

  /* th 和 td 固定最大宽度 100px（约 10 个字符），超出部分显示省略号 */
  .custom-dark-table th, .custom-dark-table td {{ 
      max-width: 80px; 
      min-width: 40px; 
      width: 80px;
      overflow: hidden; 
      text-overflow: ellipsis; 
      white-space: nowrap;
      padding:6px; 
      border-bottom:1px solid #2C2C2C;
      text-align:left; 
  }}

  .custom-dark-table th {{ background:#2A2A2A !important; color:#4992ff !important;
      border-bottom:2px solid #444; font-weight: bold; }}

  .custom-dark-table tr:hover td {{ background:#252525 !important; }}
"""
# ==================== 渲染 ====================
def _render_layout(grid, table_stat, table_map, note_text,
                   out_path: Path, js_src: str) -> Path:
    grid_html = grid.render_embed()
    stat_html = table_stat.render_embed() if table_stat is not None else ""
    map_html = table_map.render_embed() if table_map is not None else ""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>策略池 净值 / 持仓</title>
<script src="{js_src}"></script>
<style>{_DARK_CSS}</style>
</head>
<body>
  <div id="page">

    <!-- div1: 图1 净值 + 图2 持仓，同一个 Grid、同一条 dataZoom -->
    <div id="div1"><div class="chart-shell">{grid_html}</div></div>

    <!-- div2: div21(0.8) + div22(0.2) -->
    <div id="div2">
      <div id="div21">
        <div class="table-block">{stat_html}</div>
        <div class="table-block">{map_html}</div>
      </div>
      <div id="div22">{note_text}</div>
    </div>

  </div>
</body>
</html>"""
    out_path.write_text(html, encoding="utf-8")
    return out_path



# ==================== 入口 ====================
def render_jz_pos(jz_df: pd.DataFrame,
                  pos_df: pd.DataFrame,
                  res_df: Optional[pd.DataFrame] = None,
                  title_name: str = "策略净值 / benchmark",
                  out_path: str = "") -> Path:
    stg_names = [i for i in jz_df.columns if "&" in i]
    stg_name_map = {k: rf"cl_{ix}" for ix, k in enumerate(stg_names)}
    stg_name_map0 = {k.split("+")[0]: rf"cl_{ix}" for ix, k in enumerate(stg_names)}

    jz_df = jz_df.rename(columns={k:v for k,v in stg_name_map.items()if k != "mean"})
    pos_df = pos_df.rename(columns={k:v for k,v in stg_name_map.items()if k != "mean"})
    # print(list(jz_df.head()))
    # print(list(pos_df.head()))



    if res_df is not None and not res_df.empty and '策略名称' in res_df.columns:
        res_df = res_df.copy()
        res_df['策略名称_raw'] = res_df['策略名称'].copy()
        res_df['策略名称'] = res_df['策略名称'].apply(lambda x: stg_name_map0.get(x, x))
        # print(res_df.tail())
        # print(list(res_df.tail()))


        str_cols = [i for i in ['symbol', 'inv0', '策略名称', '开始时间', '结束时间' ,'策略名称_raw'] if i in res_df.keys()]

        int_cols = [  '累计收益率%', '年化收益率%', '最大回撤%',
         '最大回撤持续天数', '最大回撤修复天数', 'sharpe比率', 'sortino比率', 'calmar比率', '年化波动率%', '日波动率%',  '持仓比率%', '均持bars', '交易次数', '均持天数', '交易胜率%',
         '盈亏比', 'ln盈亏比', '分段胜率%', 'bar胜率%', '最大连续盈利次数', '最大连续亏损次数', '交易成本占比%',]

        res_df = res_df[str_cols+int_cols].copy()
        # ['累计收益率%', '年化收益率%', '最大回撤%', '最大回撤持续天数', '最大回撤修复天数', 'sharpe比率',
        #  'sortino比率', 'calmar比率', '年化波动率%', '日波动率%', '持仓稳定性', '持仓比率%', '均持bars', '交易次数', '均持天数',
        #  '交易胜率%', '盈亏比', 'ln盈亏比', '分段胜率%', 'bar胜率%', '最大连续盈利次数', '最大 连续亏损次数', '交易成本占比%',]

    d = _prepare(jz_df, pos_df)
    grid = _assemble(d, title_name)

    if not out_path:
        out_dir = r"D:\IB_CTA_SYS\最新版本-V11\html_save"
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "pool_jz_pos.html")

    out_dir = os.path.dirname(out_path)
    os.makedirs(out_dir, exist_ok=True)

    cdn_host = _ensure_echarts_js(Path(out_dir))
    js_src = (cdn_host + "echarts.min.js") if cdn_host else "./static/echarts.min.js"

    table_stat = None
    table_map = None
    # 用于统计的变量
    stat_summary = ""
    f_stg_names = pd.DataFrame([i.split("_")[0]+"-"+i.split("&")[-1] for i in stg_names ]).value_counts()
    f_stg_names_long = pd.DataFrame([i.split("_")[0]+"-"+i.split("&")[-1] for i in stg_names if '&long' in i ]).value_counts()
    f_stg_names_short = pd.DataFrame([i.split("_")[0]+"-"+i.split("&")[-1] for i in stg_names if'&short' in i ] ).value_counts()

    long_stg_names = [i.split('&long')[0]+"&long" for i in stg_names if '&long' in i]
    short_stg_names = [i.split('&short')[0]+"&short" for i in stg_names if '&short' in i]
    # print(long_stg_names)
    # print(short_stg_names)

    if res_df is not None and not res_df.empty:
        # 1. 确保数值列是 float 类型
        if '累计收益率%' in res_df.columns:
            res_df = pd.DataFrame(res_df).sort_values('累计收益率%', ascending=True)

            # 保存原始有效策略（不含 mean 行）用于统计
            valid_df = res_df.copy()
            if valid_df.shape[0] > 0:

                number_cols = [str(i) for i in valid_df.columns if i not in str_cols ]

                valid_df[number_cols] = valid_df[number_cols].astype(float)
                res_df_mean = valid_df[number_cols].mean()
                valid_df.loc["mean", "策略名称"] = 'mean'
                valid_df.loc["mean", number_cols] = res_df_mean
                valid_df = valid_df.ffill()
                n_stg = valid_df.shape[0]
                avg_ret = res_df_mean.get('累计收益率%', 0)
                avg_mdd = res_df_mean.get('最大回撤%', 0)
                avg_sharpe = res_df_mean.get('sharpe比率', 0)
                avg_win = res_df_mean.get('交易胜率%', 0)
                stat_summary += (
                    f"\n【策略池统计】\n"
                    f"  · 有效策略数: {n_stg} 个\n"
                    f"  · 平均收益率: {avg_ret:.2f}%\n"
                    f"  · 平均最大回撤: {avg_mdd:.2f}%\n"
                    f"  · 平均 Sharpe: {avg_sharpe:.2f}\n"
                    f"  · 平均胜率: {avg_win:.2f}%\n"
                    f"  · 过滤统计 \n{f_stg_names.to_string(header=False )}\n"

                )

            # 保存原始有效策略（不含 mean 行）用于统计
            valid_df = res_df[res_df["策略名称_raw"].isin(long_stg_names)].copy()

            if valid_df.shape[0] > 0:

                number_cols = [str(i) for i in valid_df.columns if i not in str_cols]
                valid_df[number_cols] = valid_df[number_cols].astype(float)
                res_df_mean = valid_df[number_cols].mean()
                valid_df.loc["mean", "策略名称"] = 'mean'
                valid_df.loc["mean", number_cols] = res_df_mean
                valid_df = valid_df.ffill()
                n_stg = valid_df.shape[0]
                avg_ret = res_df_mean.get('累计收益率%', 0)
                avg_mdd = res_df_mean.get('最大回撤%', 0)
                avg_sharpe = res_df_mean.get('sharpe比率', 0)
                avg_win = res_df_mean.get('交易胜率%', 0)
                stat_summary += (
                    f"\n【多头策略池统计】\n"
                    f"  · 有效策略数: {n_stg} 个\n"
                    f"  · 平均收益率: {avg_ret:.2f}%\n"
                    f"  · 平均最大回撤: {avg_mdd:.2f}%\n"
                    f"  · 平均 Sharpe: {avg_sharpe:.2f}\n"
                    f"  · 平均胜率: {avg_win:.2f}%\n"
                    f"  · 过滤统计 \n{f_stg_names_long.to_string(header=False )}\n"
                )
            else:
                stat_summary += (
                    f"\n【多头策略池统计】\n"
                    f"  · 有效策略数: 0 个\n"
                    f"  · 平均收益率: {0:.2f}%\n"
                    f"  · 平均最大回撤: {0:.2f}%\n"
                    f"  · 平均 Sharpe: {0:.2f}\n"
                    f"  · 平均胜率: {0:.2f}%\n"
                    f"  · 过滤统计 \n--------\n"

                )



            # 保存原始有效策略（不含 mean 行）用于统计
            valid_df = res_df[res_df["策略名称_raw"].isin(short_stg_names)].copy()
            if valid_df.shape[0] > 0:


                number_cols = [str(i) for i in valid_df.columns if i not in str_cols]
                valid_df[number_cols] = valid_df[number_cols].astype(float)
                res_df_mean = valid_df[number_cols].mean()
                valid_df.loc["mean", "策略名称"] = 'mean'
                valid_df.loc["mean", number_cols] = res_df_mean
                valid_df = valid_df.ffill()
                n_stg = valid_df.shape[0]
                avg_ret = res_df_mean.get('累计收益率%', 0)
                avg_mdd = res_df_mean.get('最大回撤%', 0)
                avg_sharpe = res_df_mean.get('sharpe比率', 0)
                avg_win = res_df_mean.get('交易胜率%', 0)
                stat_summary += (
                    f"\n【多头策略池统计】\n"
                    f"  · 有效策略数: {n_stg} 个\n"
                    f"  · 平均收益率: {avg_ret:.2f}%\n"
                    f"  · 平均最大回撤: {avg_mdd:.2f}%\n"
                    f"  · 平均 Sharpe: {avg_sharpe:.2f}\n"
                    f"  · 平均胜率: {avg_win:.2f}%\n"
                    f"  · 过滤统计 \n{f_stg_names_short.to_string(header=False )}\n"
                )
            else:
                stat_summary += (
                    f"\n【多头策略池统计】\n"
                    f"  · 有效策略数: 0 个\n"
                    f"  · 平均收益率: {0:.2f}%\n"
                    f"  · 平均最大回撤: {0:.2f}%\n"
                    f"  · 平均 Sharpe: {0:.2f}\n"
                    f"  · 平均胜率: {0:.2f}%\n"
                    f"  · 过滤统计 \n--------\n"

                )

        table_stat = create_table(res_df, title="策略统计表1")

    if res_df is not None and '策略名称_raw' in res_df.columns:
        map_df = res_df[['策略名称', '策略名称_raw']].copy()
        table_map = create_table(map_df, cl_list=['策略名称', '策略名称_raw'], title="策略映射表2")
    else:
        mapping_rows = [{"策略名称": k, "映射": v} for k, v in stg_name_map0.items()]
        if mapping_rows:
            map_df = pd.DataFrame(mapping_rows)
            table_map = create_table(map_df, cl_list=['策略名称', '映射'], title="策略映射表2")



    # 追加动态统计信息到 note_text 最前面
    final_note_text = f"{stat_summary}\n"

    return _render_layout(grid, table_stat, table_map, final_note_text,
                          Path(out_path), js_src)

# ==================== 零列修正 ====================
def fix_all_zero_jz_columns(jz_df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    zero_cols = [c for c in jz_df.columns if c not in SHARE_COLUMNS
                 and (pd.to_numeric(jz_df[c], errors="coerce").fillna(0) == 0).all()]
    if not zero_cols:
        return jz_df
    out = jz_df.copy()
    for c in zero_cols:
        out[c] = 1.0
    if verbose:
        print(f"  ⚠ {len(zero_cols)} 个策略列整列为 0（窗口内未启动），已整列修正为 1：")
        for c in zero_cols:
            print(f"    - {c}")
    return out


# ==================== 主程序 ====================
if __name__ == "__main__":

    CODE_IDS = ["ZLmain", ]
    FREQUENCYS = ["15min"][:1]

    n_codes = len(CODE_IDS)
    for i_code, code_id in enumerate(CODE_IDS):
        for frequency in FREQUENCYS:

            print("\n" + "=" * 80)
            print(f"[{i_code + 1}/{n_codes}] 品种: {code_id} {frequency}")
            print("=" * 80)

            INPUT_DIR = rf"D:\lizhaoxu\code\quick_backtest_4\results\15min\实盘策略结果"
            jz_path = os.path.join(INPUT_DIR, f"{code_id}_jz.csv")
            pos_path = os.path.join(INPUT_DIR, f"{code_id}_pos.csv")

            if not os.path.exists(jz_path) or not os.path.exists(pos_path):
                print(f"  ⚠ 文件不存在，跳过 {INPUT_DIR}")
                continue

            try:
                jz_df = pd.read_csv(jz_path, encoding='utf-8')
                pos_df = pd.read_csv(pos_path, encoding='utf-8')
            except Exception:
                jz_df = pd.read_csv(jz_path, encoding='gbk')
                pos_df = pd.read_csv(pos_path, encoding='gbk')

            jz_df = fix_all_zero_jz_columns(jz_df)

            note_text = (
                f"品种: {code_id}\n"
                f"频率: {frequency}\n"
                "\n"
                "【说明】\n"
                "图1：净值图，benchmark 与策略净值、mean 共用同一 y 轴。\n"
                "图2：持仓图，独立 y 轴。\n"
                "两图在同一个 Grid 内，共用一条 dataZoom（xAxisIndex=[0,1]），联动缩放。\n"
                "左下：策略统计表1 → 策略映射表2，纵向挨个排。\n"
                "右下：本文字区。\n"
            )

            dir_path = rf'D:\IB_CTA_SYS\最新版本-V11\html_save'
            render_jz_pos(jz_df, pos_df, note_text=note_text,
                          out_path=fr"{dir_path}\{code_id}_{frequency}_pool_jz_pos.html")
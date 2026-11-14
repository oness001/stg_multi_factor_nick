"""可组合的因子工厂生产流水线。

流水线固定为：单输出因子 -> 单输出因子工具 -> 信号模式。
现有 factor_pool_new.py 仍负责底层指标和兼容注册表，本模块只负责注册、参数展开和组合执行。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

try:
    from . import factor_pool_new as pool
except ImportError:
    import factor_pool_new as pool


Array = np.ndarray
FactorFunction = Callable[[pd.DataFrame, Mapping[str, Any]], Array]
ToolFunction = Callable[[Array, Mapping[str, Any]], Array]
SignalFunction = Callable[[Array, Mapping[str, Any]], dict]
_PARAMETER_KEY = re.compile(r"^[A-Z]\d+$")
_MISSING = object()


# 数据层

def get_market_array(market_df: pd.DataFrame, column: str) -> Array:
    return pool._get_market_array(market_df, column)


def get_ohlcv(market_df: pd.DataFrame, columns: Sequence[str]) -> dict[str, Array]:
    arrays = {column: get_market_array(market_df, column) for column in columns}
    pool._validate_same_length(arrays)
    return arrays


def normalize_factor_array(value: Any, name: str = "factor", expected_length: int | None = None) -> Array:
    return pool._normalize_numeric_array(value, name, expected_length)


def _period(params: Mapping[str, Any], name: str, default: Any = _MISSING) -> int:
    value = params.get(name, default)
    if value is _MISSING:
        raise ValueError(f"missing factor parameter: {name}")
    if not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer: {value}")
    return int(value)


def _period_from(params: Mapping[str, Any], *names: str, default: Any = _MISSING) -> int:
    value = _value(params, *names, default=default)
    if not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"parameter from {names} must be a positive integer: {value}")
    return int(value)


def _value(params: Mapping[str, Any], *names: str, default: Any = _MISSING) -> Any:
    for name in names:
        if name in params:
            return params[name]
    if default is _MISSING:
        raise ValueError(f"missing pipeline parameter, expected one of: {names}")
    return default


def _factor_close(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    return get_market_array(market_df, "close")


def _factor_ma(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    close = get_market_array(market_df, "close")
    return pool.MA(close, _period(params, "N1"), params.get("T2", "SMA"))


def _factor_mom(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    return pool.MOM(get_market_array(market_df, "close"), _period(params, "N1"))


def _factor_ema_ma_diff(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    return pool.EMA_MA_diff(get_market_array(market_df, "close"), _period(params, "N1"))


def _factor_ema_slope(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    close = get_market_array(market_df, "close")
    return pool.EMA_SLOPE(close, _period(params, "N1"))[1]


def _factor_atr(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    arrays = get_ohlcv(market_df, ("high", "low", "close"))
    return pool.ATR(arrays["high"], arrays["low"], arrays["close"], _period(params, "N1"))


def _factor_rsi(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    return pool.RSI(get_market_array(market_df, "close"), _period(params, "N1"))


def _factor_trix(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    return pool.TRIX(get_market_array(market_df, "close"), _period(params, "N1"))


def _factor_tsi(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    n1 = _period(params, "N1")
    return pool.TSI(get_market_array(market_df, "close"), n1, _period(params, "N2", n1))


def _factor_cci(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    arrays = get_ohlcv(market_df, ("high", "low", "close"))
    return pool.CCI(arrays["high"], arrays["low"], arrays["close"], _period(params, "N1"))


def _factor_aroonosc(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    arrays = get_ohlcv(market_df, ("high", "low"))
    return pool.AROONOSC(arrays["high"], arrays["low"], _period(params, "N1"))


def _factor_macd(component: int) -> FactorFunction:
    def factor(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
        close = get_market_array(market_df, "close")
        values = pool.MACD(
            close,
            _period(params, "N1"),
            _period(params, "N2"),
            _period(params, "N3", 9),
        )
        return values[component]

    return factor


def _factor_stoch(component: int) -> FactorFunction:
    def factor(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
        values = pool.STOCH_k, pool.STOCH_d
        if component == 2:
            return pool.STOCH_j(
                market_df,
                _period(params, "N1"),
                _period(params, "N2", 3),
                _period(params, "N3", 3),
            )
        function = values[component]
        return function(
            market_df,
            _period(params, "N1"),
            _period(params, "N2", 3),
            _period(params, "N3", 3),
        )

    return factor


def _factor_smi(component: int) -> FactorFunction:
    def factor(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
        values = pool.SMI_k, pool.SMI_d
        if component == 2:
            return pool.SMI_j(
                market_df,
                _period(params, "N1"),
                _period(params, "N2", 3),
                _period(params, "N3", 5),
                params.get("T4", "SMA"),
            )
        function = values[component]
        return function(
            market_df,
            _period(params, "N1"),
            _period(params, "N2", 3),
            _period(params, "N3", 5),
            params.get("T4", "SMA"),
        )

    return factor


def _factor_rvi(component: int) -> FactorFunction:
    def factor(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
        values = pool.RVI_k, pool.RVI_d
        arguments = (
            _period(params, "N1"),
            _period(params, "N2", 3),
            _period(params, "N3", 3),
            params.get("T4", "SMA"),
        )
        if component == 2:
            return pool.RVI_j(market_df, *arguments)
        return values[component](market_df, *arguments)

    return factor


def _factor_stochrsi(component: int) -> FactorFunction:
    def factor(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
        arguments = (
            _period(params, "N1"),
            _period(params, "N2", _period(params, "N1")),
            _period(params, "N3", 3),
        )
        if component == 2:
            return pool.STOCHRSI_j(market_df, *arguments)
        function = pool.STOCHRSI_k if component == 0 else pool.STOCHRSI_d
        return function(market_df, *arguments)

    return factor


def _factor_obv(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    arrays = get_ohlcv(market_df, ("close", "volume"))
    return pool.OBV(arrays["close"], arrays["volume"])


def _factor_vpt(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    arrays = get_ohlcv(market_df, ("close", "volume"))
    return pool.VPT(arrays["close"], arrays["volume"])


def _factor_ad(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    arrays = get_ohlcv(market_df, ("high", "low", "close", "volume"))
    return pool.AD(arrays["high"], arrays["low"], arrays["close"], arrays["volume"])


def _factor_mfi(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    arrays = get_ohlcv(market_df, ("high", "low", "close", "volume"))
    return pool.MFI(
        arrays["high"],
        arrays["low"],
        arrays["close"],
        arrays["volume"],
        _period(params, "N1"),
    )


def _factor_vwap(market_df: pd.DataFrame, params: Mapping[str, Any]) -> Array:
    arrays = get_ohlcv(market_df, ("high", "low", "close", "volume"))
    return pool.VWAP(
        arrays["high"],
        arrays["low"],
        arrays["close"],
        arrays["volume"],
        _period(params, "N1"),
        params.get("T2", "SMA"),
    )


@dataclass(frozen=True)
class FactorSpec:
    name: str
    function: FactorFunction
    required_columns: tuple[str, ...]


FACTOR_REGISTRY: dict[str, FactorSpec] = {
    "open": FactorSpec("open", lambda df, p: get_market_array(df, "open"), ("open",)),
    "high": FactorSpec("high", lambda df, p: get_market_array(df, "high"), ("high",)),
    "low": FactorSpec("low", lambda df, p: get_market_array(df, "low"), ("low",)),
    "close": FactorSpec("close", _factor_close, ("close",)),
    "MA": FactorSpec("MA", _factor_ma, ("close",)),
    "MOM": FactorSpec("MOM", _factor_mom, ("close",)),
    "EMA_MA_diff": FactorSpec("EMA_MA_diff", _factor_ema_ma_diff, ("close",)),
    "EMA_SLOPE": FactorSpec("EMA_SLOPE", _factor_ema_slope, ("close",)),
    "ATR": FactorSpec("ATR", _factor_atr, ("high", "low", "close")),
    "RSI": FactorSpec("RSI", _factor_rsi, ("close",)),
    "TRIX": FactorSpec("TRIX", _factor_trix, ("close",)),
    "TSI": FactorSpec("TSI", _factor_tsi, ("close",)),
    "CCI": FactorSpec("CCI", _factor_cci, ("high", "low", "close")),
    "AROONOSC": FactorSpec("AROONOSC", _factor_aroonosc, ("high", "low")),
    "MACD_f": FactorSpec("MACD_f", _factor_macd(0), ("close",)),
    "MACD_s": FactorSpec("MACD_s", _factor_macd(1), ("close",)),
    "MACD_h": FactorSpec("MACD_h", _factor_macd(2), ("close",)),
    "STOCH_k": FactorSpec("STOCH_k", _factor_stoch(0), ("high", "low", "close")),
    "STOCH_d": FactorSpec("STOCH_d", _factor_stoch(1), ("high", "low", "close")),
    "STOCH_j": FactorSpec("STOCH_j", _factor_stoch(2), ("high", "low", "close")),
    "SMI_k": FactorSpec("SMI_k", _factor_smi(0), ("high", "low", "close")),
    "SMI_d": FactorSpec("SMI_d", _factor_smi(1), ("high", "low", "close")),
    "SMI_j": FactorSpec("SMI_j", _factor_smi(2), ("high", "low", "close")),
    "RVI_k": FactorSpec("RVI_k", _factor_rvi(0), ("open", "high", "low", "close")),
    "RVI_d": FactorSpec("RVI_d", _factor_rvi(1), ("open", "high", "low", "close")),
    "RVI_j": FactorSpec("RVI_j", _factor_rvi(2), ("open", "high", "low", "close")),
    "STOCHRSI_k": FactorSpec("STOCHRSI_k", _factor_stochrsi(0), ("close",)),
    "STOCHRSI_d": FactorSpec("STOCHRSI_d", _factor_stochrsi(1), ("close",)),
    "STOCHRSI_j": FactorSpec("STOCHRSI_j", _factor_stochrsi(2), ("close",)),
    "OBV": FactorSpec("OBV", _factor_obv, ("close", "volume")),
    "VPT": FactorSpec("VPT", _factor_vpt, ("close", "volume")),
    "AD": FactorSpec("AD", _factor_ad, ("high", "low", "close", "volume")),
    "MFI": FactorSpec("MFI", _factor_mfi, ("high", "low", "close", "volume")),
    "VWAP": FactorSpec("VWAP", _factor_vwap, ("high", "low", "close", "volume")),
}


# 因子工具层

@dataclass(frozen=True)
class ToolSpec:
    name: str
    function: ToolFunction


def _tool_identity(yz: Array, params: Mapping[str, Any]) -> Array:
    return pool.identity(yz)


def _half_n1_default(params: Mapping[str, Any]) -> Any:
    if "N1" in params:
        return int(_period(params, "N1") * 0.5)
    return _MISSING


def _tool_2madiff(yz: Array, params: Mapping[str, Any]) -> Array:
    return pool.signal_func_style_2madiff(
        yz,
        _period_from(params, "M1", "N2", default=_half_n1_default(params)),
        _period_from(params, "M2", "N1"),
    )


def _tool_hist(yz: Array, params: Mapping[str, Any]) -> Array:
    return pool.signal_func_style_hist(
        yz,
        _period_from(params, "M1", "N2", default=_half_n1_default(params)),
        _period_from(params, "M2", "N1"),
        _period_from(params, "M3", "N3", default=10),
    )


def _tool_stdma(yz: Array, params: Mapping[str, Any]) -> Array:
    return pool.signal_func_style_stdma(
        yz,
        _period(params, "N1"),
        _period(params, "N2"),
    )


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "identity": ToolSpec("identity", _tool_identity),
    "signal_func_style_2madiff": ToolSpec("signal_func_style_2madiff", _tool_2madiff),
    "2madiff": ToolSpec("2madiff", _tool_2madiff),
    "signal_func_style_hist": ToolSpec("signal_func_style_hist", _tool_hist),
    "hist": ToolSpec("hist", _tool_hist),
    "signal_func_style_stdma": ToolSpec("signal_func_style_stdma", _tool_stdma),
    "stdma": ToolSpec("stdma", _tool_stdma),
}


# 信号层

def _signal_channel(yz: Array, params: Mapping[str, Any]) -> dict:
    return pool.channel_up_dn(
        yz,
        T1=_value(params, "T1", "T4", default="BB"),
        M1=_period_from(params, "M1", "N5", default=30),
        M2=_value(params, "M2", "F6", default=2.2),
        direction=_value(params, "direction", "T8", default="long"),
        side=_value(params, "side", "T7", default="right"),
        return_dict=True,
    )


def _signal_one_line(yz: Array, params: Mapping[str, Any]) -> dict:
    line_style = _value(params, "line_style", "T4", default="stdma")
    if line_style == "stdma":
        return pool.one_line_to_signal(
            yz,
            _period_from(params, "N1"),
            _period_from(params, "N2"),
            _value(params, "F3", default=1.0),
            line_style="stdma",
            return_dict=True,
        )
    if line_style == "sma":
        period = _period_from(params, "sma_period", "N1")
        return pool.one_line_to_signal(yz, period, line_style="sma", return_dict=True)
    if line_style == "rank_pct":
        return pool.one_line_to_signal(
            yz,
            _period_from(params, "rank_window", "N1"),
            _value(params, "rank_threshold", "F2"),
            line_style="rank_pct",
            return_dict=True,
        )
    if line_style == "quantile":
        return pool.one_line_to_signal(
            yz,
            _period_from(params, "quantile_window", "N1"),
            _value(params, "quantile", "F2"),
            line_style="quantile",
            return_dict=True,
        )
    raise ValueError(f"unsupported line_style: {line_style}")


@dataclass(frozen=True)
class SignalSpec:
    name: str
    function: SignalFunction


SIGNAL_REGISTRY: dict[str, SignalSpec] = {
    "channel_up_dn": SignalSpec("channel_up_dn", _signal_channel),
    "one_line_to_signal": SignalSpec("one_line_to_signal", _signal_one_line),
}


def channel_to_signal_np(yz: Array, up: Array, dn: Array, direction="long", side="right") -> Array:
    return pool.channel_to_signal_np(yz, up, dn, direction=direction, side=side)


def channel_up_dn(yz: Array, **params: Any) -> dict:
    return _signal_channel(yz, params)


def one_line_to_signal(yz: Array, **params: Any) -> dict:
    return _signal_one_line(yz, params)


# 流水线参数和执行

def _split_stage_config(config: Mapping[str, Any] | None) -> tuple[dict, dict]:
    if config is None:
        return {}, {}
    if not isinstance(config, Mapping):
        raise TypeError("stage config must be a mapping")

    parameter_config = {}
    constants = {}
    for key, value in config.items():
        if key == "__options__":
            if not isinstance(value, Mapping):
                raise TypeError("__options__ must be a mapping")
            constants.update(value)
        elif isinstance(key, str) and _PARAMETER_KEY.fullmatch(key):
            parameter_config[key] = value
        else:
            constants[key] = value
    return parameter_config, constants


def _factor_names(value: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        names = (value,)
    else:
        names = tuple(value)
    if not names or not all(isinstance(name, str) and name for name in names):
        raise ValueError("factor name or factor name list must not be empty")
    return names


def _prepare_pipeline(pipeline_config: Sequence[tuple]) -> tuple[tuple[str, ...], str, str, dict, dict]:
    if not isinstance(pipeline_config, Sequence) or len(pipeline_config) != 3:
        raise ValueError("pipeline_config must contain factor, tool and signal stages")
    factor_stage, tool_stage, signal_stage = pipeline_config
    if not all(isinstance(stage, (tuple, list)) and len(stage) == 2 for stage in pipeline_config):
        raise ValueError("each pipeline stage must be a (name, config) pair")

    factor_names = _factor_names(factor_stage[0])
    tool_name = tool_stage[0]
    signal_name = signal_stage[0]
    if tool_name not in TOOL_REGISTRY:
        raise KeyError(f"unknown factor tool: {tool_name}")
    if signal_name not in SIGNAL_REGISTRY:
        raise KeyError(f"unknown signal mode: {signal_name}")

    factor_params, factor_constants = _split_stage_config(factor_stage[1])
    tool_params, tool_constants = _split_stage_config(tool_stage[1])
    signal_params, signal_constants = _split_stage_config(signal_stage[1])

    merged_params = {}
    for stage_params in (factor_params, tool_params, signal_params):
        for key, value in stage_params.items():
            if key in merged_params and merged_params[key] != value:
                raise ValueError(f"parameter {key} is defined with conflicting configurations")
            merged_params[key] = value

    constants = {}
    for stage_constants in (factor_constants, tool_constants, signal_constants):
        for key, value in stage_constants.items():
            if key in constants and constants[key] != value:
                raise ValueError(f"constant {key} is defined with conflicting values")
            constants[key] = value

    return factor_names, tool_name, signal_name, merged_params, constants


def expand_pipeline_params(pipeline_config: Sequence[tuple]) -> list[dict[str, Any]]:
    _, _, _, parameter_config, _ = _prepare_pipeline(pipeline_config)
    if not parameter_config:
        return [{}]
    keys = sorted(parameter_config, key=lambda key: int(key[1:]))
    rows = pool.expand_params(parameter_config)
    return [dict(zip(keys, row)) for row in rows]


def _resolve_factor(name: str, market_df: pd.DataFrame) -> FactorSpec:
    if name in FACTOR_REGISTRY:
        return FACTOR_REGISTRY[name]
    if name in market_df.columns:
        return FactorSpec(name, lambda df, p, column=name: get_market_array(df, column), (name,))
    raise KeyError(f"unknown factor: {name}")


def _validate_result(result: Mapping[str, Any], length: int) -> dict:
    if not isinstance(result, Mapping):
        raise TypeError("signal function must return a mapping")
    if "price^signal_bool" not in result or "signal1^yz" not in result:
        raise ValueError("signal result must contain price^signal_bool and signal1^yz")
    normalized = {}
    for key, value in result.items():
        array = normalize_factor_array(value, key, length)
        if key == "price^signal_bool":
            normalized[key] = array.astype(bool)
        else:
            normalized[key] = array
    return normalized


def run_factor_pipeline_instance(
    market_df: pd.DataFrame,
    pipeline_config: Sequence[tuple],
    params: Mapping[str, Any],
) -> dict:
    factor_names, tool_name, signal_name, _, constants = _prepare_pipeline(pipeline_config)
    if len(factor_names) != 1:
        raise ValueError("run_factor_pipeline_instance requires exactly one factor")

    factor_name = factor_names[0]
    factor_spec = _resolve_factor(factor_name, market_df)
    arrays = get_ohlcv(market_df, factor_spec.required_columns)
    length = len(next(iter(arrays.values()))) if arrays else len(market_df)
    yz0 = normalize_factor_array(factor_spec.function(market_df, params), factor_name, length)

    tool = TOOL_REGISTRY[tool_name]
    yz = normalize_factor_array(tool.function(yz0, params), f"{tool_name}.output", length)

    signal = SIGNAL_REGISTRY[signal_name]
    signal_params = dict(params)
    signal_params.update(constants)
    result = _validate_result(signal.function(yz, signal_params), length)
    pipeline_id = build_pipeline_id(factor_name, tool_name, signal_name, params, constants)
    return {
        "pipeline_id": pipeline_id,
        "factor_name": factor_name,
        "tool_name": tool_name,
        "signal_name": signal_name,
        "params": dict(params),
        "result": result,
    }


def build_pipeline_id(
    factor_name: str,
    tool_name: str,
    signal_name: str,
    params: Mapping[str, Any],
    constants: Mapping[str, Any] | None = None,
) -> str:
    values = dict(params)
    if constants:
        values.update({key: value for key, value in constants.items() if key != "line_style"})
    suffix = "^".join(f"{key}={values[key]}" for key in sorted(values, key=lambda item: (item[0], item)))
    base = "__".join((factor_name, tool_name, signal_name))
    return f"{base}^{suffix}" if suffix else base


def iter_factor_pipeline(
    market_df: pd.DataFrame,
    pipeline_config: Sequence[tuple],
) -> Iterator[dict]:
    factor_names, _, _, _, _ = _prepare_pipeline(pipeline_config)
    for factor_name in factor_names:
        single_pipeline = [
            (factor_name, pipeline_config[0][1]),
            pipeline_config[1],
            pipeline_config[2],
        ]
        for params in expand_pipeline_params(single_pipeline):
            yield run_factor_pipeline_instance(market_df, single_pipeline, params)


def run_factor_pipeline(
    market_df: pd.DataFrame,
    pipeline_config: Sequence[tuple],
) -> list[dict]:
    return list(iter_factor_pipeline(market_df, pipeline_config))


def build_pipeline_config(
    factor: str | Sequence[str],
    tool: str,
    signal: str,
    factor_config: Mapping[str, Any] | None = None,
    tool_config: Mapping[str, Any] | None = None,
    signal_config: Mapping[str, Any] | None = None,
) -> list[tuple]:
    return [
        (factor, dict(factor_config or {})),
        (tool, dict(tool_config or {})),
        (signal, dict(signal_config or {})),
    ]


def iter_research_pipelines(
    factors: str | Sequence[str],
    tools: str | Sequence[str],
    signals: str | Sequence[str],
    factor_config: Mapping[str, Any] | None = None,
    tool_config: Mapping[str, Any] | None = None,
    signal_config: Mapping[str, Any] | None = None,
) -> Iterator[list[tuple]]:
    factor_list = [factors] if isinstance(factors, str) else list(factors)
    tool_list = [tools] if isinstance(tools, str) else list(tools)
    signal_list = [signals] if isinstance(signals, str) else list(signals)
    for signal_name in signal_list:
        for tool_name in tool_list:
            for factor_name in factor_list:
                yield build_pipeline_config(
                    factor_name,
                    tool_name,
                    signal_name,
                    factor_config,
                    tool_config,
                    signal_config,
                )


def run_research_matrix(
    market_df: pd.DataFrame,
    factors: str | Sequence[str],
    tools: str | Sequence[str],
    signals: str | Sequence[str],
    factor_config: Mapping[str, Any] | None = None,
    tool_config: Mapping[str, Any] | None = None,
    signal_config: Mapping[str, Any] | None = None,
) -> list[dict]:
    results = []
    for pipeline_config in iter_research_pipelines(
        factors, tools, signals, factor_config, tool_config, signal_config
    ):
        results.extend(run_factor_pipeline(market_df, pipeline_config))
    return results


identity = pool.identity


__all__ = [
    "FACTOR_REGISTRY",
    "SIGNAL_REGISTRY",
    "TOOL_REGISTRY",
    "build_pipeline_config",
    "build_pipeline_id",
    "channel_to_signal_np",
    "channel_up_dn",
    "expand_pipeline_params",
    "get_market_array",
    "get_ohlcv",
    "identity",
    "iter_factor_pipeline",
    "iter_research_pipelines",
    "normalize_factor_array",
    "one_line_to_signal",
    "run_factor_pipeline",
    "run_factor_pipeline_instance",
    "run_research_matrix",
]

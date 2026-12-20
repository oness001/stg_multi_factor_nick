import os
import time
from datetime import datetime, timezone, timedelta
import pandas as pd
from ib_async import *

# ==============================================================================
# 🛠️ 全局配置中心 (根据需要在这里修改品种、周期、接口参数)
# ==============================================================================
CONFIG = {
    # 1. IB 连线设置
    "IB_HOST": "127.0.0.1",
    "IB_PORT": 7497,  # TWS 实盘 7496, 模拟盘 7497; Gateway 实盘 4001, 模拟盘 4002
    "CLIENT_ID": 1,

    # 2. 交易品种设置 (Forex 合约参数)
    "SYMBOL": "USDCNH",  # 基础货币对
    "CON_ID": 113342317,  # IB 的 Contract ID
    "EXCHANGE": "IDEALPRO",  # 外汇核心交易所
    "LOCAL_SYMBOL": "USD.CNH",
    "TRADING_CLASS": "USD.CNH",

    # 3. K 线行情参数
    "BAR_SIZE": "15 mins",  # K线周期: '1 min', '5 mins', '15 mins', '1 hour', '1 day' 等
    "WHAT_TO_SHOW": "MIDPOINT",  # 外汇通常用 'MIDPOINT'，可选 'BID', 'ASK'
    "BACKFILL_DAYS": 360,  # 初次运行时，默认下载多少天的历史数据
    "CHUNK_SIZE_DAYS": 14,  # 全量下载时，单次分批拉取的天数 (15m线建议14天，日线可直接365天)

    # 4. 数据存储设置
    "OUTPUT_CSV": "USDCNH_15m_UTC.csv",  # 输出的文件名
    "PACE_DELAY": 0.65  # 循环拉取时的停顿时间（秒），防止触发 IB 频控限流
}


# ==============================================================================


def get_contract_from_config(cfg):
    """根据配置动态生成 Forex 合约对象"""
    return Forex(
        pair=cfg["SYMBOL"],
        conId=cfg["CON_ID"],
        exchange=cfg["EXCHANGE"],
        localSymbol=cfg["LOCAL_SYMBOL"],
        tradingClass=cfg["TRADING_CLASS"]
    )


def process_bars_to_df(bars, cfg):
    """将 IB 返回的 bars 对象转化为标准 UTC 时间的 DataFrame"""
    if not bars:
        return pd.DataFrame()

    # 关键修复：使用 pandasDf，避免依赖 polars
    df = util.pandasDf(bars)

    df['date'] = pd.to_datetime(df['date'], utc=True).dt.tz_localize(None)

    return df[['date', 'open', 'high', 'low', 'close', 'volume']]


def fetch_incremental(ib, contract, start_dt, cfg):
    """【增量更新】从本地最后一根完整 K 线时间拉取到当前最新"""
    print(f"📡 发现本地数据，正在从完整 K 线起点 {start_dt} (UTC) 增量同步最新数据...")

    now_utc = datetime.now(timezone.utc)
    delta_days = max(
        (now_utc - start_dt.replace(tzinfo=timezone.utc)).days + 2,
        1
    )

    bars = ib.reqHistoricalData(
        contract,
        endDateTime='',  # 留空代表获取到当前最新
        durationStr=f'{delta_days} D',
        barSizeSetting=cfg["BAR_SIZE"],
        whatToShow=cfg["WHAT_TO_SHOW"],
        useRTH=True,
        timeout=300
    )

    df_new = process_bars_to_df(bars, cfg)
    if not df_new.empty:
        df_new = df_new[df_new['date'] >= start_dt]
    return df_new


def fetch_full_history(ib, contract, cfg):
    """【全量拉取】通过时间步进回溯法，分批拉取历史数据"""
    print(f"📥 本地无数据，开始分批下载过去 {cfg['BACKFILL_DAYS']} 天的历史数据...")
    all_dfs = []

    end_dt = datetime.now(timezone.utc)
    target_start_dt = end_dt - timedelta(days=cfg["BACKFILL_DAYS"])

    while end_dt > target_start_dt:
        # 使用带横杠格式，IB 会识别为 UTC 时间
        end_str = end_dt.strftime('%Y%m%d-%H:%M:%S')
        print(f"  -> 正在请求以 {end_str} (UTC) 为终点的前 {cfg['CHUNK_SIZE_DAYS']} 天数据...")

        bars = ib.reqHistoricalData(
            contract,
            endDateTime=end_str,
            durationStr=f"{cfg['CHUNK_SIZE_DAYS']} D",
            barSizeSetting=cfg["BAR_SIZE"],
            whatToShow=cfg["WHAT_TO_SHOW"],
            useRTH=True,
            timeout=300
        )

        if not bars:
            print("  ⚠️ 未能获取到该时间段数据，可能已到 IB 历史极限或触发频控。")
            break

        df_chunk = process_bars_to_df(bars, cfg)
        all_dfs.append(df_chunk)

        earliest_time = df_chunk['date'].min()
        new_end_dt = earliest_time.replace(tzinfo=timezone.utc)

        # 防止时间不前进导致死循环
        if new_end_dt >= end_dt:
            print("  ⚠️ 时间未向前推进，停止回溯。")
            break

        end_dt = new_end_dt

        # 防止触发 IB Pacing Violation 报错
        time.sleep(cfg["PACE_DELAY"])

    if all_dfs:
        return pd.concat(all_dfs, ignore_index=True)
    return pd.DataFrame()


def main():
    ib = IB()
    try:
        print(f"正在连接 TWS [{CONFIG['IB_HOST']}:{CONFIG['IB_PORT']}] ...")
        ib.connect(CONFIG["IB_HOST"], CONFIG["IB_PORT"], clientId=CONFIG["CLIENT_ID"])
    except Exception as e:
        print(f"❌ 连接 TWS 失败，请检查端口是否正确或 TWS 是否开启。错误: {e}")
        return

    try:
        # 动态构建合约
        contract = get_contract_from_config(CONFIG)
        ib.qualifyContracts(contract)
        print(f"✅ 成功加载合约: {contract.symbol}.{contract.currency}")

        csv_path = CONFIG["OUTPUT_CSV"]

        # 检查本地是否有历史 CSV 文件
        if os.path.exists(csv_path):
            df_local = pd.read_csv(csv_path)
            df_local['date'] = pd.to_datetime(df_local['date'])

            if len(df_local) > 1:
                # 丢弃最后一根可能未走完的 K 线
                df_local = df_local.iloc[:-1]
                last_complete_dt = df_local['date'].iloc[-1]

                # 增量拉取
                df_new = fetch_incremental(ib, contract, last_complete_dt, CONFIG)
                df_final = pd.concat([df_local, df_new], ignore_index=True)
            else:
                df_final = fetch_full_history(ib, contract, CONFIG)
        else:
            # 初次运行，全量下载
            df_final = fetch_full_history(ib, contract, CONFIG)

        # 后期清洗：按时间排序并去重
        if not df_final.empty:
            df_final.drop_duplicates(subset=['date'], keep='last', inplace=True)
            df_final.sort_values(by='date', inplace=True)
            df_final.reset_index(drop=True, inplace=True)

            # 关键修复：覆盖写入，不要 mode='a'，否则会重复追加
            df_final.to_csv(csv_path, index=False)

            print(f"\n🎉 数据同步完成！保存至: {csv_path}")
            print(f"📊 当前总数据量: {len(df_final)} 行 | 时间范围: {df_final['date'].min()} 至 {df_final['date'].max()} (UTC)")
        else:
            print("❌ 未能成功获取或合并任何数据。")

    finally:
        ib.disconnect()
        print("已断开与 IB 的连接。")


if __name__ == '__main__':
    main()
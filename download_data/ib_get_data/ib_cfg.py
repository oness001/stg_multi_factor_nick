from datetime import datetime

cfgs = {
        "name": "贵金属对冲系统_pro",
        "test_mode": 0,
        "print_log": 300,
        "per_sleep_ms": 20,
        "channel_signal_name": "cta_signal_channel",
        "rds_cta_stg_log_name": "rds_cta_stg_log",

        'feishu_url':'https://open.feishu.cn/open-apis/bot/v2/hook/44a36198-dabb-4630-8fa4-014eaa82e54f',
        "cl_cfg_path":rf"D:\time_cl_group\时序策略\CTA_base_pro\回测结果\组合信号2025_stc_rsi\zuhe_choose_good_canshu.csv",
        "log_cfg": {
                # 'sink': f'数据运行日志/run_stg_to_pg_base_{datetime.now().strftime("%Y-%m-%d_%H")}.log',
                "level": "INFO",
                # "rotation":"100 MB",  # 日志文件大小达到 10MB 后轮替
                # "retention":"1 days",  # 保留最近 7 天的日志
        },
        "rds_cfg": {
                "host": "47.83.140.255",
                "port": 6379,
                "password": "e7LpFUoMwBzjfPBvJW",
                "decode_responses": 1
                },
        "acc_config_ib": {
                "host": "192.168.31.104",
                # "host": "127.0.0.1",
                "port": 7496,
                "clientId": 6,
                "timeout": 5,
                "readonly": 0
                },
}
stg_symbol_map = {
    "XAGUSD": "SI2603-CME",
    "XAUUSD": "GC2602-CME",
}
data_cfg_ib = {"data_cfg_ib": {

                    "SI2603": { "db_flag": "slv","ex_name": "ib","ex_flag": "_期货",
                                    "contract_info": dict(
                                                        symbol='SI2603',
                                                        lastTradeDateOrContractMonth='20260327',
                                                        secType='FUT',
                                                        conId=700079997,
                                                        localSymbol='SIH6',
                                                        currency='USD',
                                                        exchange='COMEX'
                                                        ),
                                   "ticker_sub":  {"maxsize": 120,"log_inv_s": 1},
                                   "kline_sub": {
                                       # "1min": {"durationStr": "1 D","barSizeSetting": "1 min"},
                                       "15min": {"durationStr": "10 D","barSizeSetting": "15 mins"},
                                       "30min": {"durationStr": "20 D","barSizeSetting": "30 mins"},
                                       # "1h": {"durationStr": "60 D","barSizeSetting": "1 hour"},
                                   },
                           },
                    "GC2602": { "db_flag": "gold","ex_name": "ib","ex_flag": "_期货",
                                "contract_info": dict(
                                                    symbol='GC2602',
                                                    lastTradeDateOrContractMonth='20260225',
                                                    secType='FUT',
                                                    conId=693609539,
                                                    currency='USD',
                                                    exchange='COMEX'
                                                    ),
                               "ticker_sub":  {"maxsize": 120,"log_inv_s": 1},
                               "kline_sub": {
                                   # "1min": {"durationStr": "1 D","barSizeSetting": "1 min"},
                                   "15min": {"durationStr": "10 D","barSizeSetting": "15 mins"},
                                   "30min": {"durationStr": "20 D","barSizeSetting": "30 mins"},
                                   # "1h": {"durationStr": "60 D","barSizeSetting": "1 hour"},
                               },
                           },
                    "XAGUSD": {
                               "ex_name": "ib","db_flag": "slv","ex_flag": "_现货",
                               "contract_info": dict(symbol='XAGUSD',
                                                     secType='CMDTY',
                                                     conId=77124483,
                                                     currency='USD',
                                                     exchange='SMART'),

                               "ticker_sub": {"maxsize": 120,"log_inv_s": 1},
                               "kline_sub": {
                                   # "1min": {"durationStr": "2 D","barSizeSetting": "1 min"},
                                   # "15min": {"durationStr": "10 D","barSizeSetting": "15 mins"},
                                   "30min": {"durationStr": "20 D","barSizeSetting": "30 mins"},
                                   "1h": {"durationStr": "60 D", "barSizeSetting": "1 hour"},
                                        },
                               },
                    "XAUUSD": {
                                   "db_flag": "gold","ex_name": "ib","ex_flag": "_现货",
                                    "contract_info": dict(symbol='XAUUSD',
                                                         secType='CMDTY',
                                                         conId=69067924,
                                                         currency='USD',
                                                         exchange='SMART'),

                                   "ticker_sub":  {"maxsize": 120,"log_inv_s": 1},
                                   "kline_sub": {
                                       # "1min": {"durationStr": "2 D","barSizeSetting": "1 min"},
                                       # "15min": {"durationStr": "10 D","barSizeSetting": "15 mins"},
                                       "30min": {"durationStr": "20 D","barSizeSetting": "30 mins"},
                                       "1h": {"durationStr": "60 D","barSizeSetting": "1 hour"},
                                   },
                               },
                           }
                }


cfgs.update(data_cfg_ib)

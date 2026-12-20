from datetime import datetime

cfgs = {
       "name": "贵金属对冲系统_pro",
       "test_mode": 0,
       "print_log": 300,
       "per_sleep_ms": 20,
       'feishu_url':'https://open.feishu.cn/open-apis/bot/v2/hook/72d187a4-e932-43b9-805b-104cd0a55827',
       "log_cfg": {
                # 'sink': f'运行日志/run_stg_to_pg_base_{datetime.now().strftime("%Y-%m-%d_%H")}.log',
                "level": "INFO",
                # "rotation":"100 MB",  # 日志文件大小达到 10MB 后轮替
                # "retention":"1 days",  # 保留最近 7 天的日志
       },
       "rds_cfg": {
              "host": "127.0.0.1",
              "port": 6379,
              "decode_responses": 1
       },
       "acc_config_ib": {
           "host": "192.168.31.104",
           "port": 7496,
              "clientId": 11,
              "timeout": 5,
              "readonly": 0
       },
       "data_cfg_ib": {
                "XAGUSD": {
                           "db_flag": "slv",
                           "ex_name": "ib",
                           "ex_flag": "_现货",
                            'trade_risk':{'per_trade_value':100,'max_order':1000},

                           "contract_info": dict(symbol='XAGUSD',
                                                 secType='CMDTY',
                                                 conId=77124483,
                                                 currency='USD',
                                                 exchange='SMART'),
                           "ticker_sub": {"is_yes": 1,
                                          "sub_info": {"maxsize": 120,"log_inv_s": 1}
                           },
                           "kline_sub": {
                               "1min": {"durationStr": "2 D",
                                        "barSizeSetting": "1 min"},
                               "15min": {"durationStr": "10 D",
                                         "barSizeSetting": "15 mins"},
                               "30min": {"durationStr": "20 D",
                                         "barSizeSetting": "30 mins"},
                               "1h": {"durationStr": "40 D",
                                         "barSizeSetting": "1 hour"},
                           },
                           "kline_maxsize": 500,
                           "position_sub": {
                               "is_yes": 1
                           },
                           "order_sub": {
                               "is_yes": 1
                           }
                        },
"XAUUSD": {
               "db_flag": "gold",
               "ex_name": "ib",
               "ex_flag": "_现货",
                'trade_risk': {'per_trade_value': 50, 'max_order': 5},

                "contract_info": dict(symbol='XAUUSD',
                                     secType='CMDTY',
                                     conId=69067924,
                                     currency='USD',
                                     exchange='SMART'),
               "ticker_sub": {"is_yes": 1,"sub_info": {"maxsize": 120,"log_inv_s": 1}
               },
               "kline_sub": {

                   "1min": {"durationStr": "2 D",
                            "barSizeSetting": "1 min"},
                   "15min": {"durationStr": "10 D",
                             "barSizeSetting": "15 mins"},
                   "30min": {"durationStr": "20 D",
                             "barSizeSetting": "30 mins"},
                   "1h": {"durationStr": "40 D",
                             "barSizeSetting": "1 hour"},
               },
               "kline_maxsize": 500,
               "position_sub": {
                   "is_yes": 1
               },
               "order_sub": {
                   "is_yes": 1
               }
           },
       }
}
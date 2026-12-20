from datetime import datetime,timedelta
import requests
import pandas as pd
import numpy as np
import time,os
from multiprocessing import Pool
from functools import partial
pd.set_option('display.max_rows', 1000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 100)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.8f' % x)
int_map = {
    "5m": 5 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "30m": 30 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "2h": 2 * 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "6h": 6 * 60 * 60 * 1000,
    "8h": 8 * 60 * 60 * 1000,
    "12h": 12 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}

def trans_time( df, inv,time_col = "candle_begin_time",trans_col ="jicha"):

    df[time_col] = pd.to_datetime(df[time_col], utc=True)
    df[time_col] = pd.to_datetime(df[time_col].apply(lambda t: t.strftime('%Y-%m-%d %H:%M:%S')),utc=True)
    df["open"] = df[trans_col]
    df["high"] = df[trans_col]
    df["low"] = df[trans_col]
    df["close"] = df[trans_col]
    df = df.resample(rule=inv, on=time_col, label='left', closed='left').agg(
        {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            # 'volume': 'sum',
            # "主动买入成交量": "sum"
        })

    df.dropna(subset=['open'], inplace=True)  # 去除一天都没有交易的周期
    df.reset_index(inplace=True)
    return df


def fetch_history_candle_data(proxies, symbol: str, interval: str, start_time: str, end_time: str, limit=1000, exchanges="future"):
    api_url = ''
    if exchanges == 'spot':
        print("spot")
        api_url = f'https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}'

    elif exchanges == 'future':
        print('future')
        api_url = f'https://fapi.binance.com/fapi/v1/klines?symbol={symbol}&interval={interval}&limit={limit}'

    elif exchanges == 'coin_future':
        print("coin_future")
        api_url = f'https://dapi.binance.com/dapi/v1/klines?symbol={symbol}&interval={interval}&limit={limit}'

    else:
        raise Exception('交易所名称请输入以下其中一个：spot, future, coin_future')

    start_time1 = int(datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S').timestamp() * 1000)
    end_time = int(datetime.strptime(end_time, '%Y-%m-%d %H:%M:%S').timestamp() * 1000) if len(end_time) > 0 else int(time.time() * 1000)
    requests.adapters.DEFAULT_RETRIES = 5
    s = requests.session()
    s.keep_alive = False
    df0 = pd.DataFrame()
    while True:
        url = f'{api_url}&startTime={start_time1}&limit={limit}'
        print(url)
        proxies = None if proxies == {} else proxies

        data = s.request(method="GET", url=url, timeout=15, proxies=proxies).json()
        if "code" in data:
            print(data)
            break
        if len(data)==0:
            print(data)
            start_time1 += 1000*60*60*24*10
            time.sleep(0.2)
            print(pd.to_datetime(start_time1, unit="ms", utc=True))


            continue
        start_time1 = data[-1][0]

        # print(time.ctime(data[0][0] / 1000))
        # print(time.ctime(data[-1][0] / 1000))

        df = pd.DataFrame(data)
        # df["candle_begin_time"] = pd.to_datetime(df.iloc[:,0], unit="ms", utc=True)
        print(pd.to_datetime(data[0][0], unit="ms", utc=True),pd.to_datetime(data[-1][0], unit="ms", utc=True))


        # input()
        df0 = pd.concat([df0,df],axis=0)

        if (data[-1][0] > end_time) or data[-1][6] >= (int(time.time() * 1000) - 60 * 1000):
            print(df0.keys())
            df0.columns = ["candle_begin_time", "open", "high", "low", 'close', "volume", "candle_end_time", "成交额(quote_coin)", "成交笔数",
                           "主动买入成交量", "主动买入成交额(quote_coin)", "12"]

            df0 = df0[df0["close"] != "close"].copy()
            df0["candle_begin_time"] = pd.to_datetime(df0["candle_begin_time"], unit="ms", utc=True)
            df0["candle_begin_time"] = pd.to_datetime(
                df0["candle_begin_time"].apply(lambda t: t.strftime('%Y-%m-%d %H:%M:%S')),
                utc=True)
            df0["candle_end_time"] = pd.to_datetime(df0["candle_end_time"], unit="ms", utc=True)
            df0.drop_duplicates(["candle_begin_time"], keep="first", inplace=True)
            df0.sort_values("candle_begin_time", ascending=True, inplace=True)
            df0.reset_index(drop=True, inplace=True)
            break

    return symbol + "+" + interval, df0



def fetch_coin_candle_data(proxies, symbol: str,contractType:str, interval: str, start_time: str, end_time: str, limit=1000, exchanges="future"):
    '''

    :param proxies:
    :param symbol:
    :param interval:
                PERPETUAL 永续合约
                CURRENT_QUARTER 当季交割合约
                NEXT_QUARTER 次季交割合约
    :param start_time:
    :param end_time:
    :param limit:
    :param exchanges:
    :return:
    '''
    api_url = ''

    limit = 200
    if exchanges == 'future':
        print('future')
        api_url = f'https://fapi.binance.com/fapi/v1/continuousKlines?pair={symbol}&contractType={contractType}&interval={interval}'

    elif exchanges == 'coin_future':
        print("coin_future")
        api_url = f'https://dapi.binance.com/dapi/v1/continuousKlines?pair={symbol}&contractType={contractType}&interval={interval}&limit={limit}'

    else:
        raise Exception('交易所名称请输入以下其中一个： future, coin_future')
    start_time = datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S')
    start_time1 = int(int(start_time.timestamp()) * 1000)
    end_time = int(datetime.strptime(end_time, '%Y-%m-%d %H:%M:%S').timestamp() * 1000) if len(end_time) > 0 else int(time.time() * 1000)
    requests.adapters.DEFAULT_RETRIES = 5
    s = requests.session()
    s.keep_alive = False
    url = f'{api_url}&startTime={start_time1}&limit={limit}'
    data = s.request(method="GET", url=url, timeout=15, proxies=proxies).json()
    print( f'{api_url}&startTime={datetime.fromtimestamp(start_time1/1000)}&limit={limit}')
    df = pd.DataFrame(data)
    cc = (df[0].iloc[-1] - df[0].iloc[-2]) * limit

    df0 = pd.DataFrame()
    while True:
        st = start_time1
        et = st + cc
        url = f'{api_url}&startTime={st}&limit={limit}'
        data = s.request(method="GET", url=url, timeout=15, proxies=proxies).json()
        print(data)

        if "code" in data:
            print(data)
            break
        if len(data)==0:
            print(datetime.fromtimestamp(st / 1000), datetime.fromtimestamp(et / 1000))
            print("None")
            start_time1 = st + cc
            continue
        print(f'{api_url}&startTime={datetime.fromtimestamp(st / 1000)}')

        print(datetime.fromtimestamp(st/1000),datetime.fromtimestamp(et/1000))
        start_time1 = data[-1][0]

        df = pd.DataFrame(data)

        time.sleep(0.1)
        df0 = pd.concat([df0,df],axis=0)

        # df0 = df0.append(df, ignore_index=True)

        if (data[-1][0] > end_time) or data[-1][6] >= (int(time.time() * 1000) - 60 * 1000):
            print(df0.keys())
            df0.columns = ["candle_begin_time", "open", "high", "low", 'close', "volume",
                           "candle_end_time", "成交额(quote_coin)", "成交笔数",
                           "主动买入成交量", "主动买入成交额(quote_coin)", "12"]

            df0 = df0[df0["close"] != "close"].copy()
            df0["candle_begin_time"] = pd.to_datetime(df0["candle_begin_time"], unit="ms", utc=True)
            df0["candle_begin_time"] = pd.to_datetime(
                df0["candle_begin_time"].apply(lambda t: t.strftime('%Y-%m-%d %H:%M:%S')),
                utc=True)
            df0["candle_end_time"] = pd.to_datetime(df0["candle_end_time"], unit="ms", utc=True)
            df0.drop_duplicates(["candle_begin_time"], keep="first", inplace=True)
            df0.sort_values("candle_begin_time", ascending=True, inplace=True)
            df0.reset_index(drop=True, inplace=True)
            break

    return symbol + "+" + interval, df0

def fetch_fundrate_candle_data(proxies, symbol: str, start_time: str, end_time: str, exchanges="future"):
    '''

    :param proxies:
    :param symbol:
    :param interval:
                PERPETUAL 永续合约
                CURRENT_QUARTER 当季交割合约
                NEXT_QUARTER 次季交割合约
    :param start_time:
    :param end_time:
    :param limit:
    :param exchanges:
    :return:
    '''
    api_url = ''

    if exchanges == 'future':
        print('future')
        api_url = f'https://fapi.binance.com/fapi/v1/fundingRate?symbol={symbol}&limit={500}'

    elif exchanges == 'coin_future':
        print("coin_future")
        api_url = f'https://dapi.binance.com/dapi/v1/fundingRate?symbol={symbol}&limit={500}'

    else:
        raise Exception('交易所名称请输入以下其中一个： future, coin_future')
    start_time = datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S')
    start_time1 = int(int(start_time.timestamp()) * 1000)
    end_time = int(datetime.strptime(end_time, '%Y-%m-%d %H:%M:%S').timestamp() * 1000) if len(end_time) > 0 else int(time.time() * 1000)
    requests.adapters.DEFAULT_RETRIES = 5
    s = requests.session()
    s.keep_alive = False
    url = f'{api_url}&startTime={start_time1}'
    data = s.request(method="GET", url=url, timeout=15, proxies=proxies).json()
    df = pd.DataFrame(data)
    cc = 14400000000*500
    # print(cc)
    # exit()

    df0 = pd.DataFrame()
    while True:
        st = start_time1
        et = st + cc
        url = f'{api_url}&startTime={st}&endTime={et}'
        data = s.request(method="GET", url=url, timeout=15, proxies=proxies).json()
        # print(data)
        # exit()
        if ("code" in data):
            print(data)
            break
        if (not data):
            print(data)
            continue

        start_time1 = data[-1]["fundingTime"]
        df = pd.DataFrame(data)

        print(datetime.fromtimestamp(st/1000),datetime.fromtimestamp(et/1000))
        # df["fundingTime"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)

        # print(df.head())
        # print(df.tail())

        time.sleep(0.1)
        df0 = pd.concat([df0,df],axis=0)

        if (data[-1]["fundingTime"] > end_time) or data[-1]["fundingTime"] >= (int(time.time() * 1000) - 60 * 1000):
            print(df0.keys())
            df0.columns = ["symbol", "fundingTime", "fundingRate", "markPrice",]

            df0 = df0[df0["markPrice"] != "markPrice"].copy()
            df0["fundingTime"] = pd.to_datetime(df0["fundingTime"], unit="ms", utc=True)
            print(df0.head())
            print(df0.tail())
            print(df0.dtypes)
            df0["fundingTime"] = pd.to_datetime(df0["fundingTime"].apply(lambda t:t.strftime('%Y-%m-%d %H:%M:%S')),utc=True)
            df0.drop_duplicates(["fundingTime"], keep="first", inplace=True)
            df0.sort_values("fundingTime", ascending=True, inplace=True)
            df0.reset_index(drop=True, inplace=True)
            break

    return symbol , df0


def fetch_coin_basis_candle_data0(proxies, symbol: str,contractType:str, interval: str, start_time: str, end_time: str, limit=1000, exchanges="future"):
    '''

    :param proxies:
    :param symbol:
    :param interval:
                PERPETUAL 永续合约
                CURRENT_QUARTER 当季交割合约
                NEXT_QUARTER 次季交割合约
    :param start_time:
    :param end_time:
    :param limit:
    :param exchanges:
    :return:
    '''
    api_url = ''


    if exchanges == 'future':
        print('future')
        api_url = f'https://fapi.binance.com/fapi/v1/basis?pair={symbol}&contractType={contractType}&period={interval}&limit={500}'

    elif exchanges == 'coin_future':
        print("coin_future")
        api_url = f'https://dapi.binance.com/futures/data/basis?pair={symbol}&contractType={contractType}&period={interval}&limit={500}'

    else:
        raise Exception('交易所名称请输入以下其中一个： future, coin_future')
    start_time =datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S') - timedelta(days=200)
    start_time1 = int(start_time.timestamp() * 1000)
    end_time = int(datetime.strptime(end_time, '%Y-%m-%d %H:%M:%S').timestamp() * 1000) if len(end_time) > 0 else int(time.time() * 1000)
    requests.adapters.DEFAULT_RETRIES = 5
    s = requests.session()
    s.keep_alive = False
    st = start_time1
    url = f'{api_url}&startTime={st}'
    data = s.request(method="GET", url=url, timeout=15, proxies=proxies).json()
    df = pd.DataFrame(data)
    cc = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[-2]) * 500

    df0 = pd.DataFrame()
    while True:
        st = start_time1
        et =st+ cc
        url = f'{api_url}&startTime={st}&endTime={et}'
        # print(url)
        data = s.request(method="GET", url=url, timeout=15, proxies=proxies).json()
        if "code" in data:
            print(data["data"])
            break
        df = pd.DataFrame(data)
        df["candle_begin_time"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df0["candle_begin_time"] = pd.to_datetime(df0["candle_begin_time"].apply(lambda t: t.strftime('%Y-%m-%d %H:%M:%S')),
                                            utc=True)

        print(st,"==",datetime.fromtimestamp(st/1000),datetime.fromtimestamp(st/1000+200*24*3600))

        # print(df.head())
        # print(df.tail())
        input()
        start_time1 = df["timestamp"].max()
        df0 = pd.concat([df0,df],axis=0)

        # df0 = df0.append(df, ignore_index=True)
        # print(df0.keys())
        print(start_time1,datetime.fromtimestamp(start_time1/1000),)

        if (start_time1+24*3600*1000 > end_time)|(start_time1+24*3600*1000> int(time.time() * 1000)) :
            df0["candle_begin_time"] = pd.to_datetime(df0["timestamp"], unit="ms", utc=True)
            print(df0.keys())
            # exit()


            df0 = df0[df0["indexPrice"] != "indexPrice"].copy()
            df0["candle_begin_time"] = pd.to_datetime(df0["timestamp"], unit="ms", utc=True)
            df0.drop_duplicates(["candle_begin_time"], keep="first", inplace=True)
            df0.sort_values("candle_begin_time", ascending=True, inplace=True)
            df0.reset_index(drop=True, inplace=True)
            break

    return symbol + "+" + interval, df0

def fetch_coin_basis_candle_data(proxies, symbol: str,contractType:str, interval: str,start_time: str, end_time: str, limit=500, exchanges="future"):

    '''

    :param proxies:
    :param symbol:
    :param interval:
                PERPETUAL 永续合约
                CURRENT_QUARTER 当季交割合约
                NEXT_QUARTER 次季交割合约
    :param start_time:
    :param end_time:
    :param limit:
    :param exchanges:
    :return:
    '''
    api_url = ''
    limit = 1000

    if exchanges == 'future':
        print('future')
        api_url = f'https://fapi.binance.com/fapi/v1/basis?pair={symbol}&contractType={contractType}&period={interval}&limit={limit}'

    elif exchanges == 'coin_future':
        print("coin_future")
        api_url = f'https://dapi.binance.com/futures/data/basis?pair={symbol}&contractType={contractType}&period={interval}&limit={limit}'

    else:
        raise Exception('交易所名称请输入以下其中一个： future, coin_future')
    start_time =datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S')
    start_time1 = int(start_time.timestamp() * 1000)
    end_time = int(datetime.strptime(end_time, '%Y-%m-%d %H:%M:%S').timestamp() * 1000) if len(end_time) > 0 else int(time.time() * 1000)
    requests.adapters.DEFAULT_RETRIES = 5
    s = requests.session()
    s.keep_alive = False
    try:
        data = s.request(method="GET", url=api_url+rf"&endTime={int(time.time() * 1000)}", timeout=15, proxies=proxies).json()
    except Exception as e:
        return symbol + "+" + interval, pd.DataFrame()



    df = pd.DataFrame(data)
    cc = (df["timestamp"].iloc[-1]-df["timestamp"].iloc[-2])*limit
    df0 = pd.DataFrame()
    st = end_time - cc  # -200*24*3600*1000
    et = end_time
    # cc = 1000 * 60 * 60 * 24*3
    tz = 30
    while True:
        print(datetime.fromtimestamp(st / 1000), datetime.fromtimestamp(et / 1000))
        try:
            url = f'{api_url}&endTime={et}&limit={limit}'#&startTime={st}
            data = s.request(method="GET", url=url, timeout=15, proxies=proxies)
            data = data.json()
        except Exception as e:
            print(data,e)
            time.sleep(5)
            if tz > 30:
                tz = 0
                print(symbol,"break!!!")
                break
            else:
                tz += 5
                continue



        if len(data) == 0:
            print(data)
            # print(datetime.fromtimestamp(st / 1000), datetime.fromtimestamp(et / 1000))
            end_time -= 1000 * 60 * 60 * 24 * 30
            time.sleep(0.2)
            continue
        if "code" in data:
            print(data)
            break

        df = pd.DataFrame(data)
        cc = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[-2]) * limit
        df["candle_begin_time"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)


        end_time = df["timestamp"].min()
        st = end_time-cc  # -200*24*3600*1000
        et = end_time
        # print(datetime.fromtimestamp(st/1000),datetime.fromtimestamp(et/1000))
        # input()
        df0 = pd.concat([df0,df],axis=0)

        # df0 = df0.append(df, ignore_index=True)
        # print(df0.keys())
        # print(start_time1,datetime.fromtimestamp(start_time1/1000),)

        if (end_time <start_time1) :
            df0["candle_begin_time"] = pd.to_datetime(df0["timestamp"], unit="ms", utc=True)
            df0["candle_begin_time"] = pd.to_datetime(
            df0["candle_begin_time"].apply(lambda t: t.strftime('%Y-%m-%d %H:%M:%S')),
                utc=True)
            print(df0.keys())
            # exit()


            df0 = df0[df0["indexPrice"] != "indexPrice"].copy()
            df0["candle_begin_time"] = pd.to_datetime(df0["timestamp"], unit="ms", utc=True)
            df0.drop_duplicates(["candle_begin_time"], keep="first", inplace=True)
            df0.sort_values("candle_begin_time", ascending=True, inplace=True)
            df0.reset_index(drop=True, inplace=True)
            break

    return symbol + "+" + interval, df0


def fetch_coin_openInterestHist_candle_data(proxies, symbol: str,contractType:str, interval: str,start_time: str, end_time: str, limit=500, exchanges="future"):
    '''

    :param proxies:
    :param symbol:
    :param interval:
                PERPETUAL 永续合约
                CURRENT_QUARTER 当季交割合约
                NEXT_QUARTER 次季交割合约
    :param start_time:
    :param end_time:
    :param limit:
    :param exchanges:
    :return:
    '''

    if exchanges == 'future':
        print('future')
        api_url = f'https://fapi.binance.com/futures/data/openInterestHist?pair={symbol}&contractType={contractType}&period={interval}&limit={500}'

    elif exchanges == 'coin_future':
        print("coin_future")
        api_url = f'https://dapi.binance.com/futures/data/openInterestHist?pair={symbol}&contractType={contractType}&period={interval}&limit={500}'

    else:
        raise Exception('交易所名称请输入以下其中一个： future, coin_future')
    start_time =datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S')
    start_time1 = int(start_time.timestamp() * 1000)
    end_time = int(datetime.strptime(end_time, '%Y-%m-%d %H:%M:%S').timestamp() * 1000) if len(end_time) > 0 else int(time.time() * 1000)
    requests.adapters.DEFAULT_RETRIES = 5
    s = requests.session()
    s.keep_alive = False
    data = s.request(method="GET", url=api_url, timeout=5, proxies=proxies).json()
    print(data)

    cc = int_map.get(interval)*limit
    print(cc)
    df0 = pd.DataFrame()
    start_time1 = data[0]["timestamp"]

    while True:
        st = start_time1-cc
        et = start_time1
        print(datetime.fromtimestamp(st/1000),datetime.fromtimestamp(et/1000))

        url = f'{api_url}&startTime={st}&endTime={et}'
        data = s.request(method="GET", url=url, timeout=5, proxies=proxies).json()

        if "code" in data:
            if data["code"] == -1130:
                print(data)
                st += cc  # -200*24*3600*1000
                continue
            break
        df = pd.DataFrame(data)
        df["candle_begin_time"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)

        # print(st,"==",datetime.fromtimestamp(st/1000),et,"==",datetime.fromtimestamp(et/1000))
        # print(df.head())
        # print(df.tail())

        # start_time1 = df["timestamp"].max()
        start_time1 = data[0]["timestamp"]
        # st = data[0]["timestamp"]  # -200*24*3600*1000

        print(datetime.fromtimestamp(st/1000),datetime.fromtimestamp(et/1000))
        # input()
        df0 = pd.concat([df0,df],axis=0)

        # df0 = df0.append(df, ignore_index=True)
        # print(df0.keys())
        # print(start_time1,datetime.fromtimestamp(start_time1/1000),)

        # if (start_time1 > end_time)|(start_time1 > int(time.time() * 1000)) |False:
        #     df0["candle_begin_time"] = pd.to_datetime(df0["timestamp"], unit="ms", utc=True)
        #     df0["candle_begin_time"] = pd.to_datetime(
        #     df0["candle_begin_time"].apply(lambda t: t.strftime('%Y-%m-%d %H:%M:%S')),
        #         utc=True)
        #     print(df0.keys())
        #     # exit()
        #
        #
        #     df0 = df0[df0["sumOpenInterestValue"] != "sumOpenInterestValue"].copy()
        #     df0["candle_begin_time"] = pd.to_datetime(df0["timestamp"], unit="ms", utc=True)
        #     df0.drop_duplicates(["candle_begin_time"], keep="first", inplace=True)
        #     df0.sort_values("candle_begin_time", ascending=True, inplace=True)
        #     df0.reset_index(drop=True, inplace=True)
        #     break

    return symbol + "+" + interval, df0


def check_path(p):
    if os.path.exists(p):
        return p
    else:
        os.makedirs(p)
        return p

def reduce_mem_usage(df):
    starttime = time.time()
    numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
    start_mem = df.memory_usage().sum() / 1024 ** 2
    for col in df.columns:
        col_type = df[col].dtypes
        if col_type in numerics:
            c_min = df[col].min()
            c_max = df[col].max()
            if pd.isnull(c_min) or pd.isnull(c_max):
                continue
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
    end_mem = df.memory_usage().sum() / 1024 ** 2
    # print('-- Mem. usage decreased to {:5.2f} Mb ({:.1f}% reduction),time spend:{:2.2f} min'.format(end_mem,
    #                                                                                                        100*(start_mem-end_mem)/start_mem,
    #                                                                                                        (time.time()-starttime)/60))
    return df

def get_coinname(exchanges):


    if exchanges == 'spot':
        print("spot")
        api_url = f'https://api.binance.com/api/v3/exchangeInfo'

    elif exchanges == 'future':
        print('future')
        api_url = f'https://fapi.binance.com/fapi/v1/exchangeInfo'

    elif exchanges == 'coin_future':
        print("coin_future")
        api_url = f'https://dapi.binance.com/dapi/v1/exchangeInfo'

    else:
        raise Exception('交易所名称请输入以下其中一个：spot, future, coin_future')
    s = requests.session()
    s.keep_alive = False
    data = s.request(method="GET", url=api_url, timeout=15, proxies=proxies).json()
    slist = data['symbols']
    # print(slist[0].keys())
    # exit()
    cols = ['symbol', 'pair', 'contractType', 'deliveryDate', 'onboardDate', 'contractStatus']
    ss = []
    # for i in slist:
    #     s0 = {}
    #     for k in cols:
    #         s0[k] = i.get(k)
    #         ss.append(s0)

    data = pd.DataFrame([{ k:i.get(k) for k in cols} for i in slist])
    data["deliveryDate"] = pd.to_datetime(data["deliveryDate"],unit = "ms")
    # print(data)
    # input()
    return data

def get_jiaoge_date(symbol):


    api_url = f'https://dapi.binance.com/futures/data/delivery-price?pair={symbol}'

    s = requests.session()
    s.keep_alive = False
    data = s.request(method="GET", url=api_url, timeout=15, proxies=proxies).json()
    data = pd.DataFrame(data)
    data["deliveryTime"] += 1000*8*60*60
    data["candle_begin_time"] = pd.to_datetime(data["deliveryTime"],unit = "ms")
    # data["candle_begin_time"] += timedelta(hours=8)
    return data

def get_url_data(url, proxies):
    data = requests.get(url=url, timeout=15, proxies=proxies).json()

    return data


def fetch_candle_data_yb(proxies, symbol: str, interval: str, start_time: str, end_time: str, limit=1000, exchanges="future", root_path=""):
    timesleep = 0.5
    if exchanges == 'spot':
        print("spot")
        api_url = f'https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}'

    elif exchanges == 'future':
        print('future')
        api_url = f'https://fapi.binance.com/fapi/v1/klines?symbol={symbol}&interval={interval}&limit={limit}'

    elif exchanges == 'coin_future':
        print("coin_future")
        api_url = f'https://dapi.binance.com/dapi/v1/klines?symbol={symbol}&interval={interval}&limit={limit}'

    else:
        raise Exception('交易所名称请输入以下其中一个：spot, future, coin_future')
    savepath = f"{root_path}" + rf"\{symbol}_{interval}.csv"

    start_time1 = int(datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S').timestamp() * 1000)
    end_time = int(datetime.strptime(end_time, '%Y-%m-%d %H:%M:%S').timestamp() * 1000) if len(end_time) > 0 else int(time.time() * 1000)
    requests.adapters.DEFAULT_RETRIES = 5
    s = requests.session()
    s.keep_alive = False
    data = s.request(method="GET", url=api_url, timeout=15, proxies=proxies).json()
    df = pd.DataFrame(data)
    cc = (df[0].iloc[-1] - df[0].iloc[-2]) * limit
    df0 = pd.DataFrame()
    while True:
        time.sleep(timesleep)
        st = start_time1
        et = st + cc

        url = f'{api_url}&endTime={start_time1}&startTime={start_time1}&limit={limit}'
        # print(url)
        data = s.request(method="GET", url=url, timeout=15, proxies=proxies).json()
        if "code" in data:
            print(pd.to_datetime(start_time1, unit="ms", utc=True))
            # print(data)
            break
        if len(data) == 0:
            # print(data)
            start_time1 += 1000 * 60 * 60 * 24 * 10
            print(pd.to_datetime(start_time1, unit="ms", utc=True))
            continue
        start_time1 = data[-1][0]

        df0 = pd.DataFrame(data)
        df0.columns = ["candle_begin_time", "open", "high", "low", 'close', "volume", "candle_end_time", "成交额(quote_coin)", "成交笔数",
                       "主动买入成交量", "主动买入成交额(quote_coin)", "12"]

        df0 = df0[df0["close"] != "close"].copy()
        df0["candle_begin_time"] = pd.to_datetime(df0["candle_begin_time"], unit="ms", utc=True)
        df0["candle_begin_time"] = pd.to_datetime(
            df0["candle_begin_time"].apply(lambda t: t.strftime('%Y-%m-%d %H:%M:%S')),
            utc=True)
        df0["candle_end_time"] = pd.to_datetime(df0["candle_end_time"], unit="ms", utc=True)
        df0.drop_duplicates(["candle_begin_time"], keep="first", inplace=True)
        df0.sort_values("candle_begin_time", ascending=True, inplace=True)
        df0.reset_index(drop=True, inplace=True)
        df0.to_csv(savepath, mode="a")

        print(symbol, pd.to_datetime(data[0][0], unit="ms", utc=True), pd.to_datetime(data[-1][0], unit="ms", utc=True))

        if (data[-1][0] > end_time) or data[-1][6] >= (int(time.time() * 1000) - 60 * 1000):
            break

    return symbol + "+" + interval, df0


def fetch_history_candle_data_yb(proxies, contractType, symbol: str, interval: str, start_time: str, end_time: str, limit=1000, exchanges="future", root_path=""):
    '''                PERPETUAL 永续合约
            CURRENT_QUARTER 当季交割合约
            NEXT_QUARTER 次季交割合约'''

    timesleep = 1
    if exchanges == 'future':
        print('future')
        api_url = f'https://fapi.binance.com/fapi/v1/continuousKlines?pair={symbol}&contractType={contractType}&interval={interval}'

    elif exchanges == 'coin_future':
        print("coin_future")
        api_url = f'https://dapi.binance.com/dapi/v1/continuousKlines?pair={symbol}&contractType={contractType}&interval={interval}&limit={limit}'

    else:
        raise Exception('交易所名称请输入以下其中一个： future, coin_future')
    savepath = f"{root_path}" + rf"\{symbol}_{interval}.csv"

    start_time = datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S')
    start_time1 = int(int(start_time.timestamp()) * 1000)
    end_time = int(datetime.strptime(end_time, '%Y-%m-%d %H:%M:%S').timestamp() * 1000) if len(end_time) > 0 else int(time.time() * 1000)
    url = f'{api_url}'
    data = get_url_data(url, proxies)
    print(url)
    df = pd.DataFrame(data)
    if df.empty:return
    # print(df)
    cc = (df.iloc[-1,0] - df.iloc[-2,0]) * limit

    while True:

        st = start_time1
        et = st + cc
        url = f'{api_url}&startTime={st}&endTime={et}'
        data = get_url_data(url, proxies)

        if "code" in data:
            print(pd.to_datetime(start_time1, unit="ms", utc=True))
            print(data)
            break
        if len(data) == 0:
            time.sleep(0.5)
            start_time1 = st + cc
            print(pd.to_datetime(start_time1, unit="ms", utc=True))
            continue
        time.sleep(timesleep)

        start_time1 = data[-1][0]
        df0 = pd.DataFrame(data)

        df0.columns = ["candle_begin_time", "open", "high", "low", 'close', "volume",
                       "candle_end_time", "成交额(quote_coin)", "成交笔数",
                       "主动买入成交量", "主动买入成交额(quote_coin)", "12"]

        df0 = df0[df0["close"] != "close"].copy()
        df0["candle_begin_time"] = pd.to_datetime(df0["candle_begin_time"], unit="ms", utc=True)
        df0["candle_begin_time"] = pd.to_datetime(
            df0["candle_begin_time"].apply(lambda t: t.strftime('%Y-%m-%d %H:%M:%S')),
            utc=True)
        df0["candle_end_time"] = pd.to_datetime(df0["candle_end_time"], unit="ms", utc=True)
        df0.drop_duplicates(["candle_begin_time"], keep="first", inplace=True)
        df0.sort_values("candle_begin_time", ascending=True, inplace=True)
        df0.reset_index(drop=True, inplace=True)
        df0.to_csv(savepath, mode="a")

        print(symbol, pd.to_datetime(data[0][0], unit="ms", utc=True), pd.to_datetime(data[-1][0], unit="ms", utc=True))

        if (data[-1][0] > end_time) or data[-1][6] >= (int(time.time() * 1000) - 60 * 1000):
            break

    return symbol + "+" + interval, df0

def fetch_history_candle_data_yb(proxies, contractType, symbol: str, interval: str, start_time: str, end_time: str, limit=1000, exchanges="future", root_path=""):
    '''                PERPETUAL 永续合约
            CURRENT_QUARTER 当季交割合约
            NEXT_QUARTER 次季交割合约'''

    timesleep = 1
    if exchanges == 'future':
        print('future')
        api_url = f'https://fapi.binance.com/fapi/v1/continuousKlines?pair={symbol}&contractType={contractType}&interval={interval}'

    elif exchanges == 'coin_future':
        print("coin_future")
        api_url = f'https://dapi.binance.com/dapi/v1/continuousKlines?pair={symbol}&contractType={contractType}&interval={interval}&limit={limit}'
        api_url = f'https://dapi.binance.com/dapi/v1/klines?symbol={symbol}&interval={interval}&limit={limit}'

    else:
        raise Exception('交易所名称请输入以下其中一个： future, coin_future')
    savepath = f"{root_path}" + rf"\{symbol}_{interval}.csv"

    start_time = datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S')
    start_time1 = int(int(start_time.timestamp()) * 1000)
    end_time = int(datetime.strptime(end_time, '%Y-%m-%d %H:%M:%S').timestamp() * 1000) if len(end_time) > 0 else int(time.time() * 1000)
    url = f'{api_url}'
    data = get_url_data(url, proxies)
    print(url)
    df = pd.DataFrame(data)
    # print(df)
    cc = (df.iloc[-1,0] - df.iloc[-2,0]) * limit

    while True:

        et = end_time
        st = et - cc
        url = f'{api_url}&startTime={st}&endTime={et}'
        data = get_url_data(url, proxies)

        time.sleep(timesleep)
        if "code" in data:
            print(pd.to_datetime(start_time1, unit="ms", utc=True))
            print(data)
            break
        if len(data) == 0:
            time.sleep(0.5)
            end_time = st - cc
            print(pd.to_datetime(start_time1, unit="ms", utc=True))
            continue

        end_time = data[0][0]
        df0 = pd.DataFrame(data)

        df0.columns = ["candle_begin_time", "open", "high", "low", 'close', "volume",
                       "candle_end_time", "成交额(quote_coin)", "成交笔数",
                       "主动买入成交量", "主动买入成交额(quote_coin)", "12"]

        df0 = df0[df0["close"] != "close"].copy()
        df0["candle_begin_time"] = pd.to_datetime(df0["candle_begin_time"], unit="ms", utc=True)
        df0["candle_begin_time"] = pd.to_datetime(
            df0["candle_begin_time"].apply(lambda t: t.strftime('%Y-%m-%d %H:%M:%S')),
            utc=True)
        df0["candle_end_time"] = pd.to_datetime(df0["candle_end_time"], unit="ms", utc=True)
        df0.drop_duplicates(["candle_begin_time"], keep="first", inplace=True)
        df0.sort_values("candle_begin_time", ascending=True, inplace=True)
        df0.reset_index(drop=True, inplace=True)
        df0.to_csv(savepath, mode="a")
        # print(end_time,type(end_time))

        print(symbol, pd.to_datetime(data[0][0], unit="ms", utc=True), pd.to_datetime(data[0][-1], unit="ms", utc=True))

        if (end_time < start_time1) :
            break

    return symbol + "+" + interval, df0


def main(proxies, contractType, coins_list, interval, start_time, end_time, limit, exchanges, root_path):
    # coins_list[ 'SOLUSD', 'FTMUSD', 'SANDUSD', 'MANAUSD', 'AVAXUSD', 'GALAUSD', 'MATICUSD', 'NEARUSD', 'ATOMUSD',
    #             'AAVEUSD', 'AXSUSD', 'ROSEUSD', 'XTZUSD', 'ICXUSD', 'ALGOUSD', 'RUNEUSD', 'APEUSD', 'VETUSD',
    #             'ZILUSD', 'KNCUSD', 'GMTUSD', 'OPUSD', 'ENSUSD', 'CHZUSD', 'APTUSD', 'WIFUSD']
    for symbol0 in coins_list[:]:
        savepath = f"{root_path}" + rf"\{symbol0}_{interval}.csv"

        if os.path.exists(rf"{savepath}"):continue
        fetch_history_candle_data_yb(proxies,contractType, symbol0, interval, start_time, end_time, limit, exchanges,root_path)

def update_hangye_fenlei():
    def get_url(url):
        try:
            requests.adapters.DEFAULT_RETRIES = 5
            s = requests.session()
            s.keep_alive = False
            data = s.request(method="GET", url=url, timeout=15, proxies=proxies).json()
        except Exception as e:

            data = {}

        return data
    # 行业分类
    url = f"https://fapi.binance.com/fapi/v1/exchangeInfo"
    df = pd.DataFrame(get_url(url).get("symbols"))[["symbol", "pair", "status", "contractType", "quoteAsset", "underlyingSubType"]]
    df = df[df["status"] == "TRADING"]
    df = df[df["contractType"] == "PERPETUAL"]
    df = df[df["quoteAsset"] == "USDT"]
    df["underlyingSubType"] = df["underlyingSubType"].apply(lambda x: np.array(x)[0] if len(x) > 0 else "未分类")
    df = df.sort_values("underlyingSubType").reset_index(drop=True)
    hangye_map = {k:v for k, v in zip([ix for ix, _ in enumerate(df["underlyingSubType"].unique())], df["underlyingSubType"].unique())}
    dict00 = {k: v for k, v in zip(df["symbol"].tolist(), df["underlyingSubType"].tolist())}
    print(hangye_map)
    print(dict00)
    print(df["underlyingSubType"].unique())
    df00= df[["symbol",'underlyingSubType']]
    print(df00)
    # df00.to_csv('分类.csv')

    return dict00




if __name__ == '__main__':

    os.environ['HTTP_PROXY'] = 'http://127.0.0.1:1080'
    os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:1080'
    proxies = {'http': 'http://127.0.0.1:1080',
               'https': 'http://127.0.0.1:1080'}

    if 11 == 1:
        update_hangye_fenlei()

    if 11 == 1:

        proxies = {'http': 'http://127.0.0.1:1080',
                   'https': 'http://127.0.0.1:1080'}

        data = requests.get(url=f'https://dapi.binance.com/dapi/v1/exchangeInfo',
                            timeout=15, proxies=proxies).json()

        sbs = [i.get("symbol") for i in data["symbols"] if str(i.get("symbol")).endswith("_PERP")]
        sbs_spot = [i.replace("_PERP", "T") for i in sbs]
        sbs_0 = [i.replace("_PERP", "") for i in sbs]
        start_time = "2021-1-1 00:00:00"
        end_time = "2024-7-30 00:00:00"
        coins_list = sbs  # sbs_0
        contractType = "PERPETUAL"
        interval = "1h"
        limit = 1000
        exchanges = "coin_future"
        print(sbs_0)

        root_path = rf"E:\test_sys\套利_数据计算\bn_coin_data\{exchanges.upper()}_{contractType}_{interval}_{start_time[:-9]}_{end_time[:-9]}"
        root_path = check_path(p=root_path)
        main(proxies, contractType, coins_list, interval, start_time, end_time, limit, exchanges, root_path)

        exit()

        inv0 = "1h"
        start_time = "2022-1-1 00:00:00"
        end_time = "2024-6-1 00:00:00"
        # ===创建交易所
        proxy_host = "127.0.0.1"  # 如果没有就设置为"", 如果有就设置为你的代理主机如：127.0.0.1
        proxy_port = 1080  # 0
        proxies = {}
        if proxy_host and proxy_port:
            proxy = f'http://{proxy_host}:{proxy_port}'
            proxies = {'http': proxy, 'https': proxy}

        s = requests.session()
        data = s.request(method="GET", url="https://fapi.binance.com/fapi/v1/indexInfo?symbol=BTCDOMUSDT", timeout=15, proxies=proxies).json()
        print(data)
        print(pd.DataFrame(data["baseAssetList"]))

    # jiaogetime
    if 11 == 1:
        # ===创建交易所
        proxy_host = "127.0.0.1"  # 如果没有就设置为"", 如果有就设置为你的代理主机如：127.0.0.1
        proxy_port = 11235  # 0

        proxies = {}
        if proxy_host and proxy_port:
            proxy = f'http://{proxy_host}:{proxy_port}'
            proxies = {'http': proxy, 'https': proxy}

        sbs = ['BTCUSD']
        root_path = rf"E:\projects_save_210118\套利_数据计算\jiaogetime"
        root_path = check_path(p=root_path)

        df = get_jiaoge_date(symbol="BTCUSD")
        df.to_csv(os.path.join(root_path,"BTCUSD_jiaoge.csv"))
        print(df)

        # df = get_coinname(exchanges)
    # fundingrate
    if 11 == 1:
        # ===创建交易所
        proxy_host = "127.0.0.1"  # 如果没有就设置为"", 如果有就设置为你的代理主机如：127.0.0.1
        proxy_port = 1080  # 0

        proxies = {}
        if proxy_host and proxy_port:
            proxy = f'http://{proxy_host}:{proxy_port}'
            proxies = {'http': proxy, 'https': proxy}

        exchanges = "coin_future"  # "coin_future","spot"
        start_time = "2019-1-1 00:00:00"
        end_time = "2024-10-25 00:00:00"
        inv0 = "1h"
        sbs = get_coinname(exchanges)
        sbs = [s0 for s0 in sbs["symbol"].tolist() if "PERP" in s0]
        print(sbs)

        # exit()
        #'BTCUSD_PERP','ETHUSD_PERP', 'LINKUSD_PERP', 'BNBUSD_PERP', 'TRXUSD_PERP', 'DOTUSD_PERP', 'ADAUSD_PERP', 'EOSUSD_PERP', 'LTCUSD_PERP',
        sbs = [  'BCHUSD_PERP', 'XRPUSD_PERP', 'ETCUSD_PERP', 'FILUSD_PERP', 'EGLDUSD_PERP', 'DOGEUSD_PERP', 'UNIUSD_PERP', 'THETAUSD_PERP', 'XLMUSD_PERP', 'SOLUSD_PERP', 'FTMUSD_PERP', 'SANDUSD_PERP', 'MANAUSD_PERP', 'AVAXUSD_PERP', 'GALAUSD_PERP', 'NEARUSD_PERP', 'ATOMUSD_PERP', 'AAVEUSD_PERP', 'AXSUSD_PERP', 'ROSEUSD_PERP', 'XTZUSD_PERP', 'ICXUSD_PERP', 'ALGOUSD_PERP', 'RUNEUSD_PERP', 'APEUSD_PERP', 'VETUSD_PERP', 'ZILUSD_PERP', 'KNCUSD_PERP', 'GMTUSD_PERP', 'OPUSD_PERP', 'ENSUSD_PERP', 'CHZUSD_PERP', 'APTUSD_PERP', 'WIFUSD_PERP', 'DOGSUSD_PERP', 'SUIUSD_PERP', 'WLDUSD_PERP']


        exchanges = "coin_future"  # "coin_future","spot"
        root_path = rf"E:\data_record\bn_coin_data_fundingrate\{inv0}_{exchanges}_fundingrate_{start_time[:-9]}_{end_time[:-9]}"
        root_path = check_path(p=root_path)
        if 1:
            for s0 in sbs[:]:
                print(s0)
                savepath = f"{root_path}" + rf"\{s0}_{inv0}.csv"
                _, res = fetch_fundrate_candle_data(proxies, symbol=s0,start_time=start_time, end_time=end_time,exchanges=exchanges)

                res = res[['symbol', 'fundingTime', 'fundingRate', 'markPrice']].copy()
                # res['fundingTime'] = res['fundingTime'].shift(-1)

                # print(res.keys())
                print(res.head(5))
                print(res.tail(5))
                # input()
                res.to_csv(savepath, mode="w")
                print(savepath)


                # if os.path.exists(savepath):
                #     print(f"{root_path}"+rf"\{s0}_{inv0}.csv")
                #     df = pd.read_csv(savepath)
                #     df = df[['candle_begin_time', 'open', 'high',
                #            'low', 'close', 'volume', 'candle_end_time', '成交额(quote_coin)', '成交笔数',
                #            '主动买入成交量', '主动买入成交额(quote_coin)', '12']].copy()
                #     df = df[df["candle_begin_time"]!="candle_begin_time"].copy()
                #     df = df[df["open"]!="open"].copy()
                #     df["candle_begin_time"] = pd.to_datetime(df["candle_begin_time"],utc=True)
                #     df = df.drop_duplicates("candle_begin_time",keep="last")
                #     df = df.sort_values("candle_begin_time")
                #     df = df.reset_index(drop=True)
                #     # df = reduce_mem_usage(df)
                #     print(df.keys())
                #     print(df.tail())
                #     df.to_csv(savepath,mode="w")
                #
                #     print(s0)
        if 0:
            for s0 in sbs[:]:
                print(s0)
                savepath = f"{root_path}" + rf"\{s0}_{inv0}.csv"
                if os.path.exists(savepath):
                    print(f"{root_path}" + rf"\{s0}_{inv0}.csv")
                    df = pd.read_csv(savepath)
                    df = df[['candle_begin_time', 'open', 'high',
                             'low', 'close', 'volume', 'candle_end_time', '成交额(quote_coin)', '成交笔数',
                             '主动买入成交量', '主动买入成交额(quote_coin)', '12']].copy()
                    df = df[df["candle_begin_time"] != "candle_begin_time"].copy()
                    df = df[df["open"] != "open"].copy()
                    df["candle_begin_time"] = pd.to_datetime(df["candle_begin_time"], utc=True)
                    df = df.drop_duplicates("candle_begin_time", keep="last")
                    df = df.sort_values("candle_begin_time")
                    df = df.reset_index(drop=True)
                    # df = reduce_mem_usage(df)
                    print(df.keys())
                    print(df.tail())
                    df.to_csv(savepath, mode="w")

                    print(s0)

    # basis
    if 11 == 1:

        sbs = ['OPUSD']
        exchanges = "coin_future"  # "coin_future","spot"
        inv0 = "1m"
        rule = "1h"
        start_time = "2026-1-1 00:00:00"
        end_time = "2024-8-1 00:00:00"

        contractType = "CURRENT_QUARTER"  # "PERPETUAL" #"NEXT_QUARTER","CURRENT_QUARTER"
        root_path = rf"/home/ec2-user/nick/bn_coin_data/{inv0}_{exchanges}_{contractType}_basis_{start_time[:-9]}_{end_time[:-9]}"

        root_path = check_path(p=root_path)
        for s0 in sbs[:]:
            print(s0)
            savepath = os.path.join(f"{root_path}" ,rf"{s0}_{inv0}.csv")
            print(savepath)

            if os.path.exists(savepath):
                df = pd.read_csv(savepath)
                df["candle_begin_time"] = pd.to_datetime(df["candle_begin_time"], utc=True)
                df = df[df["candle_begin_time"] != "candle_begin_time"].copy()
                df = df.drop_duplicates("candle_begin_time", keep="last")
                df = df.sort_values("candle_begin_time")
                df = df.reset_index(drop=True)
                df["open"] = df["basisRate"].astype(float)
                df["close"] = df["basisRate"].astype(float)
                df["high"] = df["basisRate"].astype(float)
                df["low"] = df["basisRate"].astype(float)
                df.to_csv(savepath, mode="w")
                root_path0 = rf"/home/ec2-user/nick/bn_coin_data/{rule}_by{inv0}_{exchanges}_{contractType}_basis_{start_time[:-9]}_{end_time[:-9]}"
                root_path0 = check_path(p=root_path0)
                pp = os.path.join(f"{root_path0}", rf"{s0}_{rule}.csv")
                if not os.path.exists(pp):
                    df = df.resample(rule=rule, on="candle_begin_time", label='left', closed='left').agg({
                        "basisRate": "mean",
                        "open": "first",
                        "close": "last",
                        "high": "max",
                        "low": "min",
                    }).reset_index(drop=False)
                    df.to_csv(pp)
                continue
            print(savepath)
            _, res = fetch_coin_basis_candle_data(proxies, symbol=s0, contractType=contractType, interval=inv0,
                                                  start_time=start_time, end_time=end_time,
                                                  limit=1000, exchanges=exchanges)
            if not res.empty:
                res = res[['contractType', 'pair', 'candle_begin_time', 'indexPrice', 'futuresPrice', 'basis', 'basisRate',
                           'annualizedBasisRate', 'timestamp']].copy()
                res.to_csv(savepath, mode="w")

    if 11 == 1:

        proxies = {}
        if proxy_host and proxy_port:
            proxy = f'http://{proxy_host}:{proxy_port}'
            proxies = {'http': proxy, 'https': proxy}

        exchanges = "coin_future"  # "coin_future","spot"

        sbs = ['OPUSD', ]
        start_time = "2024-1-1 00:00:00"
        end_time = "2024-8-1 00:00:00"

        exchanges = "coin_future"  # "coin_future","spot"
        contractType = "CURRENT_QUARTER"
        contractType = "NEXT_QUARTER"
        root_path = rf"D:\test_sys\backtest\套利_数据计算\bn_data\{inv0}_{exchanges}_{contractType}_openInterest_{start_time[:-9]}_{end_time[:-9]}"
        root_path = check_path(p=root_path)
        if 1:
            for s0 in sbs[:]:
                print(s0)
                savepath = f"{root_path}" + rf"\{s0}_{inv0}.csv"
                _, res = fetch_coin_openInterestHist_candle_data(proxies, symbol=s0, contractType = contractType,interval=inv0,
                                                   start_time=start_time, end_time=end_time,
                                                   limit=1000, exchanges=exchanges)

                res = res[['contractType','pair','candle_begin_time', 'indexPrice', 'futuresPrice','basis', 'basisRate',
                            'annualizedBasisRate', 'timestamp']].copy()


                res.to_csv(savepath, mode="w")
    # 近期合约
    if 11 == 1:
        # ===创建交易所
        proxy_host = "127.0.0.1"  # 如果没有就设置为"", 如果有就设置为你的代理主机如：127.0.0.1
        proxy_port = 1080  # 0

        proxies = {}
        if proxy_host and proxy_port:
            proxy = f'http://{proxy_host}:{proxy_port}'
            proxies = {'http': proxy, 'https': proxy}

        sbs = [
            'BTCUSD', ]
        inv0 = "30m"
        start_time = "2022-12-1 00:00:00"
        end_time = "2023-12-31 00:00:00"
        # start_time = "2021-1-1 00:00:00"
        # end_time = "2024-1-1 00:00:00"

        exchanges = "coin_future"  # "coin_future","spot"
        contractType = "NEXT_QUARTER"
        contractType = "CURRENT_QUARTER"
        root_path = rf"E:\data_record\bn_交割合约_data\{contractType}-{inv0}_{exchanges}_{start_time[:-9]}_{end_time[:-9]}"
        root_path = check_path(p=root_path)
        if 1:
            for s0 in sbs[:]:
                print(s0)
                savepath = f"{root_path}" + rf"\{s0}_{inv0}.csv"
                _, res = fetch_coin_candle_data(proxies, symbol=s0, contractType = contractType,interval=inv0,
                                                   start_time=start_time, end_time=end_time,
                                                   limit=1000, exchanges=exchanges)

                res = res[['candle_begin_time', 'open', 'high',
                           'low', 'close', 'volume', 'candle_end_time',
                           '成交额(quote_coin)', '成交笔数',
                           '主动买入成交量', '主动买入成交额(quote_coin)', '12']].copy()

                res.to_csv(savepath, mode="a")

        if 0:
            for s0 in sbs[:]:
                print(s0)
                savepath = f"{root_path}" + rf"\{s0}_{inv0}.csv"
                if os.path.exists(savepath):
                    print(f"{root_path}" + rf"\{s0}_{inv0}.csv")
                    df = pd.read_csv(savepath)
                    df = df[['candle_begin_time', 'open', 'high',
                             'low', 'close', 'volume', 'candle_end_time', '成交额(quote_coin)', '成交笔数',
                             '主动买入成交量', '主动买入成交额(quote_coin)', '12']].copy()
                    df = df[df["candle_begin_time"] != "candle_begin_time"].copy()
                    df = df[df["open"] != "open"].copy()
                    df["candle_begin_time"] = pd.to_datetime(df["candle_begin_time"], utc=True)
                    df = df.drop_duplicates("candle_begin_time", keep="last")
                    df = df.sort_values("candle_begin_time")
                    df = df.reset_index(drop=True)
                    # df = reduce_mem_usage(df)
                    print(df.keys())
                    print(df.tail())
                    df.to_csv(savepath, mode="w")

                    print(s0)
    # 近期合约
    if 11 == 1:
        # ===创建交易所
        proxy_host = "127.0.0.1"  # 如果没有就设置为"", 如果有就设置为你的代理主机如：127.0.0.1
        proxy_port = 1080  # 0

        proxies = {}
        if proxy_host and proxy_port:
            proxy = f'http://{proxy_host}:{proxy_port}'
            proxies = {'http': proxy, 'https': proxy}

        sbs = get_coinname(exchanges="future")
        sbs = sbs["symbol"].tolist()

        print(sbs)
        exit()
        sbs = [
            'BTCUSD', ]
        # inv0 = "30m"
        # start_time = "2022-12-1 00:00:00"
        # end_time = "2023-12-31 00:00:00"
        # start_time = "2021-1-1 00:00:00"
        # end_time = "2024-1-1 00:00:00"

        exchanges = "coin_future"  # "coin_future","spot"
        contractType = "CURRENT_QUARTER"
        contractType = "NEXT_QUARTER"
        root_path = rf"D:\test_sys\套利_数据计算\bn_data\{contractType}_{inv0}_{exchanges}_{start_time[:-9]}_{end_time[:-9]}"
        root_path = check_path(p=root_path)
        if 1:
            for s0 in sbs[:]:
                print(s0)
                savepath = f"{root_path}" + rf"\{s0}_{inv0}.csv"
                _, res = fetch_coin_candle_data(proxies, symbol=s0, contractType = contractType,interval=inv0,
                                                   start_time=start_time, end_time=end_time,
                                                   limit=1000, exchanges=exchanges)

                res = res[['candle_begin_time', 'open', 'high',
                           'low', 'close', 'volume', 'candle_end_time',
                           '成交额(quote_coin)', '成交笔数',
                           '主动买入成交量', '主动买入成交额(quote_coin)', '12']].copy()

                res.to_csv(savepath, mode="a")

        if 0:
            for s0 in sbs[:]:
                print(s0)
                savepath = f"{root_path}" + rf"\{s0}_{inv0}.csv"
                if os.path.exists(savepath):
                    print(f"{root_path}" + rf"\{s0}_{inv0}.csv")
                    df = pd.read_csv(savepath)
                    df = df[['candle_begin_time', 'open', 'high',
                             'low', 'close', 'volume', 'candle_end_time', '成交额(quote_coin)', '成交笔数',
                             '主动买入成交量', '主动买入成交额(quote_coin)', '12']].copy()
                    df = df[df["candle_begin_time"] != "candle_begin_time"].copy()
                    df = df[df["open"] != "open"].copy()
                    df["candle_begin_time"] = pd.to_datetime(df["candle_begin_time"], utc=True)
                    df = df.drop_duplicates("candle_begin_time", keep="last")
                    df = df.sort_values("candle_begin_time")
                    df = df.reset_index(drop=True)
                    # df = reduce_mem_usage(df)
                    print(df.keys())
                    print(df.tail())
                    df.to_csv(savepath, mode="w")

                    print(s0)
    # 现货/永续
    if 1 == 1:
        # ===创建交易所
        proxy_host = "127.0.0.1"  # 如果没有就设置为"", 如果有就设置为你的代理主机如：127.0.0.1
        proxy_host = ""  # 如果没有就设置为"", 如果有就设置为你的代理主机如：127.0.0.1
        proxy_port = 0  # 0

        proxies = {}
        if proxy_host and proxy_port:
            proxy = f'http://{proxy_host}:{proxy_port}'
            proxies = {'http': proxy, 'https': proxy}
        else:
            proxies = {'http': None, 'https': None}

        start_time = "2025-08-01 00:00:00"
        start_time = "2026-11-20 00:00:00"
        end_time = "2026-12-15 00:00:00"

        sbs = ['BTCUSDT','ETHUSDT',"DOGEUSDT"]
        # sbs = ['ETHUSDT']
        # sbs = get_coinname(exchanges="coin_future")
        # sbs = sbs["symbol"].tolist()
        # print(sbs)
        # exit()
        inv0 = '5m'
        inv0 = '15m'
        print(sbs)
        exchanges = "future" # "coin_future","spot"
        root_path = rf"D:\data_record\{exchanges}_{inv0}"
        root_path = rf"D:\贵金属_data\comex_15min"
        root_path = check_path(p=root_path)
        if 10 == 1:
            for s0 in sbs[:]:
                print(s0)
                savepath = f"{root_path}" + rf"\{s0.replace('USDT','MAIN')}_15min.csv"
                # s0 = "DOGEUSDT"

                _, res = fetch_history_candle_data(proxies,
                                                   symbol=s0, interval=inv0,
                                                   start_time=start_time, end_time=end_time,
                                                   limit=1000, exchanges=exchanges)

                res = res[['candle_begin_time', 'open', 'high',
                           'low', 'close', 'volume', 'candle_end_time', '成交额(quote_coin)', '成交笔数',
                           '主动买入成交量', '主动买入成交额(quote_coin)', '12']].copy()

                # print(res.keys())
                # print(res.tail())
                # # input()
                res.to_csv(savepath, mode="a")

                # if os.path.exists(savepath):
                #     print(f"{root_path}"+rf"\{s0}_{inv0}.csv")
                #     df = pd.read_csv(savepath)
                #     df = df[['candle_begin_time', 'open', 'high',
                #            'low', 'close', 'volume', 'candle_end_time', '成交额(quote_coin)', '成交笔数',
                #            '主动买入成交量', '主动买入成交额(quote_coin)', '12']].copy()
                #     df = df[df["candle_begin_time"]!="candle_begin_time"].copy()
                #     df = df[df["open"]!="open"].copy()
                #     df["candle_begin_time"] = pd.to_datetime(df["candle_begin_time"],utc=True)
                #     df = df.drop_duplicates("candle_begin_time",keep="last")
                #     df = df.sort_values("candle_begin_time")
                #     df = df.reset_index(drop=True)
                #     # df = reduce_mem_usage(df)
                #     print(df.keys())
                #     print(df.tail())
                #     df.to_csv(savepath,mode="w")
                #
                #     print(s0)
        if 1==1:
            print(rf"===="*10)
            for s0 in sbs[:]:
                savepath = f"{root_path}" + rf"\{s0.replace('USDT','MAIN')}_15min.csv"

                if os.path.exists(savepath):
                    print(f"{root_path}" + rf"\{s0}.csv")
                    df = pd.read_csv(savepath)
                    df = df[['candle_begin_time', 'open', 'high',
                             'low', 'close', 'volume', 'candle_end_time', '成交额(quote_coin)', '成交笔数',
                             '主动买入成交量', '主动买入成交额(quote_coin)', '12']].copy()
                    col = ['open', 'high', 'low', 'close', 'volume', '成交额(quote_coin)', '成交笔数', '主动买入成交量', '主动买入成交额(quote_coin)']
                    df = df[df["candle_begin_time"] != "candle_begin_time"].copy()
                    df = df[df["open"] != "open"].copy()
                    df["candle_begin_time"] = pd.to_datetime(df["candle_begin_time"], utc=True)
                    df = df.drop_duplicates("candle_begin_time", keep="last")
                    df = df.sort_values("candle_begin_time")
                    df[col] = df[col].astype(float)
                    df = df.reset_index(drop=True)
                    # df = reduce_mem_usage(df)
                    print(s0)
                    print(df.keys())
                    print(df.head())
                    print(df.tail())
                    df.to_csv(savepath, mode="w")
                    continue

                    df = df.resample(on='candle_begin_time',rule='30min',label='left',closed='left').agg({
                        "open": "first",
                        "high": "max",
                        "low": "min",
                        "close": "last",
                        "volume": "sum",
                        "成交额(quote_coin)": "sum",
                        "成交笔数": "sum",
                        "主动买入成交量": "sum",
                        "主动买入成交额(quote_coin)": "sum",
                    }).reset_index(drop=False)
                    print(df.tail())
                    pp = root_path.replace(inv0,"30min")
                    pp = check_path(pp)
                    savepath = f"{pp}" + rf"\{s0}.csv"
                    df.to_csv(savepath, mode="w")



    if True == 11:
        inv0 = "1h"
        start_time = "2020-1-1 00:00:00"
        end_time = "2024-7-1 00:00:00"
        s = requests.session()
        s.keep_alive = False
        data = s.request(method="GET", url=f'https://dapi.binance.com/dapi/v1/exchangeInfo',
                         timeout=15, proxies=proxies).json()

        sbs = [i.get("symbol") for i in data["symbols"] if str(i.get("symbol")).endswith("_PERP")]
        sbs_spot = [i.replace("_PERP","T") for i in sbs ]
        sbs_0 = [i.replace("_PERP","") for i in sbs ]
        print(sbs)
        print(sbs_0)
        # exit()
        # exit()
        # # print(sbs_spot)
        # # exit()

        # ===创建交易所
        proxy_host = "127.0.0.1"  # 如果没有就设置为"", 如果有就设置为你的代理主机如：127.0.0.1
        proxy_port = 1080  # 0
        proxies = {}
        if proxy_host and proxy_port:
            proxy = f'http://{proxy_host}:{proxy_port}'
            proxies = {'http': proxy, 'https': proxy}

        exchanges = "coin_future" # "coin_future","spot"
        root_path = rf"E:\test_sys\套利_数据计算\bn_coin_data\{exchanges.upper()}_{inv0}_{start_time[:-9]}_{end_time[:-9]}"
        root_path = check_path(p=root_path)
        # for s0 in sbs_spot[:]:
        sbs = [ 'AAVEUSD_PERP']
        sbs = sbs
        for s0 in sbs[:]:
            print(s0)
            savepath = f"{root_path}" + rf"\{s0}_{inv0}.csv"

            _, res = fetch_history_candle_data(proxies, symbol=s0, interval=inv0,
                                               start_time=start_time, end_time=end_time,
                                               limit=1000, exchanges=exchanges)

            time.sleep(0.5)
            res = res[['candle_begin_time', 'open', 'high',
                       'low', 'close', 'volume', 'candle_end_time', '成交额(quote_coin)', '成交笔数',
                       '主动买入成交量', '主动买入成交额(quote_coin)', '12']].copy()

            res.to_csv(savepath, mode="w")

    if True == 11:
        s = requests.session()
        data = s.request(method="GET", url="https://fapi.binance.com/fapi/v1/indexInfo?symbol=BTCDOMUSDT", timeout=15, proxies=proxies).json()
        # data = [i.update(i.get("baseAssetList")) for i in data ]
        # data = [i.get("baseAssetList")for i in data ]
        df0 = pd.DataFrame(data.get("baseAssetList"))
        df0["index_symbol"] = data.get("symbol")
        df0["time"] = data.get("time")
        df0["component"] = data.get("component")
        df0["symbol"]=df0["quoteAsset"]+"USDT"


        df_infores = s.request(method="GET", url=f'https://fapi.binance.com/fapi/v1/exchangeInfo', timeout=15, proxies=proxies).json()
        r = df_infores["symbols"]
        df_info = pd.DataFrame()


        for i in r:
            min_notional = i["filters"][-2]["notional"]
            df_info.loc[i.get("symbol"),"symbol"] = i.get("symbol")
            df_info.loc[i.get("symbol"),"minnotional"] = min_notional
            df_info.loc[i.get("symbol"),"MARKET_LOT_SIZE_minQty"] = i["filters"][-5]["minQty"]
            df_info.loc[i.get("symbol"),"MARKET_LOT_SIZE_stepSize"] = i["filters"][-5]["stepSize"]
            df_info.loc[i.get("symbol"),"LOT_SIZE_minQty"] = i["filters"][2]["minQty"]
            df_info.loc[i.get("symbol"),"LOT_SIZE_stepSize"] = i["filters"][2]["stepSize"]
            df_info.loc[i.get("symbol"),"maintMarginPercent"] = i["maintMarginPercent"]
            df_info.loc[i.get("symbol"),"requiredMarginPercent"] = i["requiredMarginPercent"]

        df_info = df_info.reset_index(drop=True)
        df_info[['minnotional', 'MARKET_LOT_SIZE_minQty', 'MARKET_LOT_SIZE_stepSize',
               'LOT_SIZE_minQty', 'LOT_SIZE_stepSize']] = df_info[['minnotional', 'MARKET_LOT_SIZE_minQty', 'MARKET_LOT_SIZE_stepSize',
               'LOT_SIZE_minQty', 'LOT_SIZE_stepSize']].map(lambda x:float(x) )


        all_coin = list(df0["symbol"].unique())
        all_coin.append("BTCUSDT")
        all_coin.append("BTCDOMUSDT")
        # for i in r.keys():
        #     print(i )
        #     print(r["filters"])
        # input()

        df_tick = s.request(method="GET", url=f'https://fapi.binance.com/fapi/v1/ticker/bookTicker', timeout=15, proxies=proxies).json()
        df_tick = pd.DataFrame(df_tick)
        df_tick["bidPrice"] = df_tick["bidPrice"].astype(float)
        print(df_tick)
        # exit()

        data1 = s.request(method="GET", url="https://fapi.binance.com/fapi/v1/premiumIndex", timeout=15, proxies=proxies).json()
        df1 = pd.DataFrame(data1)
        df = pd.merge( df_info[df_info["symbol"].isin(all_coin)],df_tick,on="symbol",how="left")
        print(df)
        df = pd.merge( df,df0,on="symbol",how="left")
        df["weightInPercentage"] = df["weightInPercentage"].astype(float)
        df =df.sort_values("weightInPercentage")

        con =  df["bidPrice"] * df["MARKET_LOT_SIZE_stepSize"]>df["minnotional"]
        df.loc[~con,"MARKET_LOT_SIZE_minQty"] = df["MARKET_LOT_SIZE_minQty"]+df["MARKET_LOT_SIZE_stepSize"]
        df.loc[~con,"LOT_SIZE_minQty"] = df["LOT_SIZE_minQty"]+ df["LOT_SIZE_stepSize"]
        df_test = pd.DataFrame()
        for cash0 in range(5200,4000,-5):
            df["weightInPercentage_cash2"]=cash0*df["weightInPercentage"]
            df["all_cash2"]= df["weightInPercentage_cash2"].cumsum()
            df["coin0"]= df["weightInPercentage_cash2"]/df["bidPrice"]
            df["can_trade?"]= (df["coin0"]> df["LOT_SIZE_minQty"] )&(df["all_cash2"]> df["minnotional"])
            df["trade_coin"]= (df["coin0"]//df["LOT_SIZE_minQty"] )*df["LOT_SIZE_minQty"]
            df["trade_cash"] = df["trade_coin"]*df["bidPrice"]
            df["err"] = df["trade_cash"] - df["weightInPercentage_cash2"]
            df["min_lot_cash"] = df["bidPrice"] * df["LOT_SIZE_minQty"]


            df_test.loc[cash0,"trade_cash"] = df["trade_cash"].sum()
            df_test.loc[cash0,"err_cash"] = df["err"].sum()
            df_test.loc[cash0,"min_err_cash"] = df["min_lot_cash"].sum()
            # print(df)
            # input()
        # print(df_test.sort_values("err_cash"))
        domall = df[df["can_trade?"]]["min_lot_cash"].sum()

        print(domall)
        print(df)



    # 期权
    if True == 11:
        import itertools

        if True == 11:
            s = requests.session()

            data = s.request(method="GET", url="https://eapi.binance.com//eapi/v1/ticker", timeout=15, proxies=proxies).json()
            df = pd.DataFrame(data)
            df["flag"] = df["symbol"].str[:-2]
            df["fx"] = df["symbol"].str[-1:]
            df["K"] = df["symbol"].str.split("-").str[-2]
            df["Time_end"] = (pd.to_datetime(df['symbol'].str.split('-').str[1], format='%y%m%d')-pd.to_datetime(time.time(),unit="s")).dt.days
            df["coinname"] = df["symbol"].str.split("-").str[0]+"USDT"
            df = df.sort_values(["flag",'fx'])

            print(df.tail())
            data1 = s.request(method="GET", url="https://fapi.binance.com/fapi/v1/premiumIndex", timeout=15, proxies=proxies).json()
            df1 = pd.DataFrame(data1)
            print(df1.tail())
            dict0 = {i:j for i ,j in zip(df1["symbol"].tolist(),df1["indexPrice"].tolist())}
            df["indexPrice"] = np.nan
            for s0 in df["coinname"].unique():
                df.loc[df["coinname"]==s0,"indexPrice"] = dict0.get(s0)
            df[['priceChange', 'priceChangePercent', 'lastPrice', 'lastQty', 'open', 'high',
                'low', 'volume', 'amount', 'bidPrice', 'askPrice', 'openTime', 'closeTime', 'firstTradeId',
                'tradeCount', 'K', 'exercisePrice',"indexPrice","Time_end"]] = \
            df[['priceChange', 'priceChangePercent', 'lastPrice', 'lastQty', 'open', 'high',
               'low', 'volume', 'amount', 'bidPrice', 'askPrice', 'openTime', 'closeTime', 'firstTradeId',
               'tradeCount', 'K', 'exercisePrice',"indexPrice","Time_end"]].map(lambda x:float(x))
            df_res = pd.DataFrame()
            for f, v in df.groupby("flag"):
                print(v)
                buy_Call_ask = v.iloc[0]["askPrice"]
                sell_Call_bid = v.iloc[0]["bidPrice"]
                buy_Put_ask = v.iloc[-1]["askPrice"]
                sell_Put_bid = v.iloc[-1]["bidPrice"]

                df_res.loc[f, "indexPrice"] = v.iloc[0]["indexPrice"]
                df_res.loc[f, "K"] = v.iloc[0]["K"]
                df_res.loc[f, "S_K"] = (v.iloc[0]["indexPrice"] - v.iloc[0]["K"])

                df_res.loc[f, "sell_Call_bid"] = v.iloc[0]["bidPrice"]
                df_res.loc[f, "buy_Put_ask"] = v.iloc[-1]["askPrice"]
                df_res.loc[f, "all_保证金1"] = (0.45 + 0.002 + v.iloc[0]["bidPrice"] + v.iloc[-1]["askPrice"])

                df_res.loc[f, "days"] = v.iloc[0]["Time_end"]
                df_res.loc[f, "sell_Put_bid"] = v.iloc[-1]["bidPrice"]
                df_res.loc[f, "buy_Call_ask"] = buy_Call_ask
                df_res.loc[f, "all_保证金2"] = (0.45 + 0.002 + v.iloc[-1]["bidPrice"] + v.iloc[0]["askPrice"])
                df_res.loc[f, "lr"] = 0
                df_res.loc[f, "lr2"] = 0

                spot_price = 1
                print(spot_price)
                if not ((sell_Call_bid == 0) | (buy_Put_ask == 0) | (buy_Put_ask > 1)):
                    lr = (v.iloc[0]["K"] - v.iloc[0]["indexPrice"]) + (sell_Call_bid - buy_Put_ask - 0.002) * spot_price
                    print((v.iloc[0]["K"] - v.iloc[0]["indexPrice"]), (sell_Call_bid - buy_Put_ask - 0.002), spot_price)
                    df_res.loc[f, "lr_usd"] = lr

                    df_res.loc[f, "lr"] = lr /  v.iloc[0]["indexPrice"]

                if not ((buy_Call_ask == 0) | (sell_Put_bid == 0) | (buy_Call_ask > 1)):
                    lr2 = (v.iloc[0]["indexPrice"] - v.iloc[0]["K"]) + (sell_Put_bid - buy_Call_ask - 0.002) * spot_price
                    df_res.loc[f, "lr2_usd"] = lr2
                    df_res.loc[f, "lr2"] = lr2 /  v.iloc[0]["indexPrice"]

            print(df_res[df_res["lr"] > 0.05].sort_values('lr'))
            print(df_res[df_res["lr2"] > 0].sort_values('lr2'))
            input()

        if True == 11:
            os.environ['HTTP_PROXY'] = 'http://127.0.0.1:1080'
            os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:1080'


            def get_book_summary_by_currency(currency):
                url = f"https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={currency}&kind=option"
                url = f"https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={currency}&kind=option"
                response = requests.get(url)
                data = response.json()

                return data["result"]


            df = get_book_summary_by_currency("BTC")
            df = pd.DataFrame(df)
            df["fx"] = df["instrument_name"].str[-1:]
            df["flag"] = df["instrument_name"].str[:-2]

            df["K"] = df["instrument_name"].str.split("-").str[-2].str.replace("d",".")
            df["K"] = df["K"].astype(float)
            df["Time_end"] = (pd.to_datetime(df['instrument_name'].str.split('-').str[1], format='%d%b%y')-pd.to_datetime(time.time(),unit="s")).dt.days+1

            print(df)
            df["indexPrice"] = df["estimated_delivery_price"]
            df = df.sort_values(["flag",'fx'])
            df[["askPrice",'bidPrice']] = df[["ask_price",'bid_price']].fillna(0)

            # print(df[df["underlying_index"]=="SYN.ETH-7AUG24"])
            df_res = pd.DataFrame()
            for f ,v in df.groupby("flag"):
                print(v)
                buy_Call_ask = v.iloc[0]["askPrice"]
                sell_Call_bid = v.iloc[0]["bidPrice"]
                buy_Put_ask = v.iloc[-1]["askPrice"]
                sell_Put_bid = v.iloc[-1]["bidPrice"]

                df_res.loc[f,"indexPrice"] = v.iloc[0]["indexPrice"]
                df_res.loc[f,"K"] = v.iloc[0]["K"]
                df_res.loc[f,"S_K"] = (v.iloc[0]["indexPrice"] - v.iloc[0]["K"])

                df_res.loc[f,"sell_Call_bid"] = v.iloc[0]["bidPrice"]
                df_res.loc[f,"buy_Put_ask"] = v.iloc[-1]["askPrice"]
                df_res.loc[f,"all_保证金1"] = (0.45+0.002+v.iloc[0]["bidPrice"]+v.iloc[-1]["askPrice"])

                df_res.loc[f,"days"] = v.iloc[0]["Time_end"]
                df_res.loc[f,"sell_Put_bid"] = v.iloc[-1]["bidPrice"]
                df_res.loc[f,"buy_Call_ask"] = buy_Call_ask
                df_res.loc[f,"all_保证金2"] = (0.45+0.002+v.iloc[-1]["bidPrice"]+v.iloc[0]["askPrice"])
                df_res.loc[f, "lr"] = 0
                df_res.loc[f, "lr2"] = 0
                if "USDC" in v.iloc[-1]["instrument_name"]:
                    spot_price = 1
                else:
                    spot_price = v.iloc[0]["indexPrice"]
                print(spot_price)

                if not ((sell_Call_bid == 0)|(buy_Put_ask == 0)|(buy_Put_ask > 1) ):

                    lr = (v.iloc[0]["K"] - v.iloc[0]["indexPrice"]) + (sell_Call_bid-buy_Put_ask-0.002)*spot_price
                    print((v.iloc[0]["K"] - v.iloc[0]["indexPrice"]) , (sell_Call_bid-buy_Put_ask-0.002),spot_price)
                    df_res.loc[f,"lr_usd"] = lr
                    df_res.loc[f,"lr"] = lr/((0.45+0.002+buy_Put_ask+sell_Call_bid)*spot_price)

                if not( (buy_Call_ask == 0) |(sell_Put_bid == 0) | (buy_Call_ask > 1)):

                    lr2 = (v.iloc[0]["indexPrice"] - v.iloc[0]["K"]) + (sell_Put_bid - buy_Call_ask - 0.002) * spot_price
                    df_res.loc[f, "lr2_usd"] = lr2
                    df_res.loc[f, "lr2"] = lr2 / ((0.45 + sell_Put_bid + buy_Call_ask + 0.002) *spot_price)
            print(df_res[df_res["lr"]>0.05].sort_values('lr'))
            print(df_res[df_res["lr2"]>0].sort_values('lr2'))
        if True == 11:
            os.environ['HTTP_PROXY'] = 'http://127.0.0.1:1080'
            os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:1080'
            def get_book_summary_by_currency(currency):
                url = f"https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={currency}&kind=option"
                url = f"https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={currency}&kind=option"
                response = requests.get(url)
                data = response.json()
                return data["result"]

            df = get_book_summary_by_currency("BTC")
            df = pd.DataFrame(df)
            df["fx"] = df["instrument_name"].str[-1:]
            df["flag1"] = df["instrument_name"].str.split("-").str[-3]
            df["flag2"] = df["instrument_name"].str.split("-").str[-2].str.replace("d",".").astype(float)

            df["K"] = df["instrument_name"].str.split("-").str[-2].str.replace("d",".").astype(float)
            df["Time_end"] = (pd.to_datetime(df['instrument_name'].str.split('-').str[1], format='%d%b%y')-pd.to_datetime(time.time(),unit="s")).dt.days+1

            print(df)
            df["indexPrice"] = df["estimated_delivery_price"]
            df = df.sort_values(["flag1",'fx'])
            df[["askPrice",'bidPrice']] = df[["ask_price",'bid_price']].fillna(0)
            df["askPrice"] = df["ask_price"].astype(float).fillna(0)
            df['bidPrice'] = df['bid_price'].astype(float).fillna(0)

            # print(df[df["underlying_index"]=="SYN.ETH-7AUG24"])
            df_res = pd.DataFrame()
            all_pair = {}
            res_pair = {}

            for f ,v in df.groupby("flag1"):
                print(f)
                call_v = v[v["fx"] == "C" ].copy()
                put_v =   v[v["fx"] == "P" ].copy()
                print(call_v)
                print(put_v)
                all_comb = list(itertools.combinations(call_v["flag2"].tolist(), 2))
                for K1 in call_v["flag2"].tolist():
                    for K2 in put_v["flag2"].tolist():
                        if K1 == K2:continue
                        spot_price = put_v.iloc[0]["indexPrice"]
                        time_end = put_v.iloc[0]["Time_end"]
                        k1_put = put_v[put_v["flag2"]==K1]
                        k1_call = call_v[call_v["flag2"]==K1]

                        k2_put = put_v[put_v["flag2"]==K2]
                        k2_call = call_v[call_v["flag2"]==K2]

                        k1_sell_Call_bid = k1_call.iloc[0]["bidPrice"]
                        k1_buy_Put_ask = k1_put.iloc[0]["askPrice"]

                        k2_sell_Put_bid = k2_put.iloc[0]["bidPrice"]
                        k2_buy_Call_ask = k2_call.iloc[0]["askPrice"]
                        if  ((k1_sell_Call_bid == 0) | (k1_buy_Put_ask == 0) |(k1_buy_Put_ask > 1) | (k2_sell_Put_bid==0) | (k2_buy_Call_ask == 0) | (k2_buy_Call_ask > 1)):
                            continue
                        else:
                            margin_K1=spot_price
                            margin_K1=(0.45+0.0015+k1_sell_Call_bid + k1_buy_Put_ask)*spot_price
                            margin_K2=spot_price
                            margin_K2=(0.45+0.0015+k2_sell_Put_bid + k2_buy_Call_ask)*spot_price
                            margin0 = margin_K1+margin_K2
                            # K1 :K1- S + (sell_call- buy_put)
                            # K2 :S- K2 +(sell_put - buy_call)
                            #K1+K2:K1 -K2 +(sell_call- buy_put)+(sell_put - buy_call)

                            lr1 = K1-spot_price+(k1_sell_Call_bid-k1_buy_Put_ask-0.0015) *spot_price
                            lr2 = spot_price-K2 +(k2_sell_Put_bid - k2_buy_Call_ask-0.0015)*spot_price
                            df_res.loc[f'{K1}-{K2}', "f"] = f
                            df_res.loc[f'{K1}-{K2}', "spot_price"] = spot_price
                            df_res.loc[f'{K1}-{K2}', "K1"] = K1
                            df_res.loc[f'{K1}-{K2}', "K2"] = K2
                            df_res.loc[f'{K1}-{K2}', "k1_sell_Call_bid"] = k1_sell_Call_bid
                            df_res.loc[f'{K1}-{K2}', "k1_buy_Put_ask"] = k1_buy_Put_ask
                            df_res.loc[f'{K1}-{K2}', "k2_sell_Put_bid"] = k2_sell_Put_bid
                            df_res.loc[f'{K1}-{K2}', "k2_buy_Call_ask"] = k2_buy_Call_ask

                            df_res.loc[f'{K1}-{K2}', "K1-spot_price"] = K1-spot_price
                            df_res.loc[f'{K1}-{K2}', "K1_cha"] = k1_sell_Call_bid- k1_buy_Put_ask
                            df_res.loc[f'{K1}-{K2}', "K1_cha*spot"] = (k1_sell_Call_bid- k1_buy_Put_ask)*spot_price

                            df_res.loc[f'{K1}-{K2}', "K2-spot_price"] = spot_price - K2
                            df_res.loc[f'{K1}-{K2}', "k2_cha"] = k2_sell_Put_bid- k2_buy_Call_ask
                            df_res.loc[f'{K1}-{K2}', "k2_cha*spot"] = (k2_sell_Put_bid- k2_buy_Call_ask)*spot_price

                            df_res.loc[f'{K1}-{K2}', "lr1usd+lr2usd"] =(lr1+lr2)
                            df_res.loc[f'{K1}-{K2}', "lr1"] = lr1/(margin_K1)
                            df_res.loc[f'{K1}-{K2}', "lr2"] = lr2/(margin_K2)
                            df_res.loc[f'{K1}-{K2}', "lr_rate"] =(lr1+lr2)/(margin0)
                            df_res.loc[f'{K1}-{K2}', "lr_cagr"] = ((lr1+lr2)/(margin0))*(365/time_end)

                            df_res.loc[f'{K1}-{K2}', "Time_end"] = time_end


                # for (K1,K2) in all_comb:
                #     if K1 == K2:continue
                #     print(K1,K2)
                print(df_res.sort_values('lr_rate'))
                input()
            exit()
                # all_pair[f] = v
            for f in all_pair.keys():
                A = all_pair[f]
                for f2 in list(all_pair.keys()).romove(f):
                    B = all_pair[f2]

                print(v)
                buy_Call_ask = v.iloc[0]["askPrice"]
                sell_Call_bid = v.iloc[0]["bidPrice"]
                buy_Put_ask = v.iloc[-1]["askPrice"]
                sell_Put_bid = v.iloc[-1]["bidPrice"]

                df_res.loc[f,"indexPrice"] = v.iloc[0]["indexPrice"]
                df_res.loc[f,"K"] = v.iloc[0]["K"]
                df_res.loc[f,"S_K"] = (v.iloc[0]["indexPrice"] - v.iloc[0]["K"])

                df_res.loc[f,"sell_Call_bid"] = v.iloc[0]["bidPrice"]
                df_res.loc[f,"buy_Put_ask"] = v.iloc[-1]["askPrice"]
                df_res.loc[f,"all_保证金1"] = (0.45+0.002+v.iloc[0]["bidPrice"]+v.iloc[-1]["askPrice"])

                df_res.loc[f,"days"] = v.iloc[0]["Time_end"]
                df_res.loc[f,"sell_Put_bid"] = v.iloc[-1]["bidPrice"]
                df_res.loc[f,"buy_Call_ask"] = buy_Call_ask
                df_res.loc[f,"all_保证金2"] = (0.45+0.002+v.iloc[-1]["bidPrice"]+v.iloc[0]["askPrice"])
                df_res.loc[f, "lr"] = 0
                df_res.loc[f, "lr2"] = 0
                if "USDC" in v.iloc[-1]["instrument_name"]:
                    spot_price = 1
                else:
                    spot_price = v.iloc[0]["indexPrice"]
                print(spot_price)

                if not ((sell_Call_bid == 0)|(buy_Put_ask == 0)|(buy_Put_ask > 1) ):

                    lr = (v.iloc[0]["K"] - v.iloc[0]["indexPrice"]) + (sell_Call_bid-buy_Put_ask-0.002)*spot_price
                    print((v.iloc[0]["K"] - v.iloc[0]["indexPrice"]) , (sell_Call_bid-buy_Put_ask-0.002),spot_price)
                    df_res.loc[f,"lr_usd"] = lr
                    df_res.loc[f,"lr"] = lr/((0.45+0.002+buy_Put_ask+sell_Call_bid)*spot_price)

                if not( (buy_Call_ask == 0) |(sell_Put_bid == 0) | (buy_Call_ask > 1)):

                    lr2 = (v.iloc[0]["indexPrice"] - v.iloc[0]["K"]) + (sell_Put_bid - buy_Call_ask - 0.002) * spot_price
                    df_res.loc[f, "lr2_usd"] = lr2
                    df_res.loc[f, "lr2"] = lr2 / ((0.45 + sell_Put_bid + buy_Call_ask + 0.002) *spot_price)

                if not ((sell_Call_bid == 0) | (buy_Put_ask == 0) | (buy_Put_ask > 1)| (buy_Call_ask == 0) |(sell_Put_bid == 0) | (buy_Call_ask > 1)):
                    lr2 = ( v.iloc[0]["K"]) + (sell_Put_bid - buy_Call_ask - 0.0025) * spot_price
                    lr = (v.iloc[0]["K"] ) + (sell_Call_bid-buy_Put_ask)*spot_price



            print(df_res[df_res["lr"]>0.05].sort_values('lr'))
            print(df_res[df_res["lr2"]>0].sort_values('lr2'))
        if True == 1:
            os.environ['HTTP_PROXY'] = 'http://127.0.0.1:1080'
            os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:1080'
            def get_book_summary_by_currency(currency):
                url = f"https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={currency}&kind=option"
                url = f"https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={currency}&kind=option"
                response = requests.get(url)
                data = response.json()
                return data["result"]

            df = get_book_summary_by_currency("ETH")
            df = pd.DataFrame(df)
            df["fx"] = df["instrument_name"].str[-1:]
            df["flag1"] = df["instrument_name"].str.split("-").str[-3]
            df["flag2"] = df["instrument_name"].str.split("-").str[-2].str.replace("d",".").astype(float)

            df["K"] = df["instrument_name"].str.split("-").str[-2].str.replace("d",".").astype(float)
            df["Time_end"] = (pd.to_datetime(df['instrument_name'].str.split('-').str[1], format='%d%b%y')-pd.to_datetime(time.time(),unit="s")).dt.days+1

            print(df)
            df["indexPrice"] = df["estimated_delivery_price"]
            df = df.sort_values(["flag1",'fx'])
            df[["askPrice",'bidPrice']] = df[["ask_price",'bid_price']].fillna(0)
            df["askPrice"] = df["ask_price"].astype(float).fillna(0)
            df['bidPrice'] = df['bid_price'].astype(float).fillna(0)

            # print(df[df["underlying_index"]=="SYN.ETH-7AUG24"])
            df_res = pd.DataFrame()
            all_pair = {}
            res_pair = {}

            for f ,v in df.groupby("flag1"):
                print(f)
                call_v = v[v["fx"] == "C" ].copy()
                put_v =   v[v["fx"] == "P" ].copy()
                print(call_v)
                print(put_v)
                all_comb = list(itertools.combinations(call_v["flag2"].tolist(), 2))
                for K1 in call_v["flag2"].tolist():
                    for K2 in put_v["flag2"].tolist():
                        if K1 == K2:continue
                        spot_price = put_v.iloc[0]["indexPrice"]
                        time_end = put_v.iloc[0]["Time_end"]
                        k1_put = put_v[put_v["flag2"]==K1]
                        k1_call = call_v[call_v["flag2"]==K1]

                        k2_put = put_v[put_v["flag2"]==K2]
                        k2_call = call_v[call_v["flag2"]==K2]

                        k1_sell_Call_bid = k1_call.iloc[0]["bidPrice"]
                        k1_buy_Put_ask = k1_put.iloc[0]["askPrice"]
                        k1_sell_Put_bid = k1_put.iloc[0]["bidPrice"]

                        k2_sell_Put_bid = k2_put.iloc[0]["bidPrice"]
                        k2_buy_Put_ask = k2_put.iloc[0]["askPrice"]
                        k2_buy_Call_ask = k2_call.iloc[0]["askPrice"]
                        # if  ((k1_sell_Call_bid == 0) | (k1_buy_Put_ask == 0) |(k1_buy_Put_ask > 1) | (k2_sell_Put_bid==0) | (k2_buy_Call_ask == 0) | (k2_buy_Call_ask > 1)):
                        if  K1>K2:continue
                        if  K2-K1 >500:continue
                        if  ((k1_sell_Call_bid == 0) | (k2_buy_Put_ask == 0) |(k2_buy_Put_ask > 1)) :
                        # if  ((k1_sell_Put_bid == 0) | (k2_buy_Call_ask == 0) |(k2_buy_Call_ask > 1)) :
                            continue
                        else:
                            if 1 ==True:
                                margin_K1=spot_price
                                margin_K1=(0.45+0.0015+k1_sell_Call_bid + k2_buy_Put_ask)*spot_price
                                margin_K2=spot_price
                                margin_K2=(0.45+0.0015+k2_sell_Put_bid + k2_buy_Call_ask)*spot_price
                                margin0 = margin_K1+margin_K2
                                # K1 :K1- S + (sell_call- buy_put)
                                # K2 :S- K2 +(sell_put - buy_call)
                                #K1+K2:K1 -K2 +(sell_call- buy_put)+(sell_put - buy_call)

                                lr0 = K1 - spot_price + (k1_sell_Call_bid-k1_buy_Put_ask-0.002) *spot_price
                                lr1 = K1 - spot_price + (k1_sell_Call_bid-k2_buy_Put_ask-0.002) *spot_price
                                lr2 =  K2 - spot_price + (k1_sell_Call_bid-k2_buy_Put_ask-0.002) *spot_price

                                # lr2 = spot_price-K2 +(k1_sell_Put_bid - k2_buy_Call_ask-0.0015)*spot_price

                                df_res.loc[f'{K1}-{K2}', "f"] = f
                                df_res.loc[f'{K1}-{K2}', "spot_price"] = spot_price
                                df_res.loc[f'{K1}-{K2}', "k1_sell_Call_bid"] = k1_sell_Call_bid
                                df_res.loc[f'{K1}-{K2}', "k1_buy_Put_ask"] = k1_buy_Put_ask
                                df_res.loc[f'{K1}-{K2}', "k2_buy_Put_ask"] = k2_buy_Put_ask
                                df_res.loc[f'{K1}-{K2}', "K1-spot_price"] = K1-spot_price
                                df_res.loc[f'{K1}-{K2}', "K2-spot_price"] = K2-spot_price
                                df_res.loc[f'{K1}-{K2}', "cha"] = k1_sell_Call_bid- k2_buy_Put_ask
                                df_res.loc[f'{K1}-{K2}', "cha*spot"] = (k1_sell_Call_bid- k2_buy_Put_ask)*spot_price
                                df_res.loc[f'{K1}-{K2}', "lr0"] = lr0/(margin_K1)
                                df_res.loc[f'{K1}-{K2}', "lr1"] = lr1/(margin_K1)
                                df_res.loc[f'{K1}-{K2}', "lr2"] = lr2/(margin_K1)
                                df_res.loc[f'{K1}-{K2}', "K1"] = K1
                                df_res.loc[f'{K1}-{K2}', "K2"] = K2
                                df_res.loc[f'{K1}-{K2}', "lr0_cagr"] = (lr0/(margin_K1))*(365/time_end)
                                df_res.loc[f'{K1}-{K2}', "lr1_cagr"] = (lr1/(margin_K1))*(365/time_end)
                                df_res.loc[f'{K1}-{K2}', "lr2_cagr"] = (lr2/(margin_K1))*(365/time_end)
                                df_res.loc[f'{K1}-{K2}', "Time_end"] = time_end
                            if 11 ==True:
                                margin_K1=(0.45+0.0015+k1_sell_Put_bid + k2_buy_Call_ask)*spot_price
                                margin_K1=spot_price


                                lr1 = spot_price -K1 + (k1_sell_Put_bid-k2_buy_Call_ask-0.002) *spot_price
                                lr2 =  spot_price - K2 + (k1_sell_Put_bid-k2_buy_Call_ask-0.002) *spot_price

                                df_res.loc[f'{K1}-{K2}', "f"] = f
                                df_res.loc[f'{K1}-{K2}', "spot_price"] = spot_price
                                df_res.loc[f'{K1}-{K2}', "k1_sell_Put_bid"] = k1_sell_Put_bid
                                df_res.loc[f'{K1}-{K2}', "k2_buy_Call_ask"] = k2_buy_Call_ask
                                df_res.loc[f'{K1}-{K2}', "K1-spot_price"] = spot_price - K1
                                df_res.loc[f'{K1}-{K2}', "K2-spot_price"] = spot_price - K2
                                df_res.loc[f'{K1}-{K2}', "cha"] = k1_sell_Put_bid- k2_buy_Call_ask
                                df_res.loc[f'{K1}-{K2}', "cha*spot"] = (k1_sell_Put_bid- k2_buy_Call_ask)*spot_price
                                df_res.loc[f'{K1}-{K2}', "lr1"] = lr1/(margin_K1)
                                df_res.loc[f'{K1}-{K2}', "lr2"] = lr2/(margin_K1)
                                df_res.loc[f'{K1}-{K2}', "K1"] = K1
                                df_res.loc[f'{K1}-{K2}', "K2"] = K2
                                df_res.loc[f'{K1}-{K2}', "lr1_cagr"] = (lr1/(margin_K1))*(365/time_end)
                                df_res.loc[f'{K1}-{K2}', "lr2_cagr"] = (lr2/(margin_K1))*(365/time_end)
                                df_res.loc[f'{K1}-{K2}', "Time_end"] = time_end

                # for (K1,K2) in all_comb:
                #     if K1 == K2:continue
                #     print(K1,K2)
                df_res0 = df_res[(df_res["lr1"] > -0.003) & (df_res["lr2"] > 0.01)].copy()
            print(df_res0.sort_values('lr2'))
            print(df_res.sort_values('lr2'))
            df_res.to_csv("op000.csv")
            # input()
            exit()
                # all_pair[f] = v
            for f in all_pair.keys():
                A = all_pair[f]
                for f2 in list(all_pair.keys()).romove(f):
                    B = all_pair[f2]

                print(v)
                buy_Call_ask = v.iloc[0]["askPrice"]
                sell_Call_bid = v.iloc[0]["bidPrice"]
                buy_Put_ask = v.iloc[-1]["askPrice"]
                sell_Put_bid = v.iloc[-1]["bidPrice"]

                df_res.loc[f,"indexPrice"] = v.iloc[0]["indexPrice"]
                df_res.loc[f,"K"] = v.iloc[0]["K"]
                df_res.loc[f,"S_K"] = (v.iloc[0]["indexPrice"] - v.iloc[0]["K"])

                df_res.loc[f,"sell_Call_bid"] = v.iloc[0]["bidPrice"]
                df_res.loc[f,"buy_Put_ask"] = v.iloc[-1]["askPrice"]
                df_res.loc[f,"all_保证金1"] = (0.45+0.002+v.iloc[0]["bidPrice"]+v.iloc[-1]["askPrice"])

                df_res.loc[f,"days"] = v.iloc[0]["Time_end"]
                df_res.loc[f,"sell_Put_bid"] = v.iloc[-1]["bidPrice"]
                df_res.loc[f,"buy_Call_ask"] = buy_Call_ask
                df_res.loc[f,"all_保证金2"] = (0.45+0.002+v.iloc[-1]["bidPrice"]+v.iloc[0]["askPrice"])
                df_res.loc[f, "lr"] = 0
                df_res.loc[f, "lr2"] = 0
                if "USDC" in v.iloc[-1]["instrument_name"]:
                    spot_price = 1
                else:
                    spot_price = v.iloc[0]["indexPrice"]
                print(spot_price)

                if not ((sell_Call_bid == 0)|(buy_Put_ask == 0)|(buy_Put_ask > 1) ):

                    lr = (v.iloc[0]["K"] - v.iloc[0]["indexPrice"]) + (sell_Call_bid-buy_Put_ask-0.002)*spot_price
                    print((v.iloc[0]["K"] - v.iloc[0]["indexPrice"]) , (sell_Call_bid-buy_Put_ask-0.002),spot_price)
                    df_res.loc[f,"lr_usd"] = lr
                    df_res.loc[f,"lr"] = lr/((0.45+0.002+buy_Put_ask+sell_Call_bid)*spot_price)

                if not( (buy_Call_ask == 0) |(sell_Put_bid == 0) | (buy_Call_ask > 1)):

                    lr2 = (v.iloc[0]["indexPrice"] - v.iloc[0]["K"]) + (sell_Put_bid - buy_Call_ask - 0.002) * spot_price
                    df_res.loc[f, "lr2_usd"] = lr2
                    df_res.loc[f, "lr2"] = lr2 / ((0.45 + sell_Put_bid + buy_Call_ask + 0.002) *spot_price)

                if not ((sell_Call_bid == 0) | (buy_Put_ask == 0) | (buy_Put_ask > 1)| (buy_Call_ask == 0) |(sell_Put_bid == 0) | (buy_Call_ask > 1)):
                    lr2 = ( v.iloc[0]["K"]) + (sell_Put_bid - buy_Call_ask - 0.0025) * spot_price
                    lr = (v.iloc[0]["K"] ) + (sell_Call_bid-buy_Put_ask)*spot_price



            print(df_res[df_res["lr"]>0.05].sort_values('lr'))
            print(df_res[df_res["lr2"]>0].sort_values('lr2'))
        if True == 11:
            os.environ['HTTP_PROXY'] = 'http://127.0.0.1:1080'
            os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:1080'
            def get_book_summary_by_currency(currency):
                url = f"https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={currency}&kind=option"
                url = f"https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={currency}&kind=option"
                response = requests.get(url)
                data = response.json()
                return data["result"]

            df = get_book_summary_by_currency("BTC")
            df = pd.DataFrame(df)
            df["fx"] = df["instrument_name"].str[-1:]
            df["flag1"] = df["instrument_name"].str.split("-").str[-3]
            df["flag2"] = df["instrument_name"].str.split("-").str[-2].str.replace("d",".").astype(float)

            df["K"] = df["instrument_name"].str.split("-").str[-2].str.replace("d",".").astype(float)
            df["Time_end"] = (pd.to_datetime(df['instrument_name'].str.split('-').str[1], format='%d%b%y')-pd.to_datetime(time.time(),unit="s")).dt.days+1

            print(df)
            df["indexPrice"] = df["estimated_delivery_price"]
            df = df.sort_values(["flag1",'fx'])
            df[["askPrice",'bidPrice']] = df[["ask_price",'bid_price']].fillna(0)
            df["askPrice"] = df["ask_price"].astype(float).fillna(0)
            df['bidPrice'] = df['bid_price'].astype(float).fillna(0)

            # print(df[df["underlying_index"]=="SYN.ETH-7AUG24"])
            df_res = pd.DataFrame()
            all_pair = {}
            res_pair = {}

            for f ,v in df.groupby("flag1"):
                print(f)
                call_v = v[v["fx"] == "C" ].copy()
                put_v =   v[v["fx"] == "P" ].copy()
                # print(call_v)
                # print(put_v)
                spot_price = put_v.iloc[0]["indexPrice"]
                time_end = put_v.iloc[0]["Time_end"]

                all_comb = list(itertools.combinations(call_v["flag2"].tolist(), 2))
                for K1 in call_v["flag2"].tolist():
                    for K2 in put_v["flag2"].tolist():
                        for K3 in call_v["flag2"].tolist():

                            if ((K1 < K2)&(K2 < K3)):pass
                            else:continue

                            # k1_put = put_v[put_v["flag2"]==K1]
                            k2_call = call_v[call_v["flag2"]==K2]
                            # k3_put = put_v[put_v["flag2"] == K3]

                            k1_call = call_v[call_v["flag2"]==K1]
                            # k2_put = put_v[put_v["flag2"]==K2]
                            k3_call = call_v[call_v["flag2"] == K3]
                            # print(k2_put)
                            # input()


                            k1_buy_Call_ask = k1_call.iloc[0]["askPrice"]
                            k2_sell_call_bid = k2_call.iloc[0]["bidPrice"]
                            k3_buy_Call_ask = k3_call.iloc[0]["askPrice"]

                            if  ((k1_buy_Call_ask == 0) | (k3_buy_Call_ask == 0) |(k2_sell_call_bid == 0) | (k1_buy_Call_ask>1) | (k3_buy_Call_ask >1) | (k2_sell_call_bid > 1)):
                                continue
                            else:
                                margin0=spot_price
                                margin0=(0.9+0.0025+k1_buy_Call_ask +2*k2_sell_call_bid+ k3_buy_Call_ask)*spot_price

                                # lr : 2*K22 - K1-K3 + ( 2*sell_putk2 - buy_callk1 - buy_callk3)


                                lr1 = 2*K2-K1-K3+(2*k2_sell_call_bid-k1_buy_Call_ask-k3_buy_Call_ask-0.0025) *spot_price

                                lr_1 = K2-K1 + (k2_sell_call_bid-k1_buy_Call_ask-0.00125)*spot_price
                                lr_2 =K2-K3 + (k2_sell_call_bid-k3_buy_Call_ask-0.00125)*spot_price
                                # if (lr_1 <0)|(lr_2<0):continue

                                df_res.loc[f'{K1}-{K2}-{K3}', "f"] = f
                                df_res.loc[f'{K1}-{K2}-{K3}', "spot_price"] = spot_price
                                df_res.loc[f'{K1}-{K2}-{K3}', "K1"] = K1
                                df_res.loc[f'{K1}-{K2}-{K3}', "K2"] = K2
                                df_res.loc[f'{K1}-{K2}-{K3}', "K3"] = K3
                                df_res.loc[f'{K1}-{K2}-{K3}', "k1_buy_Call_ask"] = k1_buy_Call_ask
                                df_res.loc[f'{K1}-{K2}-{K3}', "k2_sell_call_bid"] = k2_sell_call_bid
                                df_res.loc[f'{K1}-{K2}-{K3}', "k3_buy_Call_ask"] = k3_buy_Call_ask

                                df_res.loc[f'{K1}-{K2}-{K3}', "K1-spot_price"] = K1-spot_price
                                df_res.loc[f'{K1}-{K2}-{K3}', "2*K2_K1_K3"] = 2*k2_sell_call_bid- k1_buy_Call_ask-k3_buy_Call_ask

                                df_res.loc[f'{K1}-{K2}-{K3}', "cha*spot_price"] = (2*k2_sell_call_bid- k1_buy_Call_ask-k3_buy_Call_ask)*spot_price


                                df_res.loc[f'{K1}-{K2}-{K3}', "lr_1"] =(lr_1)
                                df_res.loc[f'{K1}-{K2}-{K3}', "lr_2"] =(lr_2)
                                df_res.loc[f'{K1}-{K2}-{K3}', "lr1usd+lr2usd"] =(lr1)
                                df_res.loc[f'{K1}-{K2}-{K3}', "lr_rate"] =(lr1)/(margin0)
                                df_res.loc[f'{K1}-{K2}-{K3}', "lr_cagr"] = (lr1/margin0)*(365/time_end)

                                df_res.loc[f'{K1}-{K2}-{K3}', "Time_end"] = time_end


                    print(df_res.sort_values('lr_rate').tail())
                    input()
            exit()
                # all_pair[f] = v
            for f in all_pair.keys():
                A = all_pair[f]
                for f2 in list(all_pair.keys()).romove(f):
                    B = all_pair[f2]

                print(v)
                buy_Call_ask = v.iloc[0]["askPrice"]
                sell_Call_bid = v.iloc[0]["bidPrice"]
                buy_Put_ask = v.iloc[-1]["askPrice"]
                sell_Put_bid = v.iloc[-1]["bidPrice"]

                df_res.loc[f,"indexPrice"] = v.iloc[0]["indexPrice"]
                df_res.loc[f,"K"] = v.iloc[0]["K"]
                df_res.loc[f,"S_K"] = (v.iloc[0]["indexPrice"] - v.iloc[0]["K"])

                df_res.loc[f,"sell_Call_bid"] = v.iloc[0]["bidPrice"]
                df_res.loc[f,"buy_Put_ask"] = v.iloc[-1]["askPrice"]
                df_res.loc[f,"all_保证金1"] = (0.45+0.002+v.iloc[0]["bidPrice"]+v.iloc[-1]["askPrice"])

                df_res.loc[f,"days"] = v.iloc[0]["Time_end"]
                df_res.loc[f,"sell_Put_bid"] = v.iloc[-1]["bidPrice"]
                df_res.loc[f,"buy_Call_ask"] = buy_Call_ask
                df_res.loc[f,"all_保证金2"] = (0.45+0.002+v.iloc[-1]["bidPrice"]+v.iloc[0]["askPrice"])
                df_res.loc[f, "lr"] = 0
                df_res.loc[f, "lr2"] = 0
                if "USDC" in v.iloc[-1]["instrument_name"]:
                    spot_price = 1
                else:
                    spot_price = v.iloc[0]["indexPrice"]
                print(spot_price)

                if not ((sell_Call_bid == 0)|(buy_Put_ask == 0)|(buy_Put_ask > 1) ):

                    lr = (v.iloc[0]["K"] - v.iloc[0]["indexPrice"]) + (sell_Call_bid-buy_Put_ask-0.002)*spot_price
                    print((v.iloc[0]["K"] - v.iloc[0]["indexPrice"]) , (sell_Call_bid-buy_Put_ask-0.002),spot_price)
                    df_res.loc[f,"lr_usd"] = lr
                    df_res.loc[f,"lr"] = lr/((0.45+0.002+buy_Put_ask+sell_Call_bid)*spot_price)

                if not( (buy_Call_ask == 0) |(sell_Put_bid == 0) | (buy_Call_ask > 1)):

                    lr2 = (v.iloc[0]["indexPrice"] - v.iloc[0]["K"]) + (sell_Put_bid - buy_Call_ask - 0.002) * spot_price
                    df_res.loc[f, "lr2_usd"] = lr2
                    df_res.loc[f, "lr2"] = lr2 / ((0.45 + sell_Put_bid + buy_Call_ask + 0.002) *spot_price)

                if not ((sell_Call_bid == 0) | (buy_Put_ask == 0) | (buy_Put_ask > 1)| (buy_Call_ask == 0) |(sell_Put_bid == 0) | (buy_Call_ask > 1)):
                    lr2 = ( v.iloc[0]["K"]) + (sell_Put_bid - buy_Call_ask - 0.0025) * spot_price
                    lr = (v.iloc[0]["K"] ) + (sell_Call_bid-buy_Put_ask)*spot_price



            print(df_res[df_res["lr"]>0.05].sort_values('lr'))
            print(df_res[df_res["lr2"]>0].sort_values('lr2'))

    # 近期合约
    if 11 == 1:
        # ===创建交易所
        proxy_host = "127.0.0.1"  # 如果没有就设置为"", 如果有就设置为你的代理主机如：127.0.0.1
        proxy_port = 1080  # 0

        proxies = {}
        if proxy_host and proxy_port:
            proxy = f'http://{proxy_host}:{proxy_port}'
            proxies = {'http': proxy, 'https': proxy}

        sbs = [ 'BTCUSDT', ]
        inv0 = "1h"
        # start_time = "2022-12-1 00:00:00"
        # end_time = "2023-12-31 00:00:00"
        start_time = "2021-1-1 00:00:00"
        end_time = "2024-7-1 00:00:00"

        exchanges = "future"  # "coin_future","spot"
        contractType = "CURRENT_QUARTER"
        contractType = "NEXT_QUARTER"
        root_path = rf"E:\test_sys\套利_数据计算\bn_data\{contractType}-{inv0}_{exchanges}_{start_time[:-9]}_{end_time[:-9]}"
        root_path = check_path(p=root_path)
        if 1:
            for s0 in sbs[:]:
                print(s0)
                savepath = f"{root_path}" + rf"\{s0}_{inv0}.csv"
                _, res = fetch_coin_candle_data(proxies, symbol=s0, contractType = contractType,interval=inv0,
                                                   start_time=start_time, end_time=end_time,
                                                   limit=1000, exchanges=exchanges)

                res = res[['candle_begin_time', 'open', 'high',
                           'low', 'close', 'volume', 'candle_end_time',
                           '成交额(quote_coin)', '成交笔数',
                           '主动买入成交量', '主动买入成交额(quote_coin)', '12']].copy()

                res.to_csv(savepath, mode="a")

        if 0:
            for s0 in sbs[:]:
                print(s0)
                savepath = f"{root_path}" + rf"\{s0}_{inv0}.csv"
                if os.path.exists(savepath):
                    print(f"{root_path}" + rf"\{s0}_{inv0}.csv")
                    df = pd.read_csv(savepath)
                    df = df[['candle_begin_time', 'open', 'high',
                             'low', 'close', 'volume', 'candle_end_time', '成交额(quote_coin)', '成交笔数',
                             '主动买入成交量', '主动买入成交额(quote_coin)', '12']].copy()
                    df = df[df["candle_begin_time"] != "candle_begin_time"].copy()
                    df = df[df["open"] != "open"].copy()
                    df["candle_begin_time"] = pd.to_datetime(df["candle_begin_time"], utc=True)
                    df = df.drop_duplicates("candle_begin_time", keep="last")
                    df = df.sort_values("candle_begin_time")
                    df = df.reset_index(drop=True)
                    # df = reduce_mem_usage(df)
                    print(df.keys())
                    print(df.tail())
                    df.to_csv(savepath, mode="w")

                    print(s0)


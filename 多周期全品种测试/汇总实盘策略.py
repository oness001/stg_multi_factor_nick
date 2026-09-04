
import pandas as pd
import glob
import os
pd.set_option('display.max_rows', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', 1500)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.4f' % x)

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use('tkAgg')
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
code_ids = ['GCmain', 'SImain', 'HGmain', 'CLmain',
                    'ZSmain', 'ZLmain', 'ZMmain', 'ZWmain', 'ZCmain',
                    "NQmain", "ESmain", "HSImain", "HTImain"][2:4]
output_dir_path = rf'D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-15min'
Ns =332
for output_dir0 in [rf'D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-15min\roll-3_s-3_e-2_jzmode-d-20260331_20260630-long\allresult',
                        rf'D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-15min\roll-3_s-3_e-2_jzmode-d-20260331_20260630-short\allresult']:

    # output_dir0 = rf'D:\nick01\stg_multi_factor_nick\滚动测试-全品种-15min\滚动信号结果\roll-{n1}_s-{n2}_e-{n3}_jzmode-d-20260331_20260630-long\allresult'
    # output_dir0 = rf'D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-15min\roll-3_s-3_e-2_jzmode-d-20260331_20260630-long\allresult'
    # output_dir0 = rf'D:\nick01\stg_multi_factor_nick\多周期全品种测试\滚动信号结果-15min\roll-3_s-3_e-2_jzmode-d-20260331_20260630-short\allresult'

    if True == 1:
        # 查找所有实盘参数文件
        csv_files = glob.glob(os.path.join(output_dir0, "*_实盘参数.csv"))
        csv_files2 = glob.glob(os.path.join(output_dir0, "*筛选策略metrics.csv"))
        # 读取并合并所有文件
        all_dfs = []
        for file,file2 in zip(csv_files,csv_files2):

            df0 = pd.read_csv(file2)
            df0['yz'] = df0['2026-07-01+总收益率%'].rank()+df0['2026-06-01+总收益率%'].rank()
            df0 = df0.sort_values('yz')
            # print(df0.iloc[-5:])

            df = pd.read_csv(file)
            if df['coin_name'].iloc[-1] in code_ids:
                if df['coin_name'].iloc[-1] == "ZCmain":

                    choose_list  = df0.sort_values('yz').iloc[-5:]['策略名称'].tolist()
                else:
                    choose_list  = df0.sort_values('yz').iloc[-4:]['策略名称'].tolist()
                df = df[df['cl_name'].isin(choose_list)]

                all_dfs.append(df)
        # exit()

        # 合并所有 DataFrame
        result_df = pd.concat(all_dfs, ignore_index=True)
        result_df['cl_index'] = [rf"cl_{i + 1}" for i in result_df.index]
        result_df['account_id'] = "acc-003"
        result_df['group'] = "long" if 'long' in output_dir0 else "short"
        result_df['cl_canshu'] = "[1,1]" if 'long' in output_dir0 else "[1,-1]"
        result_df = result_df[["account_id","group","cl_canshu","coin_name","inv0","is_run","cl_name","cl_id","cl_index"]]

        # 保存结果
        output_file = rf"{output_dir_path}\{Ns}_one_stgcfg_choose_策略-农产品.csv"
        result_df.to_csv(output_file, index=False, encoding='utf-8-sig',mode ='a')
        print(f"\n已保存到: {output_file}")
    if True == 1:
        csv_files = glob.glob(os.path.join(output_dir0, "*_筛选策略metrics.csv"))
        all_dfs = []
        for file in csv_files:
            symbol_name = os.path.basename(file).strip('_筛选策略metrics.csv')
            print(os.path.basename(file).strip('_筛选策略metrics.csv'))
            df = pd.read_csv(file)
            df_res = df.describe().round(4)
            df_res['symbol'] = symbol_name
            res = df_res.loc['mean']
            res = {'symbol': symbol_name,'count':df_res.loc['count','total+总收益率%'],**res}

            all_dfs.append(res)
        else:
            resdf = pd.DataFrame(all_dfs)
            resdf.rename(columns={k:k.split("+")[-1] for k in resdf.columns}, inplace=True)
            output_file = rf"{output_dir0}\策略_均值.csv"
            resdf.to_csv(output_file, index=False, encoding='utf-8-sig')
            print(resdf)
    if True == 1:
        # 读取并合并所有文件
        csv_files = glob.glob(os.path.join(output_dir0, "*_all_equity_curve.csv"))
        all_dfs = pd.DataFrame()
        symbol_list = []
        for file in csv_files:

            symbol_name = os.path.basename(file).strip('_all_equity_curve.csv')
            symbol_list.append(symbol_name)
            print(os.path.basename(file).strip('_all_equity_curve.csv'))
            df = pd.read_csv(file)
            df_col = [i for i in df.columns if "&" in i ]

            df[symbol_name] = df[df_col].mean(axis=1)
            if all_dfs.empty:
                all_dfs = df[['datetime',symbol_name]]
            else:
                all_dfs = pd.merge(all_dfs, df[['datetime',symbol_name]],on='datetime',how = 'outer')

        else:
            all_dfs = all_dfs.ffill()
            all_dfs =all_dfs.reset_index(drop=True)
            all_dfs['datetime'] = all_dfs['datetime'].str[:10]

            fig,axs = plt.subplots(nrows=2, ncols=1, figsize=(18,14),height_ratios=[2,1])
            axs[0].plot(all_dfs[symbol_list], label=symbol_list)
            # plt.xlabel()
            axs[0].set_xticks(all_dfs.index[::300],all_dfs['datetime'].iloc[::300],rotation=90)
            axs[0].set_title(f"{Ns}")
            axs[0].legend()
            axs[0].grid()
            axs[1].text(0.01,0.1,resdf.to_string(),fontsize=11)

            plt.show()



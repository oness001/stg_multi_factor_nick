# -*- coding: utf-8 -*-
import re
import zipfile
from pathlib import Path
from collections import Counter

INPUT_DIR = Path(r"D:\dec_data_zip")                     # zip 所在目录
OUTPUT_ROOT = Path(r"D:\stg_multi_factor_nick\国内期货数据解压脚本\DEC_解压")        # 解压输出根目录(可改)

ZIP_GLOB = "*.zip"            # 匹配目录下所有完成下载的 zip(未下完的 .baiduyun.p.downloading 不会命中)
ZQ_RE = re.compile(r'([A-Za-z]+)\d+_day\.csv$')   # 品种代码大小写兼容(CFFEX 大写 / DCE 小写)

# 输出 CSV 表头(与官方《3.1 期货L1/L5格式说明》30 列一一对应; 想用中文名改这里即可)
CSV_HEADER = ("instrument_id,trade_date,update_time,total_turnover,volume,last_price,open_interest,"
              "upper_limit,lower_limit,local_ts_ns,"
              "bid1,bid2,bid3,bid4,bid5,ask1,ask2,ask3,ask4,ask5,"
              "bid1_vol,bid2_vol,bid3_vol,bid4_vol,bid5_vol,"
              "ask1_vol,ask2_vol,ask3_vol,ask4_vol,ask5_vol")
_HEADER_BYTES = (CSV_HEADER + "\n").encode("utf-8")


def unzip_one(zip_path: Path):
    date_tag = zip_path.stem.split('_')[-1]          # CFFEX_20261119 → 20261119
    out_dir = OUTPUT_ROOT / date_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    n_new = n_skip = 0
    instruments = Counter()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            fname = Path(info.filename).name          # 只取文件名, 丢弃深层前缀
            if not fname.endswith('_day.csv'):
                continue
            m = ZQ_RE.search(fname)
            if m:
                instruments[m.group(1)] += 1
            dst = out_dir / fname
            # 跳过条件: 已存在且大小 == 原始大小 + 表头字节(断点续压)
            if dst.exists() and dst.stat().st_size == info.file_size + len(_HEADER_BYTES):
                n_skip += 1
                continue
            with zf.open(info) as src, open(dst, 'wb') as out:
                out.write(_HEADER_BYTES)      # 写入表头
                out.write(src.read())
            n_new += 1

    print(f"{zip_path.name}: 解压 {n_new} 个 / 跳过 {n_skip} 个 → {out_dir}")
    print(f"  品种 {len(instruments)} 个, 合约分布: {dict(sorted(instruments.items()))}")


def main():
    zips = sorted(INPUT_DIR.glob(ZIP_GLOB))
    print(f"发现 {len(zips)} 个 zip: {[z.name for z in zips]}")
    for z in zips:
        unzip_one(z)
    print("全部完成")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
主力/次主力标记生成 —— 每天每品种选出主力(DOM)与次主力(sub), 在当天目录同级生成标识文件

判定: 取每合约当日最后一张 tick 的 持仓量(列6) 与 累计成交量(列4),
     持仓量最大 = 主力(DOM), 次大 = 次主力(sub); 成交量口径交叉验证, 不一致时标记。

输出:
1. 每天目录下生成子目录 主力次主力/, 内含硬链接(零磁盘占用, 失败自动退化为复制):
     {品种}_DOM_{月份}.csv   如 i_DOM_2601.csv
     {品种}_sub_{月份}.csv   如 i_sub_2605.csv
2. DEC_ROOT\主力次主力总表.csv: 全部日期 × 品种 的 DOM/sub/月份/持仓/成交量
3. 控制台统计: 天数、每日品种数
"""
import os
import re
import shutil
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

# ==================== CONFIG ====================
DEC_ROOT = Path(r"D:\tick_data\DEC_解压")        # 每日解压根目录(内含 {日期}/{合约}_day.csv)
MARK_DIR_NAME = "主力次主力"                      # 每天目录下的标记子目录名
# ==================================================

CT_RE = re.compile(r'^([A-Za-z]+)(\d{3,4})_day\.csv$')

# DCE 品种代码 → 中文名
DCE_CN = {
    "a": "豆一", "b": "豆二", "bb": "胶合板", "bz": "纯苯", "c": "玉米", "cs": "玉米淀粉",
    "eb": "苯乙烯", "eg": "乙二醇", "fb": "纤维板", "i": "铁矿石", "j": "焦炭", "jd": "鸡蛋",
    "jm": "焦煤", "l": "聚乙烯", "lg": "原木", "lh": "生猪", "m": "豆粕", "p": "棕榈油",
    "pg": "液化石油气", "pp": "聚丙烯", "rr": "粳米", "v": "聚氯乙烯", "y": "豆油",
}


def last_metrics(csv_path: Path):
    """读文件尾部, 返回 (当日累计成交量, 持仓量) —— 最后一张 tick"""
    with open(csv_path, 'rb') as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 500))
        tail = f.read().decode('utf-8', errors='replace').rstrip().split('\n')[-1]
    c = tail.split(',')
    return int(c[4]), int(c[6])       # volume(累计), open_interest


def make_marked_link(src: Path, dst: Path):
    """硬链接(零占用) → 失败退化为复制"""
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    day_dirs = sorted(d for d in DEC_ROOT.iterdir() if d.is_dir())
    print(f"共 {len(day_dirs)} 个交易日: {day_dirs[0].name} ~ {day_dirs[-1].name}")

    all_rows = []
    n_inst_per_day = []
    for day_dir in day_dirs:
        by_inst = defaultdict(list)                       # 品种 → [(月份, 合约名, 量, 仓)]
        for f in day_dir.glob('*_day.csv'):
            m = CT_RE.match(f.name)
            if not m:
                continue
            vol, oi = last_metrics(f)
            by_inst[m.group(1)].append((m.group(2), f, vol, oi))

        mark_dir = day_dir / MARK_DIR_NAME
        mark_dir.mkdir(exist_ok=True)
        for old in mark_dir.glob('*.csv'):
            old.unlink()                                  # 重跑清理

        for inst, lst in sorted(by_inst.items()):
            lst.sort(key=lambda x: -x[3])                 # 按持仓量降序
            (dom_m, dom_f, dom_v, dom_o), (sub_m, sub_f, sub_v, sub_o) = lst[0], lst[1]
            vol_dom = max(lst, key=lambda x: x[2])        # 成交量口径交叉验证
            flag = "" if vol_dom[0] == dom_m else "量仓不一致"
            make_marked_link(dom_f, mark_dir / f"{inst}_DOM_{dom_m}.csv")
            make_marked_link(sub_f, mark_dir / f"{inst}_sub_{sub_m}.csv")
            all_rows.append({"日期": day_dir.name, "品种": inst, "品种中文名": DCE_CN.get(inst, "未知"),
                             "DOM": f"{inst}{dom_m}", "DOM月份": dom_m, "DOM持仓": dom_o, "DOM成交量": dom_v,
                             "sub": f"{inst}{sub_m}", "sub月份": sub_m, "sub持仓": sub_o, "sub成交量": sub_v,
                             "标记": flag})
        n_inst_per_day.append(len(by_inst))

    out = DEC_ROOT / "主力次主力总表.csv"
    pd.DataFrame(all_rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"每日品种数: 最少 {min(n_inst_per_day)} / 最多 {max(n_inst_per_day)} / 平均 {np.mean(n_inst_per_day):.1f}")
    n_flag = sum(1 for r in all_rows if r["标记"])
    print(f"总表 {len(all_rows)} 行 → {out}; 量仓不一致 {n_flag} 条")


if __name__ == "__main__":
    main()

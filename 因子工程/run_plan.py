# -*- coding: utf-8 -*-
import subprocess
import sys
import os

PY   = r"C:/Users/T14p/PycharmProjects/stg_multi_factor_nick/.venv/Scripts/python.exe"

scripts = [

    rf"D:\stg_multi_factor_nick\因子工程\测试文档\run_stg_pro_V600-批量运行.py",
   rf"D:\stg_multi_factor_nick\因子工程\全流程运行文档\策略-组合优化选择V600-both.py",
]

for i, s in enumerate(scripts, 1):
    print("=== [{}/{}] {} ===".format(i, len(scripts), s), flush=True)
    r = subprocess.run([PY, s])
    if r.returncode != 0:
        print("=== FAILED at {} (code {}) ===".format(s, r.returncode), flush=True)
        sys.exit(r.returncode)

print("=== ALL DONE ===", flush=True)
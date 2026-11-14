# -*- coding: utf-8 -*-
import subprocess
import sys
import os

PY   = r"D:\nick01\stg_multi_factor_nick\.venv12\Scripts\python.exe"
BASE = r"D:\nick01\stg_multi_factor_nick"

scripts = [
    os.path.join(BASE, "因子工程", "run_yz_pro_V2.py"),
    os.path.join(BASE, "因子工程", "run_yz_pro_V2-profit.py"),
    os.path.join(BASE, "因子工程", "run_yz_pro_V2-profit-pro.py"),
    os.path.join(BASE, "全流程运行文档", "策略-组合优化选择-jason2.py"),
]

for i, s in enumerate(scripts, 1):
    print("=== [{}/{}] {} ===".format(i, len(scripts), s), flush=True)
    r = subprocess.run([PY, s])
    if r.returncode != 0:
        print("=== FAILED at {} (code {}) ===".format(s, r.returncode), flush=True)
        sys.exit(r.returncode)

print("=== ALL DONE ===", flush=True)
from apscheduler.schedulers.blocking import BlockingScheduler
from datetime import datetime, timedelta
import subprocess
import time

scheduler = BlockingScheduler()

def run_task1():
    print(f"[{datetime.now()}] 开始执行任务1")
    return
    try:
        subprocess.run(
            [
                r"C:\CTA_run\myenv\Scripts\python.exe",
                r"C:\CTA_run\IB_CTA_SYS_real003\定时_整体启动_run_real.py"
            ],
            shell=True,
            check=True
        )
        print(f"[{datetime.now()}] 任务1执行完成")
    except Exception as e:
        print(f"任务1执行失败：{e}")

def run_task2():
    print(f"[{datetime.now()}] 开始执行任务2")
    return
    try:
        subprocess.run(
            [
                r"C:\CTA_run\myenv\Scripts\python.exe",
                r"C:\CTA_run\IB_CTA_SYS_real005\定时_整体启动_run_real.py"
            ],
            shell=True,
            check=True
        )
        print(f"[{datetime.now()}] 任务2执行完成")
    except Exception as e:
        print(f"任务2执行失败：{e}")

def check_task(stop_date):
    print(f"[{datetime.now()}] 监控启动，将运行到：{stop_date}")
    while datetime.now() < stop_date:
        print(f"[{datetime.now()}] 运行中... stop at: {stop_date}")
        time.sleep(10)  # 必须加，否则CPU爆满

    print(f"[{datetime.now()}] 到达结束时间，关闭调度器")
    scheduler.shutdown()  # 必须加，否则脚本不退出

# 执行时间
run_date0 = datetime(2026, 4, 8, 11, 55, 29)

# 添加任务
scheduler.add_job(run_task1, 'date', run_date=run_date0)
scheduler.add_job(run_task2, 'date', run_date=run_date0 + timedelta(seconds=15))
scheduler.add_job(check_task, 'date', args=[run_date0])

# 启动
if __name__ == '__main__':
    try:
        print("定时任务已启动")
        scheduler.start()
        scheduler.shutdown()
    except Exception as e:
        print(e)

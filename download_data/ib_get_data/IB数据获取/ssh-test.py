# -*- coding: utf-8 -*-
"""
一次性配置：生成 ed25519 密钥 -> 用密码登录服务器 -> 安装公钥 -> 验证密钥登录。
跑成功一次以后，tunnel.bat 直接跑，永不再要密码。
"""
import subprocess
import sys
from pathlib import Path

import paramiko

# ============ 配置区 ============
HOST     = "47.239.47.67"
PORT     = 22
USER     = "administrator"
PASSWORD = ""   #
# ================================

KEY_PATH = Path.home() / ".ssh" / "id_ed25519"
PUB_PATH = Path(str(KEY_PATH) + ".pub")


def ensure_key():
    KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if KEY_PATH.exists() and PUB_PATH.exists():
        print(f"[+] key already exists: {KEY_PATH}")
        return
    print("[*] generating ed25519 key ...")
    subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-f", str(KEY_PATH), "-N", ""],
        check=True,
    )
    print(f"[+] key generated: {KEY_PATH}")


def install_pubkey():
    pub = PUB_PATH.read_text(encoding="utf-8").strip()
    if not pub.startswith("ssh-ed25519 "):
        print(f"[!] unexpected pubkey content: {pub[:40]}...")
        return False

    print(f"[*] connecting {USER}@{HOST}:{PORT} ...")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(
            hostname=HOST,
            port=PORT,
            username=USER,
            password=PASSWORD,
            allow_agent=False,
            look_for_keys=False,
            timeout=15,
            banner_timeout=15,
            auth_timeout=15,
        )
    except Exception as e:
        print(f"[!] ssh connect failed: {e}")
        return False

    print("[+] password auth OK")

    # 幂等：先 grep，有就不重复加
    remote_cmd = (
        "mkdir -p ~/.ssh && chmod 700 ~/.ssh && "
        f"grep -qF '{pub}' ~/.ssh/authorized_keys 2>/dev/null || "
        f"echo '{pub}' >> ~/.ssh/authorized_keys; "
        "chmod 600 ~/.ssh/authorized_keys && "
        f"grep -cF '{pub}' ~/.ssh/authorized_keys"
    )
    _, stdout, stderr = client.exec_command(remote_cmd)
    out = stdout.read().decode(errors="replace").strip()
    err = stderr.read().decode(errors="replace").strip()
    rc = stdout.channel.recv_exit_status()
    client.close()

    if rc != 0:
        print(f"[!] remote install failed rc={rc}, stderr={err}")
        return False
    print(f"[+] authorized_keys 中匹配行数 = {out}")
    return True


def test_key_login():
    print("[*] testing key-based login ...")
    r = subprocess.run(
        [
            "ssh", "-i", str(KEY_PATH), "-p", str(PORT),
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "ConnectTimeout=10",
            f"{USER}@{HOST}", "echo OK",
        ],
        capture_output=True, text=True,
    )
    if r.returncode == 0 and "OK" in r.stdout:
        print("[+] key login works ✅")
        return True
    print(f"[!] key login failed rc={r.returncode}")
    print(f"    stderr: {r.stderr.strip()}")
    return False


def main():
    ensure_key()
    if not install_pubkey():
        sys.exit(1)
    if not test_key_login():
        sys.exit(1)
    print()
    print("=== DONE ===")
    print("以后直接双击 tunnel.bat 即可，不再需要密码。")


if __name__ == "__main__":
    main()
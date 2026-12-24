"""
州州語音 - 單一入口

Windows 廣東話語音輸入工具，預設本機識別。
雙擊此文件或執行 python main.py 啟動應用。
"""

import ctypes
import multiprocessing
import sys
import time

_MUTEX_NAME = "Global\\ZhouZhouVoice_SingleInstance"
_RESTART_WAIT_SECONDS = 30  # 模式切換重啟時，等舊進程釋放 mutex 嘅上限


def _try_acquire_mutex() -> bool:
    """建立單實例 mutex。True = 取得；False = 已有實例。"""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    mutex = kernel32.CreateMutexW(None, False, _MUTEX_NAME)
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        kernel32.CloseHandle(mutex)
        return False
    # 不關閉 handle，讓 Mutex 隨進程存活，退出時自動釋放
    return True


def _acquire_instance(wait_seconds: float = 0) -> bool:
    """取得單實例；wait_seconds > 0 時輪詢等待舊進程退出（模式切換重啟用）。"""
    deadline = time.monotonic() + wait_seconds
    while not _try_acquire_mutex():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)
    return True


def main():
    restarting = "--restart" in sys.argv
    if not _acquire_instance(_RESTART_WAIT_SECONDS if restarting else 0):
        ctypes.windll.user32.MessageBoxW(
            None,
            "州州語音已在運行中。\n請先關閉已開啟的程序再嘗試。",
            "州州語音",
            0x40,  # MB_ICONINFORMATION
        )
        return
    from app.app import VoiceApp
    VoiceApp().run()


if __name__ == "__main__":
    # Nuitka 打包和 Windows 子進程必需
    multiprocessing.freeze_support()
    main()

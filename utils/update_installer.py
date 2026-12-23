"""
州州語音 - 更新安裝器

程式仍在執行時：解壓並核對 ZIP → 啟動安裝腳本 → 程式退出。
腳本：等舊程式結束 → 備份 → 複製 → 失敗則還原 → 重開程式。

腳本內容全是 ASCII，路徑經環境變數傳入：cmd 以系統字碼頁（繁中為 cp950）讀取
bat 檔，把中文路徑寫入腳本會變成亂碼。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import zipfile
from pathlib import Path

from utils.logger import get_logger
from utils.paths import APP_DATA_DIR, APP_EXE, APP_ROOT

logger = get_logger("update_installer")

_EXE_NAME = "zhouzhou-voice.exe"

_SCRIPT = r"""@echo off
setlocal
set "SYS=%SystemRoot%\System32"
set /a N=0
:wait
"%SYS%\tasklist.exe" /FI "PID eq %ZV_PID%" /NH 2>NUL | "%SYS%\find.exe" " %ZV_PID% " >NUL
if errorlevel 1 goto install
set /a N+=1
if %N% GEQ 30 "%SYS%\taskkill.exe" /F /PID %ZV_PID% >NUL 2>&1
"%SYS%\PING.EXE" -n 2 127.0.0.1 >NUL
if %N% LSS 40 goto wait
set "REASON=EXIT"
goto failed
:install
"%SYS%\robocopy.exe" "%ZV_APP%" "%ZV_BACKUP%" /E /R:2 /W:1 >NUL
if errorlevel 8 (
    set "REASON=BACKUP"
    goto failed
)
"%SYS%\robocopy.exe" "%ZV_NEW%" "%ZV_APP%" /E /R:10 /W:1 >NUL
if not errorlevel 8 goto cleanup
set "REASON=COPY"
"%SYS%\robocopy.exe" "%ZV_BACKUP%" "%ZV_APP%" /E /R:2 /W:1 >NUL
if not errorlevel 8 goto failed
>"%ZV_FAILED%" echo ROLLBACK
goto restart
:failed
>"%ZV_FAILED%" echo %REASON%
:cleanup
rmdir /s /q "%ZV_BACKUP%" 2>NUL
:restart
rmdir /s /q "%ZV_STAGE%" 2>NUL
start "" /D "%ZV_APP%" "%ZV_EXE%"
(goto) 2>NUL & del "%~f0"
"""

_FAILURE_TEXT = {
    "EXIT": "舊程式未能完全結束",
    "BACKUP": "未能備份舊版",
    "COPY": "有檔案被佔用或沒有寫入權限，已還原舊版",
    "ROLLBACK": "未能完整還原舊版，請手動下載並重新安裝",
}


class UpdateError(Exception):
    """可直接顯示給用戶的更新錯誤。"""


def _stage_dir() -> Path:
    return APP_DATA_DIR / "_update_new"


def _failed_file() -> Path:
    return APP_DATA_DIR / "update_failed.log"


def _check_writable(app_root: Path) -> None:
    """退出程式前先確認有寫入權限，否則退出後才失敗。"""
    probe = app_root / f"_update_probe_{os.getpid()}"
    try:
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as err:
        raise UpdateError("程式資料夾沒有寫入權限") from err


def prepare_update(zip_path: Path, cancel: threading.Event) -> Path | None:
    """解壓並核對更新檔，回傳新版所在資料夾；已取消則回傳 None。

    extractall 會核對每個檔案的 CRC，損壞的 ZIP 在此處已報錯，舊程式仍在執行。
    """
    stage = _stage_dir()
    shutil.rmtree(stage, ignore_errors=True)
    done = False
    try:
        _check_writable(APP_ROOT)
        with zipfile.ZipFile(zip_path) as archive:
            members = archive.infolist()
            size = sum(m.file_size for m in members)
            # 解壓一份，備份舊版一份
            if shutil.disk_usage(APP_DATA_DIR).free < size * 2:
                raise UpdateError(f"磁碟空間不足，需要約 {size * 2 // 1024 ** 2} MB")
            for member in members:
                if cancel.is_set():
                    return None
                archive.extract(member, stage)
        root = next(stage.glob(f"*/{_EXE_NAME}"), stage / _EXE_NAME).parent
        if not (root / _EXE_NAME).is_file() or not (root / "VERSION").is_file():
            raise UpdateError("更新檔內容不完整")
        done = True
        return root
    except zipfile.BadZipFile as err:
        raise UpdateError("更新檔已損壞，請重試") from err
    finally:
        zip_path.unlink(missing_ok=True)
        if not done:
            shutil.rmtree(stage, ignore_errors=True)


def launch_installer(new_root: Path) -> None:
    """啟動安裝腳本。呼叫後程式須立即退出。"""
    backup = APP_DATA_DIR / "_update_backup"
    shutil.rmtree(backup, ignore_errors=True)
    _failed_file().unlink(missing_ok=True)

    script = APP_DATA_DIR / "_update.bat"
    script.write_bytes(_SCRIPT.replace("\n", "\r\n").encode("ascii"))
    env = os.environ | {
        "ZV_PID": str(os.getpid()),
        "ZV_APP": str(APP_ROOT),
        "ZV_EXE": str(APP_EXE),
        "ZV_NEW": str(new_root),
        "ZV_STAGE": str(_stage_dir()),
        "ZV_BACKUP": str(backup),
        "ZV_FAILED": str(_failed_file()),
    }
    logger.info("啟動更新腳本: %s", script)
    # 不可用 DETACHED_PROCESS：沒有主控台時，bat 執行到第一句 echo 便會中斷
    subprocess.Popen(
        # 用相對路徑：資料夾名稱含 & 等字元時，cmd /c 不會誤解
        ["cmd", "/c", f".\\{script.name}"],
        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
        close_fds=True, cwd=str(APP_DATA_DIR), env=env,
    )


def consume_update_failure() -> str:
    """取出上次更新的失敗原因（只取一次）；沒有失敗則回傳空字串。"""
    path = _failed_file()
    try:
        code = path.read_text("ascii", errors="replace").strip()
        path.unlink()
    except OSError:
        return ""
    logger.warning("上次更新失敗: %s", code)
    return _FAILURE_TEXT.get(code, "原因不明")

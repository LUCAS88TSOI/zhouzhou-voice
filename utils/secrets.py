"""
州州語音 - 敏感資訊遮蔽

API Key 會透過三條路徑洩漏進 `%APPDATA%\\zhouzhou-voice\\logs\\app.log` 與設定頁：

1. 金鑰放在 URL query（`?key=...`）時，urllib3 的例外訊息含完整 request_uri
2. 使用者把整條含 query 的 URL 貼進「API URL」欄位（該欄位不是密碼框）
3. 伺服器回應 body 原樣回顯金鑰

使用者回報 bug 時把 app.log 貼上 GitHub issue，等同公開送出可計費的金鑰。
所有會寫進 log、顯示在 UI、或 raise 給上層的訊息都必須先過這裡。
"""

from __future__ import annotations

import base64
import ctypes
import json
import re
import sys
from collections.abc import Callable
from ctypes import wintypes
from typing import Any
from urllib.parse import urlsplit, urlunsplit

REDACTED = "[REDACTED]"

# 短金鑰（自架 Ollama / LM Studio / one-api 常見 sk-1234、test）洩漏後
# 一樣可用，門檻只需擋住空字串與單字元造成整段訊息被打爛。
_MIN_SECRET_LEN = 3

# URL query 中常見的金鑰參數名
_KEY_PARAM_RE = re.compile(
    r"(?i)\b(api[-_]?key|key|access[-_]?token|token|password|secret)=[^&\s\"']+"
)


def redact(message: str, secret: str | None) -> str:
    """把訊息中的金鑰換成 [REDACTED]。"""
    if not message:
        return message
    if secret and len(secret) >= _MIN_SECRET_LEN:
        message = message.replace(secret, REDACTED)
    # 即使不知道金鑰值（例如使用者把 key 貼進了 API URL 欄位），
    # 也要把 URL query 裡看起來像金鑰的參數一併遮掉
    return _KEY_PARAM_RE.sub(lambda m: f"{m.group(1)}={REDACTED}", message)


def safe_url(url: str) -> str:
    """
    移除 URL 的 query 與 userinfo，供 log／UI 顯示。

    使用者常把文件上整條含 `?key=...` 的 URL 貼進「API URL」欄位，
    直接記 endpoint 就等於把金鑰寫進 log。
    """
    if not url:
        return url
    try:
        parts = urlsplit(url)
    except ValueError:
        return REDACTED

    netloc = parts.netloc
    if "@" in netloc:  # 剝掉 user:pass@
        netloc = netloc.rsplit("@", 1)[-1]

    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


# ─── 設定檔金鑰加密（Windows DPAPI，只有同一 Windows 用戶能解開）────

_PREFIX = "dpapi:"
# 直接對文字做，損壞或截斷的設定檔也能處理
_KEY_FIELD_RE = re.compile(r'("api_key"\s*:\s*)"((?:[^"\\]|\\.)*)("|\\?\Z)')


class _Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_char))]


def _dpapi(func: str, data: bytes) -> bytes:
    if sys.platform != "win32":
        raise OSError("DPAPI 只支援 Windows")
    source = _Blob(len(data), ctypes.cast(ctypes.create_string_buffer(data, len(data)), ctypes.POINTER(ctypes.c_char)))
    target = _Blob()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    # 0x1 = CRYPTPROTECT_UI_FORBIDDEN，不彈系統視窗
    if not getattr(crypt32, func)(ctypes.byref(source), None, None, None, None, 0x1, ctypes.byref(target)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(target.data, target.size)
    finally:
        local_free = ctypes.WinDLL("kernel32").LocalFree
        local_free.argtypes = [ctypes.c_void_p]
        local_free(ctypes.cast(target.data, ctypes.c_void_p))


def protect(secret: str) -> str:
    """加密金鑰；空字串和已加密的值原樣返回。"""
    if not secret or secret.startswith(_PREFIX):
        return secret
    return _PREFIX + base64.b64encode(_dpapi("CryptProtectData", secret.encode("utf-8"))).decode("ascii")


def reveal(value: str) -> str:
    """解密 protect() 的結果；明文原樣返回。無法解密時拋 OSError 或 ValueError。"""
    if not value.startswith(_PREFIX):
        return value
    return _dpapi("CryptUnprotectData", base64.b64decode(value[len(_PREFIX):], validate=True)).decode("utf-8")


def protect_json_text(text: str) -> str:
    """加密 JSON 文字內所有 api_key 欄位，其餘內容不變。"""
    def replace(match: re.Match[str]) -> str:
        try:
            secret = json.loads(f'"{match[2]}"')
        except ValueError:
            secret = match[2]
        return f'{match[1]}"{protect(secret)}{match[3]}' if secret else match[0]

    return _KEY_FIELD_RE.sub(replace, text)


def reveal_keys(data: Any, on_error: Callable[[Exception], None]) -> Any:
    """解密巢狀設定內所有 api_key。解不開的清空，由 on_error 記錄。"""
    if isinstance(data, list):
        return [reveal_keys(item, on_error) for item in data]
    if not isinstance(data, dict):
        return data
    result = {}
    for name, value in data.items():
        if name == "api_key" and isinstance(value, str):
            try:
                value = reveal(value)
            except (OSError, ValueError) as err:
                on_error(err)
                value = ""
        result[name] = reveal_keys(value, on_error)
    return result

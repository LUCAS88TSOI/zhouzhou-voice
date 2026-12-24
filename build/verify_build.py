"""
打包後驗證腳本 - 檢測關鍵模組是否正確打包

在打包完成後運行，確保 PySide6 和 QtMultimedia 等關鍵模組可用。
"""
from __future__ import annotations

import sys


def verify_pyside6() -> bool:
    """驗證 PySide6 核心模組可導入。"""
    errors = []

    # 測試 QtWidgets
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as e:
        errors.append(f"QtWidgets: {e}")

    # 測試 QtCore
    try:
        from PySide6.QtCore import Qt
    except ImportError as e:
        errors.append(f"QtCore: {e}")

    # 測試 QtGui
    try:
        from PySide6.QtGui import QIcon
    except ImportError as e:
        errors.append(f"QtGui: {e}")

    # 測試 QtMultimedia（audio_player.py 需要）
    try:
        from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
    except ImportError as e:
        errors.append(f"QtMultimedia: {e}")

    if errors:
        print("[FAIL] PySide6 模組驗證失敗:")
        for err in errors:
            print(f"  - {err}")
        return False

    print("[OK] PySide6 模組驗證通過")
    return True


def verify_core_modules() -> bool:
    """驗證其他核心模組。"""
    errors = []

    # 測試 sherpa_onnx
    try:
        import sherpa_onnx
    except ImportError as e:
        errors.append(f"sherpa_onnx: {e}")

    # 測試 sounddevice
    try:
        import sounddevice
    except ImportError as e:
        errors.append(f"sounddevice: {e}")

    # 測試 opencc
    try:
        import opencc
    except ImportError as e:
        errors.append(f"opencc: {e}")

    if errors:
        print("[FAIL] 核心模組驗證失敗:")
        for err in errors:
            print(f"  - {err}")
        return False

    print("[OK] 核心模組驗證通過")
    return True


def main() -> int:
    """運行所有驗證。"""
    print("=" * 50)
    print("  打包驗證")
    print("=" * 50)
    print()

    all_passed = True

    if not verify_pyside6():
        all_passed = False

    if not verify_core_modules():
        all_passed = False

    print()
    if all_passed:
        print("[SUCCESS] 所有驗證通過！")
        return 0
    else:
        print("[FAILED] 驗證失敗，請檢查打包配置！")
        return 1


if __name__ == "__main__":
    sys.exit(main())

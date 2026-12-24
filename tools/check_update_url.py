"""發布前核對：網站版本檔的下載網址能否通過更新程式的可信清單。

    python tools/check_update_url.py

GitHub 更換檔案主機會令所有已安裝版本更新失敗，單元測試的假伺服器發現不到。
同時核對版本檔的 sha256 與 GitHub 記錄的安裝檔校驗碼一致；缺少或不符，新版用戶都不能更新。
只讀取回應標頭，不下載檔案。成功回傳 0，失敗回傳 1。
"""

import json
import sys
from pathlib import Path

import urllib3

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gui.update_dialog import UpdateDialog  # noqa: E402
from utils.logger import get_logger  # noqa: E402
from utils.update_installer import UpdateError  # noqa: E402
from utils.updater import VERSION_CHECK_URL, is_trusted_download_url  # noqa: E402

LATEST_RELEASE_API = "https://api.github.com/repos/LUCAS88TSOI/zhouzhou-voice-releases/releases/latest"


def main() -> int:
    logger = get_logger("check_update_url")
    http = urllib3.PoolManager(retries=False, timeout=urllib3.Timeout(connect=10, read=30))
    data = json.loads(http.request("GET", VERSION_CHECK_URL).data)
    try:
        if not is_trusted_download_url(data["download_url"]):
            raise UpdateError("版本檔的下載網址不在可信清單")
        resp = UpdateDialog._open_download(http, data["download_url"])
        size = int(resp.headers.get("Content-Length", 0)) // 1024 ** 2
        resp.close()
        if size < 100:  # 例如誤填發行頁網址，回傳的是網頁
            raise UpdateError(f"下載的不是安裝檔（{size} MB）")
        release = json.loads(http.request("GET", LATEST_RELEASE_API, headers={"User-Agent": "release-check"}).data)
        digests = {a["name"]: a.get("digest") or "" for a in release["assets"]}
        expected = digests.get(data["download_url"].rsplit("/", 1)[-1], "").removeprefix("sha256:")
        if not expected or data.get("sha256", "").lower() != expected:
            raise UpdateError(f"web/version.json 的 sha256 應為 {expected or '（GitHub 未提供）'}")
    except UpdateError as err:
        logger.error("核對失敗: %s", err)
        return 1
    logger.info("核對通過: v%s，%d MB", data["version"], size)
    return 0


if __name__ == "__main__":
    sys.exit(main())

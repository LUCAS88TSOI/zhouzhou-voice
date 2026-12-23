"""統計桌面程式規模。執行時加 --check 可核對原始行數減半目標。"""
import argparse
import ast
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = 23253
LIMIT = BASELINE // 2
PACKAGES = ("app", "core", "gui", "hotword", "llm", "transcribe", "utils")


def measure(path: Path) -> tuple[int, int, int]:
    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(path))
    docs = set()
    statements = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            docs.update(range(node.lineno, node.end_lineno + 1))
        else:
            statements += 1
    lines = source.splitlines()
    code = sum(
        1 for index, line in enumerate(lines, 1)
        if index not in docs and line.strip() and not line.lstrip().startswith("#")
    )
    return len(lines), code, statements


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="超出目標時以 1 結束")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = [ROOT / "main.py"]
    for package in PACKAGES:
        folder = ROOT / package
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        files.extend(folder.rglob("*.py"))
    total, code, statements = map(sum, zip(*(measure(path) for path in files), strict=True))
    logging.info("files=%d physical=%d code=%d statements=%d", len(files), total, code, statements)
    logging.info("reduction=%.2f%% limit=%d excess=%d", 100 * (1 - total / BASELINE), LIMIT, max(0, total - LIMIT))
    return int(args.check and total > LIMIT)


if __name__ == "__main__":
    raise SystemExit(main())

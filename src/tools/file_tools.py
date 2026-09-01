import os
from src.tools.registry import register_tool

MAX_FILE_SIZE = 1024 * 100  # 100 KB
BLOCKED_PREFIXES = ("/etc/shadow", "/etc/passwd")


@register_tool("read_file", risk="safe")
def read_file(path: str) -> str:
    path = os.path.expanduser(path)
    path = os.path.realpath(path)

    for blocked in BLOCKED_PREFIXES:
        if path.startswith(blocked):
            return f"Access denied: {path}"

    if not os.path.isfile(path):
        return f"File not found: {path}"

    size = os.path.getsize(path)
    if size > MAX_FILE_SIZE:
        return f"File too large ({size} bytes, limit {MAX_FILE_SIZE}): {path}"

    with open(path, "r", errors="replace") as f:
        content = f.read(MAX_FILE_SIZE)

    return content

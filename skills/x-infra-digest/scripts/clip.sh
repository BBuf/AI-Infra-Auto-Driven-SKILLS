#!/bin/bash
# 把一张 PNG 放到系统剪贴板，然后在 Lark 网页版里按 cmd+v 贴进去。
# 用法: bash tools/clip.sh /abs/path/to.png
set -eu
f="${1:?要给一个 png 路径}"
[ -f "$f" ] || { echo "找不到 $f" >&2; exit 1; }
osascript -e "set the clipboard to (read (POSIX file \"$f\") as «class PNGf»)"
echo "已放进剪贴板：$f"

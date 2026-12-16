#!/usr/bin/env python3
"""帖子 id -> 北京时间。用法：python3 when.py <id> [<id> ...]  或  管道喂 id"""

import datetime
import sys

EPOCH = 1288834974657
TZ = datetime.timezone(datetime.timedelta(hours=8))
ids = sys.argv[1:] or [l.strip() for l in sys.stdin if l.strip()]
for s in ids:
    try:
        n = int(s)
    except ValueError:
        print(f"{s}\t(不是 id)")
        continue
    dt = datetime.datetime.fromtimestamp(((n >> 22) + EPOCH) / 1000, TZ)
    print(f"{s}\t{dt:%Y-%m-%d %H:%M}")

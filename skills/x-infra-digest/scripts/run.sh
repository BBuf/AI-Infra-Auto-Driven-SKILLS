#!/bin/bash
# launchd 每天 12:03 调一次；距上次成功不足 40 小时就直接退出，所以实际两天发一期。
# 手动跑：bash scripts/run.sh [--force] [--dry]
set -u
SKILL="$HOME/.claude/skills/x-infra-digest"
LOG="$SKILL/state/run.log"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

cd "$SKILL" || exit 1
FORCE=0; DRY=0
for a in "$@"; do [ "$a" = "--force" ] && FORCE=1; [ "$a" = "--dry" ] && DRY=1; done

if [ "$FORCE" -eq 0 ]; then
  gate=$(/usr/bin/python3 - <<'PY'
import json, datetime, pathlib
p = pathlib.Path.home()/".claude/skills/x-infra-digest/state/config.json"
try:
    last = json.loads(p.read_text()).get("last_run")
except Exception:
    last = None
if not last:
    print("go"); raise SystemExit
try:
    t = datetime.datetime.fromisoformat(str(last).replace("Z", "+00:00"))
except ValueError:
    print("go"); raise SystemExit
if t.tzinfo is None:
    t = t.replace(tzinfo=datetime.timezone.utc)
hrs = (datetime.datetime.now(datetime.timezone.utc) - t).total_seconds()/3600
print("go" if hrs >= 40 else "skip %.1fh" % hrs)
PY
)
  if [ "$gate" != "go" ]; then say "跳过 ${gate}"; echo "$gate"; exit 0; fi
fi

if [ "$DRY" -eq 1 ]; then echo "gate=go（--dry，不调 claude）"; exit 0; fi

say "开始"
claude -p --permission-mode bypassPermissions \
  "用 x-infra-digest skill 准备这一期：抓 X（命令行没有浏览器面板，走 scripts/collect_headless.js）、筛选、写中英两版、出长图、更新 state。第 7 步发 Lark 跳过，发送要在 app 里用我自己的账号做。全程不要问我。遇到 X 登录态失效、或筛完不足 4 条，就停下来把原因写进 state/run.log。" \
  >> "$LOG" 2>&1
code=$?
/usr/bin/python3 -I "$SKILL/scripts/site.py" >> "$LOG" 2>&1 && say "站点已重建" || say "站点重建失败"
say "结束 exit=$code"
if [ "$code" -eq 0 ]; then
  d=$(date '+%Y-%m-%d')
  n=$(ls "$SKILL/runs/$d"/*.png 2>/dev/null | wc -l | tr -d ' ')
  if [ "${n:-0}" -gt 0 ]; then
    osascript -e "display notification \"$n 张图已就绪，在 app 里说一句发一下\" with title \"X infra 两日汇总\"" 2>/dev/null
    say "通知已发（$n 张图）"
  fi
fi
exit $code

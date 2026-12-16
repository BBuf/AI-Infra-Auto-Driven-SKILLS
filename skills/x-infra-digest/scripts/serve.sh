#!/bin/bash
# 站点的本地静态服务；tailscale serve 把 /xdigest 代理到这里。
exec /usr/bin/python3 -I -m http.server 18766 --bind 127.0.0.1 \
  --directory "$HOME/.claude/skills/x-infra-digest/site"

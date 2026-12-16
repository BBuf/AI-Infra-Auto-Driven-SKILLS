---
name: x-infra-digest
description: 每两天把 X 上 infra / agent / 大模型方向的新帖子汇总成一张高清长图，推到两个 Lark 群（中文一版、英文一版）。用户说「跑一下 X 汇总」「X digest」「两天一次那个推送」，或定时任务触发时用。
---

# X infra 两日汇总

把 X 时间线上 infra / agent / 大模型方向的新内容，做成**一张高清长图**推到 Lark。
Lark 里长文本消息很难看，所以**只发图，不发文字**；标题、日期、期数都画在图里。

两份产出，内容同源但不是互译：
- **中文版** → 自己团队的群。可以带判断和「这对我们意味着什么」。
- **英文版** → 有跨时区同事的群。**整张图不出现中文**，口气中性，只讲事实和数字。

发送用**用户自己的账号**在 Lark 网页版做，不建 bot、不要 app 凭据、不要 chat_id。

---

## 装一次

```bash
mkdir -p ~/.claude/skills && cp -r <repo>/skills/x-infra-digest ~/.claude/skills/
cd ~/.claude/skills/x-infra-digest
mkdir -p state runs && cp state/config.example.json state/config.json   # 填两个群名
npm i -g puppeteer-core          # 出图和无人值守抓取要用；已有的话跳过
```

出图用的是本机的 Chrome。找不到就设 `CHROME_PATH=/abs/path/to/chrome`；
puppeteer 装在别处就设 `PUPPETEER_CORE=/abs/path/to/puppeteer-core`。

`state/config.json` 要填的只有两个群名关键词和一份不入选的话题黑名单：

```json
{
  "issue": 0,
  "last_run": null,
  "chats": { "zh": { "group": "你的中文群名关键词", "lang": "zh" },
             "en": { "group": "你的英文群名关键词", "lang": "en" } },
  "exclude": ["内部保密项目的代号写这里", "不想看的方向写这里"]
}
```

`exclude` 里的词命中就整条丢掉，连带它的链接。公司内部的项目代号、不做的硬件方向，都写进去。
这个文件是本地的，**不要提交**。

---

## 一次完整的跑法

工作目录：`runs/<YYYY-MM-DD>/`，每期一个。

### 1. 读上一期的状态

```bash
cat state/config.json          # 两个群名、期数、exclude
tail -40 state/seen.json       # 已经发过的帖子 id，用来去重
```

`config.json` 里的 `last_run` 就是这期的起始时间。没有就取「现在往前推 48 小时」。

### 2. 抓 X

照 `references/collect.md` 做。要点：
- 优先用内置浏览器面板，用已经登录的那个 X 账号。
  页面显示 suspended 或主页空白，**停下来告诉用户**，不要代登、不要换号。
- For you 和 Following 两条时间线都要刷。
- 候选帖子要**打开原帖读全文**再写进汇总，不能只靠时间线上的截断文本，更不能靠搜索摘要。
  （有过教训：某条帖子搜索摘要给的是 250/108，原帖其实是 230/94。）
- 每条的发帖时间从帖子 id 还原，别信时间线上的「17h」：
  `时间戳ms = (id >> 22) + 1288834974657`。`scripts/when.py` 可以直接算。

### 3. 筛

先按 `state/seen.json` 去重、按 `config.json` 的 `exclude` 丢掉，再按下面的标准留：

**留**
- 有**可核对的数字**：加速比、吞吐、通过率、成本、浏览量。
- 工程上**说清了做法**：哪一层改的、为什么快、边界在哪。
- 新 benchmark / 新榜单，尤其是测 agent 自己做优化的。
- 同行的**判断和争论**，哪怕没数字（谁说某个方向是死路、谁在泼冷水）。
- 和自己团队正在做的事直接相关的。

**不留**
- 纯发布公告、纯活动宣传、纯招聘。
- 转发大于原创的二手帖（找到原帖再说）。
- 价格促销、优惠码。
- 只有口号没有内容的「X is insane」类。

一期 **8–14 条**比较合适，不要堆到 20 条以上，长图会长到没人看。

### 4. 分区排序

固定三个区，空的区就不出：

| 中文 | English |
|---|---|
| 值得细看 | Worth reading in full |
| 数据与榜单 | Numbers and leaderboards |
| 观点与争论 | Takes and disagreements |

最该看的排第一区第一条。

### 5. 写

照 `references/style.md`。一句话版：**每条 2–5 个要点，每个要点里要有一个具体的数字或做法**，
加粗只给数字和关键结论，一条里最多两处。

然后写成 `runs/<日期>/digest_zh.json` 和 `digest_en.json`：

```json
{
  "lang": "zh",
  "title": "X infra 两日汇总",
  "date": "2026-12-18",
  "issue": 1,
  "window": "12-16 19:00 → 12-18 12:00",
  "scanned": 146,
  "kept": 11,
  "footer": "可选，一行补充",
  "sections": [
    { "title": "值得细看",
      "items": [
        { "n": 1, "tag": "RSI", "internal": false,
          "title": "一句话说清这条讲什么",
          "who": "@someone · 12-16 02:15 · 5,368 浏览",
          "bullets": ["**带数字的要点**，不要形容词",
                      "第二个要点，讲做法或边界"],
          "link": "https://x.com/someone/status/123" }
      ] }
  ]
}
```

`bullets` 里 `**粗体**` 和 `` `代码` `` 都会被渲染。`internal: true` 会在条目上打「内部参考」标记，
给那些**只能内部看、不该外传**的条目用。

英文版是**重写不是翻译**：同样的事实，英文语序，不留中文标点，也不留「我们」这种站队口气。

### 6. 出图

```bash
node scripts/render.js runs/<日期>/digest_zh.json runs/<日期>
node scripts/render.js runs/<日期>/digest_en.json runs/<日期>
```

960 CSS 宽 × 2 倍图 = 1920px 实宽。条目多了会**按条目边界分页**，
每张都是完整一页，自带表头和「1 / 2」，不会从中间裁断。

**出图后一定要自己看一眼**（Read 那个 png）：查溢出、查截断、查中英混排有没有串行。
英文版里只要出现一个汉字就重做。

### 7. 推

**用用户自己的账号发，不走 bot。** 照 `references/push.md`：在内置浏览器面板里打开 Lark 网页版，
进群，`scripts/relay.py` 起中转，用合成 drop 把图丢进输入框（`cmd+v` 和合成 paste 都没用），
确认 `imgsInComposer` 是 1 再 `Enter`。一张一张来，每张发完截图确认。

群名写在 `state/config.json`，中文版发中文群、英文版发英文群，发之前核一眼别发错。

### 8. 收尾

- 重建站点：`python3 scripts/site.py`（定时跑的时候 run.sh 会自己做）。
- 把这期所有帖子的 id 追加进 `state/seen.json`（只存 id 和日期，不存正文）。
- `state/config.json` 的 `issue` +1，`last_run` 改成这次的截止时间。
- 原始抓取结果留在 `runs/<日期>/raw.json`，万一要回查。
- 给用户报一句：发了几条、两个群各几张图、这期挑了什么、有什么拿不准的。

---

## 站点（tailnet 内部可访问）

`https://<这台机器的 tailnet 名>/xdigest/` —— 按日期倒序列出每一期，点进去是那一期的全文。
右上角的按钮切的是**整页**：标题、导航、页脚、正文都跟着换，选择记在 localStorage 里，
翻页也不用重选。链接可以直接点，长图也挂在上面。

```bash
python3 scripts/site.py            # 从 runs/ 全量重建到 site/
```

怎么挂上去的：
- `scripts/serve.sh` 在 `127.0.0.1:18766` 起一个静态服务，由
  `~/Library/LaunchAgents/com.x-infra-digest-site.plist` 常驻（`KeepAlive`，开机自启）。
- `tailscale serve --bg --set-path /xdigest 18766` 把它挂到本机的 tailnet 名下。
- **不要用 `tailscale serve <目录>`**：macOS 的 App Store 版有沙箱限制，直接服务目录会被拒，
  只能走「本地端口 + 代理」这条路。
- 挂之前先 `tailscale serve status` 看一眼根路径有没有被别的服务占着；有就挂子路径，**别覆盖它**。

两个注意：
- 站点跟着这台机器走，机器关了就访问不了。
- 本机用 curl 自测要加 `--noproxy '*'`，不然系统代理会拦 `*.ts.net`，报 SSL 错。
  有系统代理的机器上才会这样，别人那边不受影响。

---

## 红线

- **这两份是内部材料。** 图里的内容、截图、数字，都不能直接搬去对外的文章、视频或公开 PR。
  凡是只能内部看的条目，`internal` 打 `true`，图上会有标记。
- `config.json` 的 `exclude` 命中就整条丢掉 —— 保密项目和不想看的方向都靠它拦。
- 不在群里发文字消息、不 @ 任何人、不回别人的帖子。这个 skill 只发图。
- 抓取只读不写：不点赞、不转发、不关注、不回复。
- 浏览器登录态是用户的，**不要登出、不要换号、不要代登**。
- 发错群了不要自己撤回，告诉用户。

---

## 定时

`scripts/com.x-infra-digest.plist` 装到 `~/Library/LaunchAgents/`，**每天 12:03** 叫一次 `scripts/run.sh`。
run.sh 看 `state/config.json` 的 `last_run`，不到 40 小时直接退出，所以实际**两天一期**。
比 cron 写「每两天」稳：某一期挂了，第二天自己补，不用等到第四天。

```bash
cp scripts/com.x-infra-digest.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.x-infra-digest.plist

bash scripts/run.sh --dry      # 只看这次会不会跑
bash scripts/run.sh --force    # 立刻跑一期，不看间隔
tail -30 state/run.log         # 上几次的结果
```

### 定时跑能做到哪一步

run.sh 调的是 `claude -p`（命令行），**没有浏览器面板**。所以：

| 步骤 | 定时跑 | 在 app 里手跑 |
|---|---|---|
| 抓 X | ✅ `scripts/collect_headless.js`，用存好的 cookie 开真 Chrome | ✅ 浏览器面板 |
| 筛、写、出图 | ✅ | ✅ |
| 发到 Lark | ❌ 要用户本人的登录态 | ✅ 浏览器面板 |

所以定时跑是**把图准备好**，然后发一条 macOS 通知；**发送那一步在 app 里做**，
用户说一句「发一下」就行，图已经在 `runs/<日期>/` 里了。
想整条一次做完，在 app 里说「跑一下 X 汇总」，第 1 步到第 8 步一起走。

### 一个凭据文件

`~/.config/x-digest/x.env`（只有定时那条路要，手跑不碰）

```
X_COOKIE=auth_token=...; ct0=...
```

从登录着 X 的浏览器里复制整条 Cookie 头，**用户自己写，不要代填**。
过期了 `collect_headless.js` 会以 exit 3 退出并把原因写进 `state/run.log`。

### 停下来不发的情况

把原因写进 `state/run.log`，**什么都不发**：
- X 登录态失效或变成只读号；
- 筛完不足 4 条（信息太少，这期不值得发）。

---

## 文件

| 路径 | 作用 |
|---|---|
| `scripts/render.js` | digest.json → 高清长图；按条目分页，每张自带表头和页码 |
| `scripts/relay.py` | 本地中转，让页面能把 PNG 读成 File（走 img+canvas） |
| `scripts/collect_headless.js` | 无人值守抓 X（cookie + 真 Chrome），手跑时用不到 |
| `scripts/site.py` | runs/ → 静态站点，按日期分页，中英切换 |
| `scripts/serve.sh` | 站点的本地静态服务（18766） |
| `scripts/com.x-infra-digest-site.plist` | 站点服务的 LaunchAgent（常驻） |
| `scripts/when.py` | 帖子 id → 北京时间 |
| `scripts/run.sh` | launchd 的入口，带 40 小时间隔闸 |
| `scripts/com.x-infra-digest.plist` | LaunchAgent 原件 |
| `references/push.md` | 用自己账号在 Lark 网页版发图的做法 |
| `references/collect.md` | 用浏览器面板抓 X 的做法和 JS |
| `references/style.md` | 中英两版的写作规范 |
| `state/config.json` | 两个群名、`exclude`、期数、`last_run`（本地，不提交） |
| `state/seen.json` | 发过的帖子 id，去重用（本地，不提交） |
| `site/` | 生成出来的站点，别手改 |
| `runs/<日期>/` | 每期的 raw.json、digest json、png（本地，不提交） |

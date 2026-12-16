# 用自己的账号发到 Lark

不走 bot，也不要 app 凭据和 chat_id。就是在 Lark 网页版里，以用户本人的身份把图贴进群里发出去。

Lark 网页版：`https://<你的租户>.larksuite.com/next/messenger/`（国内版是 feishu.cn）
用内置浏览器面板打开。面板里已经登录过；如果掉了，让用户自己登，不要代登。

## 一张图一轮

### 1. 找到群，打开它

```js
// 在 /next/messenger/ 上跑
const cards = [...document.querySelectorAll('[data-feed-id]')];
cards.map(c => c.innerText.replace(/\n+/g, ' | ').slice(0, 60))
```

从列表里找到目标群（群名写在 `state/config.json` 的 `chats`），然后：

```js
const c = [...document.querySelectorAll('[data-feed-id]')].find(x => /群名关键词/.test(x.innerText));
c.scrollIntoView({block:'center'}); c.click(); 'opened'
```

左侧列表里没有的群，用顶部搜索找一次，点开之后就会出现在列表里。

### 2. 图放进剪贴板

```bash
bash scripts/clip.sh runs/<日期>/digest_zh_p1.png
```

走的是 macOS 剪贴板（`«class PNGf»`），不用起中转服务，也不碰 DataTransfer。

### 3. 点输入框，粘贴，发送

输入框要**真的点一下**（先截图再按坐标点，自动模式不接受没有截图的点击）。
然后 `cmd+v`，等图片在输入框里出现（截图确认，一般 1–3 秒），再 `Enter` 发出去。

```
computer -> screenshot
computer -> left_click   输入框
computer -> key   cmd+v
computer -> screenshot   确认图进去了
computer -> key   Enter
computer -> screenshot   确认发出去了
```

**不要**在图还没出现的时候就按 Enter，会发出一条空消息。

### 4. 多张图

一张一张来：clip → 点 → cmd+v → 等 → Enter。
两张之间隔一两秒，别连着糊上去。

## 规矩

- 只发图，不发文字，不 @ 任何人，不回别人的消息。
- 发完截一张图确认，确认不了就跟用户说没确认到，别当成发成功。
- 中文版发中文群，英文版发英文群，别发错。发之前看一眼图里的语言和当前群名对不对得上。
- 发错了不要自己撤回，告诉用户。

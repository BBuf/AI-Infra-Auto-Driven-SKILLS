# 抓 X

## 账号

用内置浏览器面板里已经登录的那个 X 账号。
一旦页面出现 `Your account is suspended`，或者主页空白、别人主页 `Something went wrong`，
就是登录态不对了 —— **停下来告诉用户**，让他自己重新登录或者从别的浏览器导一次 x.com 的 cookie，
导的时候只勾 x.com 这一个域。不要代登，不要换号。

浏览器扩展那条路经常连不上，别在它身上耗时间，直接用面板。

## 刷时间线

先把窗口拉开，再滚动收集。两条时间线都要刷：先 For you，再点 Following。

```js
// 在 https://x.com/home 上跑
const sleep = ms => new Promise(r => setTimeout(r, ms));
const seen = new Map();
function grab() {
  for (const a of document.querySelectorAll('article')) {
    const link = [...a.querySelectorAll('a[href]')]
      .map(x => new URL(x.href).pathname)
      .find(p => /^\/[^/]+\/status\/\d+$/.test(p));
    if (!link || seen.has(link)) continue;
    const t = a.querySelector('time[datetime]');
    seen.set(link, { link, time: t && t.getAttribute('datetime'), txt: a.innerText.replace(/\n+/g, ' | ').slice(0, 500) });
  }
}
for (let i = 0; i < 16; i++) { grab(); scrollBy(0, 2400); await sleep(1100); }
grab();
window.__xf = [...seen.values()];
({ n: window.__xf.length })
```

一轮大概 70–80 条。换 Following：

```js
const f = [...document.querySelectorAll('[role="tab"]')].find(t => /Following/i.test(t.innerText));
if (f) f.click();
await new Promise(r => setTimeout(r, 2500));
// 再跑一遍上面的收集，存到 window.__xg
```

**注意**：`window.__xf` 存在页面上，一旦导航就没了。要先把两轮结果都读出来落盘，再去打开单条帖子。

## 筛一遍再读原帖

```js
const pat = /kernel|CUDA|GPU|infer|serving|SGLang|TensorRT|agent|RSI|MoE|KV|cache|token|throughput|latency|benchmark|Blackwell|Rubin|H100|H200|B200|MI3|quant|decode|prefill|harness|Codex|Claude|GPT-6|LLM|模型|推理/;
window.__xf.filter(x => pat.test(x.txt)).map(x => (x.time || '?').slice(5, 16) + ' ' + x.link + ' :: ' + x.txt.slice(0, 220))
```

时间线给的 `datetime` 是 **UTC**，比北京时间早 8 小时。最终汇总里一律用北京时间，
用 `scripts/when.py` 从帖子 id 还原最可靠。

## 读单条原帖

一次读两条，省往返：

```
browser_batch:
  navigate  -> https://x.com/<user>/status/<id>
  computer  -> {action: "wait", duration: 6}
  get_page_text -> {max_chars: 2200}
  （再来一组）
```

`get_page_text` 会把整条回复链一起给出来，楼下的补充和反驳经常比正文还有用
（有过一次：关键的对比数字是作者自己在楼下补的，正文里没有）。

**不要**在 `javascript_tool` 里写 `location.href = ...`：脚本会被打断，返回值拿不到。
要么用 `browser_batch`，要么导航和读分成两次调用。

## 浏览量

帖子页面上有 `1,234 Views`，`get_page_text` 里能看到。时间线上没有。
浏览量是判断一条帖子传播度的最好指标，汇总里值得带上。

# 用自己的账号发到 Lark

不走 bot，也不要 app 凭据和 chat_id。在 Lark 网页版里，以用户本人的身份把图贴进群里发出去。

Lark 网页版：`https://<你的租户>.larksuite.com/next/messenger/`（国内版是 feishu.cn）
用内置浏览器面板打开。面板里已经登录过；掉了就让用户自己登，不要代登。

## 先把两件事记牢（都是踩过的坑）

**1. `cmd+v` 没用。** 面板的按键是 CDP 合成事件，不带系统剪贴板，Lark 收不到图。
把 PNG 放进 macOS 剪贴板再按 `cmd+v`，输入框一点反应都没有。

**2. 合成 `paste` 事件也没用。** 在 contenteditable 上派发 `ClipboardEvent('paste')` 带 DataTransfer，
Lark 的编辑器不认（大概率查了 `isTrusted`）。往上找了 11 层父元素挨个派发，全部无效。

**能用的是合成 `drop`**：`dragenter` → `dragover` → `drop`，每次带一个新的 DataTransfer。
Lark 的拖拽上传认这个。

## 一张图一轮

### 1. 起中转，把图喂给页面

页面的 `fetch` 到 `127.0.0.1` 会被 Lark 的 CSP 挡掉，但 **`<img>` 能加载**，
配上中转服务的 CORS 头，`crossOrigin='anonymous'` 的图画进 canvas 也不会被污染。
所以走 img → canvas → `toBlob` → `File`。

```bash
python3 scripts/relay.py 8731 runs/<日期>/digest_zh_p1.png runs/<日期>/digest_zh_p2.png \
                           runs/<日期>/digest_en_p1.png runs/<日期>/digest_en_p2.png &
```

图的序号就是命令行上的顺序，`http://127.0.0.1:8731/0` 是第一张。发完记得 `pkill -f relay.py`。

### 2. 把窗口拉宽，找到群

面板默认太窄，左边的会话列表不出来。先 `resize_window` 到 1500×950。

```js
[...document.querySelectorAll('[data-feed-id]')].map((c,i)=>i+': '+c.innerText.split('\n')[0])
```

列表是**虚拟滚动**的，一次只渲染十几个。找不到就滚：

```js
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
let box=document.querySelector('[data-feed-id]');
while(box && box.scrollHeight<=box.clientHeight+5) box=box.parentElement;
let found=null;
for(let i=0;i<10 && !found;i++){
  found=[...document.querySelectorAll('[data-feed-id]')].find(c=>/群名关键词/i.test(c.innerText));
  if(found) break;
  box.scrollTop += 500; await sleep(600);
}
found.scrollIntoView({block:'center'});
```

**打开群要真的点**（先截图，再按坐标点）。JS 的 `.click()` 点不开，试过，右边还是空白页。

进去之后确认一下进对了：

```js
document.querySelector('[contenteditable="true"]').innerText   // 「发送给 <群名>」
```

### 3. 把图丢进输入框

```js
window.__dropImg = async function(idx, name){
  const im = await new Promise((res,rej)=>{const i=new Image();i.crossOrigin='anonymous';
    i.onload=()=>res(i); i.onerror=()=>rej(new Error('img load'));
    i.src='http://127.0.0.1:8731/'+idx+'?t='+Date.now();});
  const c=document.createElement('canvas'); c.width=im.naturalWidth; c.height=im.naturalHeight;
  c.getContext('2d').drawImage(im,0,0);
  const blob=await new Promise(r=>c.toBlob(r,'image/png'));
  const ed=document.querySelector('[contenteditable="true"]');
  const r=ed.getBoundingClientRect();
  const pt={clientX:Math.round(r.left+r.width/2), clientY:Math.round(r.top+r.height/2)};
  const tgt=document.elementFromPoint(pt.clientX,pt.clientY)||ed;
  for(const ty of ['dragenter','dragover','drop']){
    const f=new File([blob],name,{type:'image/png',lastModified:Date.now()});
    const dt=new DataTransfer(); dt.items.add(f);
    tgt.dispatchEvent(new DragEvent(ty,{bubbles:true,cancelable:true,composed:true,dataTransfer:dt,...pt}));
  }
  await new Promise(z=>setTimeout(z,3500));
  ed.focus();
  try{const s=getSelection(),rg=document.createRange();rg.selectNodeContents(ed);rg.collapse(false);
      s.removeAllRanges();s.addRange(rg);}catch(e){}
  return {name, px:im.naturalWidth+'x'+im.naturalHeight, bytes:blob.size,
          imgsInComposer:ed.querySelectorAll('img').length};
};
```

每次调用前先核一句群名，防止发错：

```js
const ed=document.querySelector('[contenteditable="true"]');
if(!/群名关键词/i.test(ed.innerText)) throw new Error('不是目标群，停');
await window.__dropImg(0,'digest_zh_p1.png');
```

返回里 `imgsInComposer` 必须是 1。是 0 就是没进去，**不要按回车**。

### 4. 发

`__dropImg` 已经把焦点放回输入框、光标移到末尾了，直接按回车：

```
computer -> key  Return
computer -> wait 6
computer -> screenshot     确认发出去了
```

### 5. 下一张

同一个群继续调 `__dropImg(1, ...)` 再回车。换群就回第 2 步。
两张之间隔几秒，别连着糊上去。

## 规矩

- 只发图，不发文字，不 @ 任何人，不回别人的消息。
- 每张发完截图确认；确认不了就跟用户说没确认到，别当成发成功。
- 中文版发中文群，英文版发英文群。每次 drop 之前核群名。
- 发错了不要自己撤回，告诉用户。
- 发完 `pkill -f relay.py`，并把面板视口 `resize_window` 还原成 desktop。

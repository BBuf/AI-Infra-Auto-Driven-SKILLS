// digest.json -> 高清长图 (PNG)。用法: node render.js <digest.json> [outdir]
// 每张图都是完整的一页：自带表头、页码和页脚。条目太多就分成几张，不会从中间裁断。
const fs = require('fs');
function loadPuppeteer() {
  for (const c of [process.env.PUPPETEER_CORE, 'puppeteer-core', 'puppeteer']) {
    if (!c) continue;
    try { return require(c); } catch (e) { /* 继续试下一个 */ }
  }
  console.error('找不到 puppeteer-core。`npm i -g puppeteer-core`，或设 PUPPETEER_CORE=/abs/path/to/puppeteer-core');
  process.exit(2);
}
const puppeteer = loadPuppeteer();
const CHROME = process.env.CHROME_PATH || [
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Chromium.app/Contents/MacOS/Chromium',
  '/usr/bin/google-chrome', '/usr/bin/chromium',
].find(p => fs.existsSync(p));
if (!CHROME) { console.error('找不到 Chrome。设 CHROME_PATH=/abs/path/to/chrome'); process.exit(2); }
const path = require('path');

const W = 960;     // CSS 宽度；2 倍图 -> 1920px 实宽
const DPR = 2;
const MAXH = 3200; // 单张最大 CSS 高度（约 1:3.3），Lark 缩略图还看得清

const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const inline = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/`([^`]+)`/g, '<code>$1</code>');

const T = {
  zh: { cont: '（续）', scanned: (n, k) => `本期扫了 ${n} 条，筛出 ${k} 条`,
        src: '来源：X 时间线（For you + Following），每条都打开过原帖', internal: '内部参考',
        window: '覆盖', issue: n => `第 ${n} 期`, page: (i, n) => `${i} / ${n}` },
  en: { cont: '(cont.)', scanned: (n, k) => `${n} posts scanned, ${k} kept`,
        src: 'Source: X timelines (For you and Following); every item was opened and read', internal: 'internal only',
        window: 'window', issue: n => `issue ${n}`, page: (i, n) => `${i} / ${n}` },
};

function css(zh) {
  const font = zh ? `"PingFang SC","Hiragino Sans GB","Microsoft YaHei",-apple-system,sans-serif`
                  : `-apple-system,"SF Pro Text","Helvetica Neue",Arial,sans-serif`;
  return `*{margin:0;padding:0;box-sizing:border-box}
  body{width:${W}px;background:#fff;font-family:${font};color:#1a1d21;-webkit-font-smoothing:antialiased}
  .hd{background:#13161a;color:#fff;padding:32px 44px 28px;display:flex;justify-content:space-between;align-items:flex-end}
  .hd h1{font-size:33px;font-weight:700;letter-spacing:.5px}
  .hd .sub{margin-top:11px;font-size:16.5px;color:#9aa3ad;line-height:1.7}
  .hd .sub b{color:#e6edf3;font-weight:600}
  .pg{font-size:15px;color:#6b7280;font-family:ui-monospace,Menlo,monospace;white-space:nowrap;padding-left:20px}
  .body{padding:4px 44px 34px}
  .sec{margin-top:30px}
  .sechead{font-size:21px;font-weight:700;color:#13161a;padding-bottom:11px;border-bottom:3px solid #13161a}
  .sechead span{font-weight:400;color:#8b949e;font-size:16px}
  .item{padding:23px 0 21px;border-bottom:1px solid #e6e9ed}
  .item:last-child{border-bottom:none}
  .itop{display:flex;align-items:center;gap:10px;margin-bottom:9px}
  .num{display:inline-flex;align-items:center;justify-content:center;min-width:28px;height:28px;border-radius:7px;background:#13161a;color:#fff;font-size:16px;font-weight:700}
  .tag{font-size:13px;font-weight:600;color:#4b5563;background:#eef1f4;border-radius:5px;padding:4px 9px;letter-spacing:.3px}
  .tag.int{color:#9a3412;background:#fdf0e6}
  .ititle{font-size:22px;font-weight:700;line-height:1.45;color:#13161a}
  .iwho{margin-top:7px;font-size:15px;color:#6b7280}
  .iwho b{color:#374151}
  .ib{margin-top:13px;list-style:none}
  .ib li{position:relative;padding-left:19px;font-size:17.5px;line-height:1.78;color:#24292f;margin-bottom:7px}
  .ib li:before{content:'';position:absolute;left:3px;top:12px;width:6px;height:6px;border-radius:50%;background:#c3c9d0}
  .ib b{font-weight:700;color:#0b0d0f;background:linear-gradient(transparent 62%,#ffe9a8 62%)}
  code{font-family:ui-monospace,Menlo,monospace;font-size:16px;background:#f2f4f7;border-radius:4px;padding:1px 5px}
  .ilink{margin-top:11px;font-family:ui-monospace,Menlo,monospace;font-size:14.5px;color:#8b949e}
  .ft{margin-top:30px;padding-top:19px;border-top:1px solid #e6e9ed;font-size:14.5px;color:#8b949e;line-height:1.8}`;
}

const itemHtml = (it, L) => `<div class="item" data-n="${it.n}">
  <div class="itop"><span class="num">${it.n}</span>${it.tag ? `<span class="tag">${esc(it.tag)}</span>` : ''}${it.internal ? `<span class="tag int">${L.internal}</span>` : ''}</div>
  <div class="ititle">${inline(it.title)}</div>
  <div class="iwho">${inline(it.who || '')}</div>
  <ul class="ib">${(it.bullets || []).map(b => `<li>${inline(b)}</li>`).join('')}</ul>
  ${it.link ? `<div class="ilink">${esc(it.link.replace(/^https?:\/\//, ''))}</div>` : ''}</div>`;

// groups: [{title, cont:bool, items:[...]}]
function page(d, groups, part, total) {
  const zh = d.lang !== 'en', L = T[zh ? 'zh' : 'en'];
  return `<!doctype html><meta charset="utf-8"><style>${css(zh)}</style>
  <div class="hd"><div><h1>${esc(d.title)}</h1>
    <div class="sub">${esc(d.date)} &nbsp;·&nbsp; ${L.issue(d.issue)}<br>${L.window} <b>${esc(d.window)}</b></div></div>
    ${total > 1 ? `<div class="pg">${L.page(part, total)}</div>` : ''}</div>
  <div class="body">${groups.map(g => `<div class="sec"><div class="sechead">${esc(g.title)}${g.cont ? ` <span>${L.cont}</span>` : ''}</div>${g.items.map(i => itemHtml(i, L)).join('')}</div>`).join('')}
    <div class="ft">${L.scanned(d.scanned, d.kept)}<br>${L.src}${d.footer ? '<br>' + esc(d.footer) : ''}</div>
  </div>`;
}

(async () => {
  const [, , inp, outdir] = process.argv;
  if (!inp) { console.error('usage: node render.js <digest.json> [outdir]'); process.exit(1); }
  const d = JSON.parse(fs.readFileSync(inp, 'utf8'));
  const out = outdir || path.dirname(inp);
  fs.mkdirSync(out, { recursive: true });

  const browser = await puppeteer.launch({ executablePath: CHROME, headless: 'new', args: ['--font-render-hinting=none'] });
  const page_ = await browser.newPage();
  await page_.setViewport({ width: W, height: 1200, deviceScaleFactor: DPR });
  const shoot = async (htm, file) => {
    await page_.setContent(htm, { waitUntil: 'load' });
    await page_.evaluateHandle('document.fonts.ready');
    const h = await page_.evaluate(() => document.body.scrollHeight);
    if (file) await page_.screenshot({ path: file, fullPage: true });
    return h;
  };

  // 1) 量一遍：整页高度、每个条目和分区头的高度、以及表头+页脚的固定开销
  const all = d.sections.flatMap(s => s.items.map(it => ({ sec: s.title, it })));
  const full = await shoot(page(d, d.sections.map(s => ({ title: s.title, items: s.items })), 1, 1), null);
  const m = await page_.evaluate(() => ({
    hd: document.querySelector('.hd').getBoundingClientRect().height,
    ft: document.querySelector('.ft').getBoundingClientRect().height + 30,
    sec: [...document.querySelectorAll('.sechead')].map(e => e.getBoundingClientRect().height + 30),
    items: Object.fromEntries([...document.querySelectorAll('.item')]
      .map(e => [e.dataset.n, e.getBoundingClientRect().height])),
  }));
  const SECH = Math.max(...m.sec), OVER = m.hd + m.ft + 38;

  // 2) 先算要几张，再按平均高度装箱，避免最后一张只剩一点
  const nPages = Math.max(1, Math.ceil(full / MAXH));
  const target = nPages === 1 ? Infinity : (full - OVER) / nPages + OVER;
  const pages = [];
  let cur = [], curH = OVER, lastSec = null;
  for (const row of all) {
    const add = m.items[row.it.n] + (row.sec === lastSec ? 0 : SECH);
    if (cur.length && curH + add > target && pages.length + 1 < nPages) {
      pages.push(cur); cur = []; curH = OVER; lastSec = null;
    }
    const need = m.items[row.it.n] + (row.sec === lastSec ? 0 : SECH);
    cur.push(row); curH += need; lastSec = row.sec;
  }
  if (cur.length) pages.push(cur);

  // 3) 逐页出图
  const base = `digest_${d.lang || 'zh'}`;
  const files = [];
  for (let i = 0; i < pages.length; i++) {
    const groups = [];
    for (const row of pages[i]) {
      const g = groups[groups.length - 1];
      if (g && g.title === row.sec) g.items.push(row.it);
      else groups.push({ title: row.sec, cont: i > 0 && !groups.length && pages[i - 1].some(r => r.sec === row.sec), items: [row.it] });
    }
    const f = path.join(out, pages.length > 1 ? `${base}_p${i + 1}.png` : `${base}.png`);
    const h = await shoot(page(d, groups, i + 1, pages.length), f);
    files.push([f, h]);
  }
  await browser.close();
  for (const [f, h] of files) console.log(`${f}\t${W}x${h} CSS -> ${W * DPR}x${h * DPR}px\t${(fs.statSync(f).size / 1024).toFixed(0)}KB`);
})();

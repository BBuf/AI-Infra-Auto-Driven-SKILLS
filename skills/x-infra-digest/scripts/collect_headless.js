// 无人值守抓 X：用 ~/.config/x-digest/x.env 里的 cookie 开一个真 Chrome 刷时间线。
// 用法: node collect_headless.js <out.json> [--since 2026-12-14T12:28Z]
// 有浏览器面板的时候（在 app 里手跑）不需要这个，照 references/collect.md 走面板更稳。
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
const os = require('os'), path = require('path');

const ENV = path.join(os.homedir(), '.config/x-digest/x.env');
const UA = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36';

function cookies() {
  if (!fs.existsSync(ENV)) {
    console.error(`缺少 ${ENV}。写一行 X_COOKIE=auth_token=...; ct0=...; （从登录着 X 的浏览器里复制整条 Cookie 头）`);
    process.exit(2);
  }
  const line = fs.readFileSync(ENV, 'utf8').split('\n')
    .map(s => s.trim()).find(s => s.startsWith('X_COOKIE='));
  if (!line) { console.error(`${ENV} 里没有 X_COOKIE=`); process.exit(2); }
  return line.slice('X_COOKIE='.length).replace(/^["']|["']$/g, '').split(';')
    .map(p => p.trim()).filter(Boolean)
    .map(p => { const i = p.indexOf('='); return { name: p.slice(0, i), value: p.slice(i + 1), domain: '.x.com', path: '/' }; })
    .filter(c => c.name);
}

const SCRAPE = `(async () => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const seen = new Map();
  const grab = () => {
    for (const a of document.querySelectorAll('article')) {
      const link = [...a.querySelectorAll('a[href]')].map(x => { try { return new URL(x.href).pathname } catch { return '' } })
        .find(p => /^\\/[^/]+\\/status\\/\\d+$/.test(p));
      if (!link || seen.has(link)) continue;
      const t = a.querySelector('time[datetime]');
      seen.set(link, { link, time: t && t.getAttribute('datetime'), txt: a.innerText.replace(/\\n+/g, ' | ').slice(0, 600) });
    }
  };
  for (let i = 0; i < 18; i++) { grab(); scrollBy(0, 2400); await sleep(1200); }
  grab();
  return [...seen.values()];
})()`;

(async () => {
  const out = process.argv[2];
  if (!out) { console.error('usage: node collect_headless.js <out.json> [--since ISO]'); process.exit(1); }
  const si = process.argv.indexOf('--since');
  const since = si > 0 ? Date.parse(process.argv[si + 1]) : Date.now() - 48 * 3600e3;

  const browser = await puppeteer.launch({ executablePath: CHROME, headless: 'new',
    args: ['--window-size=1440,1000', '--disable-blink-features=AutomationControlled'] });
  const page = await browser.newPage();
  await page.setUserAgent(UA);
  await page.setViewport({ width: 1440, height: 1000 });
  await browser.setCookie(...cookies());

  const rows = new Map();
  for (const tab of ['Following', 'For you']) {
    await page.goto('https://x.com/home', { waitUntil: 'domcontentloaded', timeout: 90000 });
    await new Promise(r => setTimeout(r, 6000));
    const body = await page.evaluate(() => document.body.innerText.slice(0, 400));
    if (/suspended|Log in|Sign in to X/i.test(body) && !/Home/.test(body)) {
      console.error('登录态无效（被封、过期或被挡）。前 200 字：' + body.slice(0, 200).replace(/\n/g, ' '));
      await browser.close(); process.exit(3);
    }
    await page.evaluate(t => {
      const el = [...document.querySelectorAll('[role="tab"]')].find(x => new RegExp(t, 'i').test(x.innerText));
      if (el) el.click();
    }, tab);
    await new Promise(r => setTimeout(r, 3000));
    for (const r of await page.evaluate(SCRAPE)) if (!rows.has(r.link)) rows.set(r.link, { ...r, tab });
  }
  await browser.close();

  const EPOCH = 1288834974657;
  const list = [...rows.values()].map(r => {
    const id = (r.link.match(/status\/(\d+)/) || [])[1];
    const ms = id ? Number((BigInt(id) >> 22n)) + EPOCH : null;
    return { ...r, id, at: ms ? new Date(ms).toISOString() : null };
  }).filter(r => !r.at || Date.parse(r.at) >= since)
    .sort((a, b) => (b.at || '').localeCompare(a.at || ''));

  fs.writeFileSync(out, JSON.stringify({ collected_at: new Date().toISOString(), since: new Date(since).toISOString(), n: list.length, posts: list }, null, 1));
  console.log(`${out}\t${list.length} 条（窗口起点 ${new Date(since).toISOString()}）`);
})();

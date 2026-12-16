#!/usr/bin/env python3
"""把 runs/ 里的每一期 digest 生成一个静态站，按日期分页。

用法:
    python3 tools/site.py                 # 从 runs/ 全量重建到 site/
    python3 tools/site.py --out /some/dir

站点结构：
    index.html          按日期倒序列出每一期
    <日期>.html         那一期的全文，中英两版用按钮切
    img/<日期>_*.png    那一期的长图，页面里可以点开
没有依赖，纯静态，丢给 tailscale serve 就能看。
"""
from __future__ import annotations
import argparse, html, json, re, shutil, sys
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent
LANGS = [("zh", "中文"), ("en", "English")]

CSS = """
*{margin:0;padding:0;box-sizing:border-box}
:root{--ink:#13161a;--ink2:#24292f;--mute:#6b7280;--line:#e6e9ed;--bg:#fff;--card:#fff;--hl:#ffe9a8}
@media (prefers-color-scheme:dark){:root{--ink:#e6edf3;--ink2:#c9d1d9;--mute:#8b949e;--line:#262b31;--bg:#0f1216;--card:#161a1f;--hl:#5a4a16}}
body{background:var(--bg);color:var(--ink2);font:16px/1.7 "PingFang SC","Hiragino Sans GB",-apple-system,"Segoe UI",sans-serif;-webkit-font-smoothing:antialiased}
a{color:inherit}
.wrap{max-width:860px;margin:0 auto;padding:0 20px 72px}
.top{background:#13161a;color:#fff;margin-bottom:34px}
.top .wrap{padding-top:30px;padding-bottom:26px}
.top h1{font-size:28px;font-weight:700;letter-spacing:.4px}
.top h1 a{text-decoration:none}
.top .sub{margin-top:9px;font-size:15px;color:#9aa3ad}
.top .sub a{color:#9aa3ad}
.issues{list-style:none}
.issues li{border-bottom:1px solid var(--line)}
.issues a.row{display:flex;align-items:baseline;gap:14px;padding:17px 2px;text-decoration:none}
.issues a.row:hover{background:rgba(127,127,127,.07)}
.d{font:600 19px ui-monospace,Menlo,monospace;color:var(--ink);min-width:116px}
.meta{color:var(--mute);font-size:14.5px}
.peek{color:var(--mute);font-size:14px;margin:-6px 0 15px 2px}
.bar{display:flex;align-items:center;gap:10px;margin-bottom:26px;flex-wrap:wrap}
.btn{border:1px solid var(--line);border-radius:7px;padding:6px 14px;font-size:14.5px;color:var(--mute);background:var(--card);cursor:pointer;text-decoration:none}
.btn.on{background:#13161a;border-color:#13161a;color:#fff}
.sec{margin-top:36px}
.sechead{font-size:20px;font-weight:700;color:var(--ink);padding-bottom:10px;border-bottom:3px solid var(--ink)}
.item{padding:22px 0 19px;border-bottom:1px solid var(--line)}
.item:last-child{border-bottom:none}
.itop{display:flex;align-items:center;gap:9px;margin-bottom:8px}
.num{display:inline-flex;align-items:center;justify-content:center;min-width:26px;height:26px;border-radius:6px;background:var(--ink);color:var(--bg);font:700 15px/1 sans-serif}
.tag{font-size:12.5px;font-weight:600;color:var(--mute);background:rgba(127,127,127,.12);border-radius:5px;padding:3px 8px}
.tag.int{color:#b4530f;background:rgba(222,120,40,.16)}
h3.t{font-size:20px;font-weight:700;line-height:1.45;color:var(--ink)}
.who{margin-top:6px;font-size:14px;color:var(--mute)}
ul.b{margin-top:11px;list-style:none}
ul.b li{position:relative;padding-left:18px;font-size:16px;line-height:1.75;margin-bottom:6px}
ul.b li:before{content:'';position:absolute;left:3px;top:11px;width:5px;height:5px;border-radius:50%;background:var(--mute)}
b{font-weight:700;color:var(--ink);background:linear-gradient(transparent 62%,var(--hl) 62%)}
code{font-family:ui-monospace,Menlo,monospace;font-size:14.5px;background:rgba(127,127,127,.14);border-radius:4px;padding:1px 5px}
.src{margin-top:9px;font:14px ui-monospace,Menlo,monospace}
.src a{color:var(--mute)}
.foot{margin-top:38px;padding-top:18px;border-top:1px solid var(--line);font-size:13.5px;color:var(--mute);line-height:1.8}
.shots{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px}
.shots a{font-size:13.5px;color:var(--mute);text-decoration:none;border:1px solid var(--line);border-radius:7px;padding:5px 11px}
.hide{display:none}
"""

JS = r"""
// 挂在子路径上时，没有结尾斜杠会让相对链接解析到站外，先补上
if(!/\/$|\.html$/.test(location.pathname)) location.replace(location.pathname+'/'+location.search+location.hash);
function pick(l){
  document.querySelectorAll('[data-lang]').forEach(e=>e.classList.toggle('hide', e.dataset.lang!==l));
  document.querySelectorAll('[data-pick]').forEach(b=>b.classList.toggle('on', b.dataset.pick===l));
  try{ localStorage.setItem('xdigest.lang', l) }catch(e){}
}
document.addEventListener('DOMContentLoaded',()=>{
  let l='zh'; try{ l=localStorage.getItem('xdigest.lang')||'zh' }catch(e){}
  if(!document.querySelector('[data-lang="'+l+'"]')) l=document.querySelector('[data-lang]')?.dataset.lang||'zh';
  pick(l);
});
"""

e = lambda s: html.escape(str(s), quote=False)


def inline(s: str) -> str:
    s = e(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"(?<![\"=>])(https?://[^\s）)、，。]+)", r'<a href="\1">\1</a>', s)
    return s


def page(title: str, body: str, sub: str = "", home: bool = False) -> str:
    back = "" if home else '<a href="index.html">← 全部</a> &nbsp;·&nbsp; '
    return (f'<!doctype html><html lang="zh"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{e(title)}</title><style>{CSS}</style><script>{JS}</script>'
            f'<div class="top"><div class="wrap"><h1><a href="index.html">X infra 两日汇总</a></h1>'
            f'<div class="sub">{back}{sub}</div></div></div>'
            f'<div class="wrap">{body}</div></html>')


def render_digest(d: dict, shots: list[str]) -> str:
    out = []
    for sec in d.get("sections", []):
        items = []
        for it in sec.get("items", []):
            tags = ""
            if it.get("tag"):
                tags += f'<span class="tag">{e(it["tag"])}</span>'
            if it.get("internal"):
                tags += '<span class="tag int">内部参考</span>'
            bl = "".join(f"<li>{inline(b)}</li>" for b in it.get("bullets", []))
            link = it.get("link", "")
            src = (f'<div class="src"><a href="{e(link)}" target="_blank" rel="noopener">'
                   f'{e(link.replace("https://", ""))}</a></div>') if link else ""
            items.append(f'<div class="item"><div class="itop"><span class="num">{it.get("n","")}</span>'
                         f'{tags}</div><h3 class="t">{inline(it.get("title",""))}</h3>'
                         f'<div class="who">{inline(it.get("who",""))}</div>'
                         f'<ul class="b">{bl}</ul>{src}</div>')
        out.append(f'<div class="sec"><div class="sechead">{e(sec.get("title",""))}</div>'
                   + "".join(items) + "</div>")
    shot_links = "".join(f'<a href="img/{e(s)}" target="_blank">{e(s)}</a>' for s in shots)
    foot = (f'<div class="foot">本期扫了 {d.get("scanned","?")} 条，筛出 {d.get("kept","?")} 条<br>'
            f'{e(d.get("footer",""))}'
            + (f'<div class="shots">{shot_links}</div>' if shot_links else "") + "</div>")
    return "".join(out) + foot


def build(runs: Path, out: Path) -> list[tuple[str, dict]]:
    out.mkdir(parents=True, exist_ok=True)
    (out / "img").mkdir(exist_ok=True)
    issues = []
    for day in sorted([p for p in runs.iterdir() if p.is_dir()], reverse=True):
        langs = {}
        for code, _ in LANGS:
            f = day / f"digest_{code}.json"
            if f.exists():
                try:
                    langs[code] = json.loads(f.read_text(encoding="utf-8"))
                except json.JSONDecodeError as err:
                    print(f"  跳过 {f}: {err}", file=sys.stderr)
        if not langs:
            continue
        shots = {}
        for png in sorted(day.glob("digest_*.png")):
            code = "en" if "_en" in png.name else "zh"
            dst = f"{day.name}_{png.name}"
            shutil.copyfile(png, out / "img" / dst)
            shots.setdefault(code, []).append(dst)

        blocks, bar = [], []
        for code, label in LANGS:
            if code not in langs:
                continue
            bar.append(f'<button class="btn" data-pick="{code}" onclick="pick(\'{code}\')">{label}</button>')
            blocks.append(f'<div data-lang="{code}" class="hide">'
                          + render_digest(langs[code], shots.get(code, [])) + "</div>")
        first = langs.get("zh") or next(iter(langs.values()))
        sub = f'{e(first.get("date", day.name))} &nbsp;·&nbsp; 第 {first.get("issue","?")} 期 &nbsp;·&nbsp; 覆盖 {e(first.get("window",""))}'
        (out / f"{day.name}.html").write_text(
            page(f'X infra 汇总 {day.name}', f'<div class="bar">{"".join(bar)}</div>' + "".join(blocks), sub),
            encoding="utf-8")
        issues.append((day.name, first))

    rows = []
    for name, d in issues:
        n = sum(len(s.get("items", [])) for s in d.get("sections", []))
        peek = "、".join(it.get("tag", "") for s in d.get("sections", []) for it in s.get("items", []) if it.get("tag"))
        rows.append(f'<li><a class="row" href="{name}.html"><span class="d">{e(name)}</span>'
                    f'<span class="meta">第 {d.get("issue","?")} 期 &nbsp;·&nbsp; {n} 条 &nbsp;·&nbsp; '
                    f'覆盖 {e(d.get("window",""))}</span></a>'
                    + (f'<div class="peek">{e(peek)}</div>' if peek else "") + "</li>")
    body = (f'<ul class="issues">{"".join(rows)}</ul>' if rows
            else '<p class="meta">还没有任何一期。</p>')
    body += ('<div class="foot">X 上 agent / LLM / infra 方向的内容，每两天一期。'
             '中英两版同源，英文那版是给不读中文的同事看的。<br>'
             '内部材料，内容不要直接搬去对外的文章、视频或公开 PR。</div>')
    (out / "index.html").write_text(page("X infra 两日汇总", body, f"共 {len(issues)} 期", home=True), encoding="utf-8")
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(SKILL / "runs"))
    ap.add_argument("--out", default=str(SKILL / "site"))
    a = ap.parse_args()
    runs, out = Path(a.runs).expanduser(), Path(a.out).expanduser()
    if not runs.exists():
        sys.exit(f"没有 {runs}")
    issues = build(runs, out)
    print(f"{out}  {len(issues)} 期: " + ", ".join(n for n, _ in issues))


if __name__ == "__main__":
    main()

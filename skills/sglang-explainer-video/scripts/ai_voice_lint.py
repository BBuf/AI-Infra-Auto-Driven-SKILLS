#!/usr/bin/env python3
"""Flag the mechanical AI tells in a finished SCRIPT.md (or any text) before TTS.

The lint counts; it does not hear. Passing it is necessary, not sufficient —
`references/voice.md` is the part that needs a human read.

    ai_voice_lint.py --script SCRIPT.md [--compare OTHER/SCRIPT.md ...]
    ai_voice_lint.py --text "标题或简介"

Exit code 1 if anything FAILs.
"""

import argparse
import glob
import pathlib
import re
import sys

HAN = re.compile(r"[一-鿿]")

# Phrases that read as written-by-a-model. From references/voice.md "Never write these".
BLACKLIST = [
    "值得注意的是",
    "需要指出的是",
    "不难看出",
    "众所周知",
    "显而易见",
    "总的来说",
    "综上所述",
    "总而言之",
    "由此可见",
    "归根结底",
    "本期",
    "本视频",
    "让我们",
    "接下来我们",
    "带你",
    "一文看懂",
    "深入浅出",
    "至关重要",
    "核心在于",
    "旨在",
    "助力",
    "赋能",
    "打造",
    "随着",
    "在此背景下",
    "的背景下",
    "不仅仅是",
    "更是一种",
    "既是",
    "我们先看",
    "以上就是",
    "最后看实测",
]
# Patterns, not literals.
PAT_BLACKLIST = [
    (re.compile(r"不仅.{0,12}而且"), "不仅…而且…"),
    (re.compile(r"首先.{0,40}其次.{0,40}最后"), "首先…其次…最后"),
    (re.compile(r"实现了.{0,6}的突破"), "实现了…的突破"),
]
FIRST_PERSON = [
    "我觉得",
    "我自己觉得",
    "我感觉",
    "在我看来",
    "我读下来",
    "我一开始",
    "我印象",
    "我没找到",
    "我的理解",
    "我自己",
    "我更关心",
]
OPEN_END = [
    "没说",
    "没解释",
    "没公开",
    "不知道",
    "没找到",
    "还不清楚",
    "对不上",
    "没提",
    "没写",
    "看不出",
    "没测",
    "没给",
    "没细说",
    "不确定",
]


def han(s):
    return len(HAN.findall(s))


def parse_script(path):
    """Return [(frame_label, narration_text)] from a SCRIPT.md."""
    text = pathlib.Path(path).read_text(encoding="utf-8")
    frames, label, buf = [], None, []
    for raw in text.splitlines():
        line = raw.rstrip()
        m = re.match(r"^#{1,4}\s*(.+)$", line)
        if m:
            if label is not None and buf:
                frames.append((label, " ".join(buf).strip()))
            label, buf = m.group(1).strip(), []
            continue
        s = line.strip()
        if not s or s.startswith("|") or s.startswith("```"):
            continue
        if re.match(r"^\*\*[^*]+:\*\*", s) or re.match(r"^-\s*\*\*", s):
            continue  # **Time:** / **Delivery:** metadata rows
        if s.startswith(">") or s.startswith("<"):
            continue
        s = re.sub(r"^[-*]\s+", "", s)
        if han(s) == 0:
            continue
        buf.append(s)
    if label is not None and buf:
        frames.append((label, " ".join(buf).strip()))
    return [(l, t) for l, t in frames if han(t) >= 4]


def triads(t):
    """Three list items of near-equal length with matching endings — a rhythm, not a fact."""
    hits = []
    for sent in re.split(r"[。！？\n]", t):
        parts = [
            p
            for p in re.split(r"[，、]", sent)
            if han(p) >= 3 and len(re.findall(r"[0-9]", p)) * 2 < len(p)
        ]
        for i in range(len(parts) - 2):
            a, b, c = (han(p) for p in parts[i : i + 3])
            if max(a, b, c) - min(a, b, c) <= 2 and min(a, b, c) >= 4:
                tail = [parts[i + j].strip()[-1] for j in range(3)]
                if len(set(tail)) <= 2:
                    hits.append("、".join(p.strip() for p in parts[i : i + 3])[:48])
    return hits


def bare(s):
    return re.sub(r"[0-9A-Za-z%．.，,、：:；;（）()\s]+", "", s)


def shape(s, n=14):
    return bare(s)[:n]


def tail(s, n=10):
    return bare(s)[-n:] if len(bare(s)) >= n else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script")
    ap.add_argument("--text")
    ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    fails, warns = [], []

    if a.text:
        frames = [("text", a.text)]
    elif a.script:
        frames = parse_script(a.script)
        if not frames:
            print("FAIL  no narration found — is this a SCRIPT.md?")
            return 1
    else:
        ap.error("give --script or --text")

    whole = "\n".join(t for _, t in frames)

    # 1. blacklist
    for w in BLACKLIST:
        n = whole.count(w)
        if n:
            fails.append(f"blacklist 「{w}」 ×{n}")
    for rx, name in PAT_BLACKLIST:
        n = len(rx.findall(whole))
        if n:
            fails.append(f"blacklist 「{name}」 ×{n}")

    # 2. 「X：Y」 openers
    colon = [t for _, t in frames if re.match(r"^.{1,8}[：:]", t)]
    if len(colon) > max(2, 0.15 * len(frames)):
        fails.append(f"「X：Y」 opener on {len(colon)}/{len(frames)} frames (allow ≤2)")
    elif colon:
        warns.append(
            f"「X：Y」 opener ×{len(colon)}: " + " / ".join(s[:16] for s in colon)
        )

    # 3. tidy triads
    for h in triads(whole):
        warns.append(f"tidy triad: {h}")

    # 4. cadence  (scripts only)
    if a.script and len(frames) >= 6:
        lens = sorted(han(t) for _, t in frames)
        short = sum(1 for n in lens if n < 30)
        if short < 0.25 * len(lens):
            fails.append(
                f"cadence: only {short}/{len(lens)} frames under 30 汉字 (need ≥{int(0.25*len(lens)+0.999)})"
            )
        if lens[-1] < 2.5 * max(lens[0], 1):
            fails.append(
                f"cadence: longest {lens[-1]} 汉字 vs shortest {lens[0]} — need ≥2.5×"
            )
        over = [(l, han(t)) for l, t in frames if han(t) > 60]
        for l, n in over:
            warns.append(f"frame over 60 汉字 ({n}): {l[:34]}")

    # 4b. the roadmap's own stock endings
    if a.script and len(frames) >= 4:
        road = " ".join(t for _, t in frames[1:4])
        for tic in [
            "一条条来",
            "一样一样说",
            "逐一来看",
            "一个一个来",
            "挨个说",
            "一个个看",
        ]:
            if tic in road:
                warns.append(
                    f"roadmap tic 「{tic}」 — two of the 2026-12-16 films ended the roadmap this way"
                )

    # 5 & 6. a person is talking, and something stays open
    if a.script:
        if not any(w in whole for w in FIRST_PERSON):
            fails.append(
                "no first person anywhere — nobody is talking (voice.md habit 2)"
            )
        if not any(w in whole for w in OPEN_END):
            fails.append(
                "nothing left unresolved — no 没说/对不上/不知道 beat (voice.md habit 3)"
            )
        em = whole.count("——")
        if em > 2:
            warns.append(f"「——」 ×{em} (allow ≤2)")

    # 7. cross-film convergence
    if a.script and a.compare:
        mine = [t for _, t in frames]
        spots = {"opener": mine[0], "roadmap": " ".join(mine[1:4]), "closer": mine[-1]}
        others = []
        for pat in a.compare:
            for f in glob.glob(pat):
                if pathlib.Path(f).resolve() == pathlib.Path(a.script).resolve():
                    continue
                try:
                    o = parse_script(f)
                except Exception:
                    continue
                if o:
                    others.append((f, [t for _, t in o]))
        for name, s in spots.items():
            for f, o in others:
                pool = {"opener": o[:1], "roadmap": o[1:4], "closer": o[-1:]}[name]
                for prev in pool:
                    sh, tl = shape(s), tail(s)
                    if len(sh) >= 6 and sh in bare(prev):
                        fails.append(
                            f"{name} opens like {pathlib.Path(f).parent.name}: 「{sh}」"
                        )
                        break
                    if len(tl) >= 5 and tl in bare(prev):
                        fails.append(
                            f"{name} ends like {pathlib.Path(f).parent.name}: 「{tl}」"
                        )
                        break

    for f in fails:
        print("FAIL  " + f)
    for w in warns:
        print("warn  " + w)
    if not fails and not warns:
        print("ok    nothing mechanical found — now read it against voice.md by hand")
    elif not fails:
        print(
            f"ok    no FAILs ({len(warns)} warn) — now read it against voice.md by hand"
        )
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

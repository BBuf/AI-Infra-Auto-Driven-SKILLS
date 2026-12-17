# Voice (how the narration, the captions and the posts have to sound)

`house-style.md` says what must be true of a film. This file says who is talking. Without it the narration
falls back to encyclopedia prose, which is the thing the user keeps rejecting: 「AI 味很重」 (tiny GEMM video,
2026-11-03), and again across three films at once on 2026-12-16 and 2026-12-17.

The reference for the voice is the user's own published writing — their 知乎 answers. Study a couple before
writing a script. Everything below is taken from those answers, not invented here.

## Who is talking

One engineer who read the PR (or the article) and is telling a colleague what is in it. Not a channel, not a
course, not a narrator. That one premise decides most of the rules below: a person has opinions, admits what
they could not work out, and stops talking when they are done instead of summarizing.

**The "I" is bounded by what actually happened.** 我读下来 / 我一开始以为 / 我没找到 are always available, because
the film really was made by reading the source. 我实测 / 我跑了一遍 / 我线上遇到过 are claims about the world: write
them only if the user actually did it, and never to make a line sound warmer.

## Seven habits, from the user's own answers

1. **Open with a take, not with an agenda.** 「这个其实已经不算新闻了」/「先说下我自己的体感吧」/「只从大模型推理框架这块
   说一下看到的情况吧」/「OpenAI 这个表态我觉得不算特别突然」. Never 「本期我们来讲…」「下面分三部分」「让我们一起看看」.
   An opening that describes the video instead of the subject is the single clearest AI tell.

2. **Say what you think, marked as yours.** 我觉得 / 我自己觉得 / 我感觉 / 我印象挺深的 / 在我看来, a handful of times
   in a film, not every frame. 「我自己觉得她那个衡量标准比各种 bench 都实在」. An opinion carries a reason or it is
   just filler.

3. **Leave the loose ends loose.** 「同一个 KernelGen 在 system card 里 6.3 写的是 90.04%，和博客对不上，官方也没解释。」
   「现在最想知道的是内部模型和放出来的 6.3 之间到底差多少。」 Every PR has something it does not answer — the shape the
   benchmark used, why the old path was written that way, whether it holds on another card. **Say so.** A film in
   which everything resolves neatly is a film nobody believes. At least one such beat per video; take it from
   `capture/understanding.md`'s open questions, not from imagination.

4. **Name a term, don't gloss it.** The user cut a two-clause explanation of reward hacking and left
   「Agent 在测性能的时候也很容易发生 Reward Hacking。」 The audience is developers. Glossing what they know reads as a
   script written for a general feed.

5. **Asides, not bonding.** 「做 infra 的对这个应该挺熟悉，Agent 遇到环境问题会自己绕过去，绕完不一定告诉你。」 survives
   because it adds a fact. 「这块被坑过的应该都能体会到」 was cut because its only job was to agree with the viewer.
   An aside that carries information stays; a bid for sympathy goes.

6. **End flat.** The user's answers stop on a joke, a shrug or an open question — never on a slogan:
   「然后就是 review，根本就不会有 review 这回事了，放心吧。」/「其他方向的程序员不太了解，就不多说了。」/「至于谁更接近，…
   得等下一代模型的研发周期真的短下来才知道。」 No 「总而言之」, no 「这正是…的意义所在」, no takeaway that repeats the film.

7. **Precision beats rhythm.** When the user rewrote a line of mine, the tidy triad
   「所有 shape 数值都对、CUDA Graph 能 replay、几代卡都能跑」 became the lumpier and more exact
   「真实 shape 和 tensor 下结果的数值都正确、CUDA Graph 兼容、端到端真的有加速」. Three items with matching endings are
   a rhythm the writer chose, not a fact the source gave. Break the parallel; let the list be uneven.

## The bar, in one before/after

This is the user editing a draft of mine into their published answer. Read it before every script.

| mine | theirs |
|---|---|
| …已经是很日常的事情，FlashInfer 里面就有一个现成的例子。 | …已经是很日常的事情，比如 |
| 现在 FlashInfer 合进去的 PR 大部分都是 Agent 生成的 kernel，人主要在做 review。 | …大部分都是 Agent 生成的 kernel，快没人类了似乎。 |
| Agent 在测性能的时候也很容易钻空子，比如计时的方式不对数字就会很好看，这块被坑过的应该都能体会到。 | Agent 在测性能的时候也很容易发生 Reward Hacking。 |
| 然后就是 review，一个 PR 几万行，人确实已经 review 不过来了。 | 然后就是 review，根本就不会有 review 这回事了，放心吧。 |

Four edits, four of the habits: the announcement goes, the tidy summary becomes a joke, the gloss and the
empathy bid go, the reasoned conclusion becomes a flat one.

## Never write these

Scan the finished script for them; `ai_voice_lint.py` flags most.

- 值得注意的是 / 需要指出的是 / 不难看出 / 可以说 / 众所周知 / 显而易见
- 总的来说 / 综上所述 / 总而言之 / 由此可见 / 归根结底
- 本期 / 本视频 / 我们来看 / 让我们 / 接下来我们 / 下面分…部分 / 带你 / 一文看懂 / 深入浅出
- 不仅…而且… / 这不仅仅是…更是… / 既…又…
- 至关重要 / 核心在于 / 本质上 / 旨在 / 助力 / 赋能 / 打造 / 实现了…的突破
- 随着…的发展 / 在…的背景下
- 首先…其次…最后 as the shape of a paragraph (a real ordered list on screen is fine)
- 「X：Y」 as a line opener more than once or twice in a film (先看数字：/ 关键在这段循环：) — the tiny GEMM script
  opened almost every line that way and the user flagged the whole film
- An em dash where a full stop works. 「——」 at most once or twice in a film.

## Cadence

Uniform frames are as much of a tell as uniform words. The ≲ 60 汉字 ceiling in `house-style.md` is a ceiling,
not a target; a film whose every frame lands at 55 汉字 beats like a metronome.

- Across a film, **at least a quarter of the frames come in under 30 汉字**, and the longest frame is at least
  2.5× the shortest. A one-clause frame (「这块 PR 里没说。」) is a legitimate frame.
- Inside a frame, mix a short sentence with a longer one. The user's paragraphs run 40–150 字 with no pattern.
- Spoken forms, as before: 「…的时候」 rather than 「…时」 after a number; 跟 / 也就 / 这样一来 / 毕竟 / 反正 / 当然.

## Captions, title, 简介, 小红书

The voice is not only the narration.

- **English caption line.** Same register, translated: plain verbs, contractions where natural, no
  *significantly*, *crucial*, *leverage*, *delve*, *it is worth noting*. If the Chinese line shrugs, the English
  line shrugs.
- **Title.** The fact goes in the title. A title that asks a question the title does not answer
  (「…为什么反而更快？」) reads as a thumbnail written by a model; the user has rejected that shape in writing too.
  State it: 「B300 上少给 MegaMoE 8 个 SM，反而快 27%」. Rules on hooks, model names and variety stay in
  `publishing.md` §Title and description.
- **简介 and 小红书 body.** First sentence is the hook in the user's own words — never 「本期讲解 PR #N」. Then the
  story in its own shape. The same open question the film admits belongs here too, in one clause.
- **The comment you leave under your own video**, when there is one, is the same person talking, short, no
  marketing.

## The gate

A script is not finished until it has been read against this file on purpose — see SKILL.md Step 3.5. The lint
is a net for the mechanical tells; the habits above are the part that needs a human read.

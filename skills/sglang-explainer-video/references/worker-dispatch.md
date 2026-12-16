# Frame-worker dispatch context

Paste this into every worker prompt (Agent tool, background), after the line
`ROLE FILE: $P/.hyperframes/frame-packets/_role.md` and an instruction to read the role first.
Fill the `<…>` slots. At most five workers; balance packets by count and size; keep frames that
share a stage (same diagram before/after, two code frames) on the same worker.

```text
## Dispatch context

- PROJECT_DIR: <absolute $P>
- Assigned packets (build in order; one output each at compositions/frames/<frame_id>.html):
  1. .hyperframes/frame-packets/<id>.md
  …
- <PR video | ARTICLE video>. <Article only: frames <ids> use the author's real figures
  assets/article/figN.png — allowed: <img> inside a hairline card, object-fit: contain, never cropped or filtered.>
- <Code frames: the <code-*> block is installed at compositions/<block>.html; fill it from the packet's
  ### Source excerpt and fit its timing to the Scene window (you may inline an adapted copy).>
- <Worker holding the LAST frame only: frame <id> is the video's last frame. Paste the SGLang ending block from
  <PROJECT_DIR>/assets/brand/follow-strip.html (apply_brand.py put the theme's variant there): its CSS goes into
  your <style>, its two <div>s inside #root.
  - #fs-links (y 652–768) is this video's links card. Replace its two example URLs with the 源码 and
    Cookbook / 文档 links named in the packet's Scene text, and set the second label to match. Change nothing else.
  - #fs-follow (y 792–872) is the fixed follow strip. Never edit its text or URLs.
  Keep that frame's own content above y≈630. The strip is on from the start of the frame; reveal the links card by
  the start of the last clause; keep both to the end. Never narrate either.>
- Read only: the role file, your packets, frame.md (<theme line, see below>) and the assets named above (the
  last-frame worker also reads follow-strip.html). Never open STORYBOARD.md, SCRIPT.md, capture/*, or other
  workers' frames.
  <kimi-dark only: THEME OVERRIDE for the role file — _role.md was written for the code-editorial preset; wherever
  it says cream ground, coral marker, navy Code Surface, EB Garamond, Inter or hairline-ink on cream, read it as the
  kimi-dark equivalent from frame.md. frame.md + this dispatch win over _role.md on every visual point.>
- HARD RULES (each one broke an earlier run):
  1. Frame contract: the FIRST element inside <template> is the composition root
     <div id="root" data-composition-id="<frame_id>" data-start="0" data-duration="<packet duration>"
     data-width="1920" data-height="1080">, and EVERY <style> and <script> (including the gsap CDN load)
     lives INSIDE that root div.
  2. Chinese fonts: only the bundled faces —
     @font-face{font-family:"Noto Sans SC";font-weight:100 900;font-style:normal;font-display:block;src:url("assets/fonts/NotoSansSC-Subset.woff2") format("woff2");}
     @font-face{font-family:"Noto Serif SC";font-weight:200 900;font-style:normal;font-display:block;src:url("assets/fonts/NotoSerifSC-Subset.woff2") format("woff2");}
     plus the faces frame.md names (sglang-orange: EB Garamond / Inter / JetBrains Mono; kimi-dark: JetBrains Mono
     only). NEVER local(), PingFang, Songti, Hiragino or any system CJK font (乱码 in Studio). Stacks per theme —
     sglang-orange: display "EB Garamond","Noto Serif SC",serif; body "Inter","Noto Sans SC",sans-serif;
     kimi-dark: everything "Noto Sans SC",sans-serif (330 body / 450 headings / 300 big numbers);
     mono (both) "JetBrains Mono","Noto Sans SC",monospace. No negative letter-spacing on Chinese text.
  3. Every element id and class starts with a letter (prefix f<NN>-…), never a digit.
  4. Copy every on-screen string and number exactly from the packet; technical terms stay English.
     Never invent figures; never show PR status (OPEN / in review).
  5. Primary content stays above y≈896 (bottom ~17% = bilingual caption band).
  6. Timeline length = the packet's duration; reveal each element at the second its Scene line names.
  7. Kicker and title sit at fixed anchors for the whole film: <div id="f<NN>-kicker"> with
     position:absolute; left:96px; top:60px; line-height:36px, and <div id="f<NN>-title"> with
     position:absolute; left:96px; top:108px; line-height:80px; margin:0 (no wrapper div around them).
- Self-check before finishing (allowed; not the hyperframes CLI):
  source ~/.cache/sglang-explainer-video/env.sh && node $SEV_SKILL/scripts/check_frames.mjs <PROJECT_DIR>
  — your files must print OK.
- Do not run the hyperframes CLI; edit only your output files (and an installed block you were told to fill).
  Reply with one line per file: path + one-sentence summary.
```

Theme lines for the `frame.md (<theme line>)` slot (`.hyperframes/theme` records the project's theme):
- sglang-orange: `SGLang brand remix: cream #FBF6F1 ground, peach cards #F9E6DB / #F2CFBE, ink #1F1410, accent
  #D55816 at most once per frame, navy = warm near-black code surface`
- kimi-dark: `Kimi dark: ground #121212, panels #1B1B1B/#232323 with 1px rgba(255,255,255,.10) hairlines, text
  #EDEDED/#D6D6D6/white@62%/white@42%, Kimi blue #1A88FF at most once per frame (kicker dot excluded), diagram
  palette blue #345074 / green #4A6552 / slate #444864 / brick #6E403C / grey #38373D / rose #C4908F with the
  per-video meanings from the Video direction; code surface #161616 with a #1E1E1E title bar`

Append these lessons to every dispatch, after the template above. Each one cost a fix and a re-render in an
earlier film. The project's `dispatch.py` keeps the full list.

- sglang-orange text: #D55816 text on a peach tile #F9E6DB is 3.32:1 and fails `hf check` (4.5:1). Keep #D55816
  for lines, borders, brackets and fills; orange TEXT uses #B14912 (6.5:1 on the tile). Nine marker tags in
  the PR 50059 rework had to be recoloured after assembly.
- No whole-frame camera drift: never tween scale/x/y on a frame-wide wrapper (no slow push-in). Workers kept
  adding `fromTo('#fNN-cam', {scale:1}, {scale:1.01x})`; grep for `-cam` after a wave.
- On SVG elements, give `transformOrigin` on **both** sides of a `fromTo`. Set only on the "to" side, it trips
  GSAP's smoothOrigin and shifted an axis by 480px (24GB video).
- Real video clips: `<video class="clip" muted playsinline data-media-start="0" data-track-index="N">`. When the
  clip is shorter than the frame, chain copies back to back (each `data-duration` ≤ the clip length, the last one
  trimmed to the frame end). `data-start` inside a frame is frame-local; `hf lint`'s
  `nested_media_start_basis_ambiguous` warning on chained copies is expected.
- `check_frames.mjs` checks the ending block on the last available storyboard frame in document order. During a partial build, apply that finding to the final-frame worker once its composition exists.
- Excerpt line ranges come from the orchestrator. If a Scene line names a code line that is not in the packet's
  excerpt, the worker should report it, not paraphrase. The fix is upstream: correct the range in `frames.py`
  and regenerate the packet. In the 24GB video, a range was off by one and dropped the `copy_` line the narration
  was about.

- Missing glyphs: Noto Sans SC has no Unicode superscript/subscript characters (ᵀ ₁ ₂ ₗ ⁻ ⁰ ⁵–⁹ ⁺ ᵢ ⱼ), no ⋮ and
  no ✗. Workers must write super/subscripts as `<sup>`/`<sub>` (k<sup>T</sup>, e<sup>−80</sup>, β<sub>1</sub>) even
  where the packet writes the Unicode form, and draw ✓ ✗ ⋮ as inline SVG; ¹ ² ³ ⁴ are fine. `subset_fonts.py` now
  warns about any used character no bundled font covers (K3 video: caught after two waves; one caption had ᵀ).
- Minus and times signs stay in the surrounding font: Inter, JetBrains Mono and EB Garamond all carry − (U+2212)
  and × (U+00D7). Wrapping them in a "Noto Sans SC" span (the old advice) changes the line box and drops a negative
  number 3–4 px below its row (PR 28185 video: −0.05 / −20 / −127 sat low in tables and on a number line). Only
  glyphs the Latin faces lack (→ ≈ ≤ ⁄ ∝ ⊂) need the Noto span.
- Shared scratch folders collide: two workers in one wave both wrote `snap.mjs` / `harness.html` into the same
  `scratchpad/prev/` (PD security blog video). Tell each worker to keep preview helpers in its own subfolder
  (`scratchpad/<video>-wNN/`).
- Ligatures: JetBrains Mono turns `==` `!=` `->` `>=` into ligature glyphs. Every mono element (code, kickers,
  paths, commands) sets `font-variant-ligatures:none; font-feature-settings:"liga" 0,"calt" 0`.
- kimi-dark: tell workers the theme override for `_role.md` (template above); without it they follow the role
  file's cream/coral wording.
- Highlights and state labels follow the voice: when the narration leaves the accent (green/coral) code line,
  that highlight fades; a state label such as 「第 1 轮」 fades or switches when the picture moves to the next
  state. The first cut of the GPU 2-CTA video left the accent on a line the voice had left, and a stale round
  label contradicted the drawing.
- No inferred mechanism: a worker that cannot find a step in its packet leaves it out instead of drawing it "by
  analogy" (a worker added a staging buffer that no source stated). Ask workers to list every block they added
  in their reply, and check each one against the research notes.
- Kickers drift across waves (font, letter-spacing, bold vs. thin circled numbers). After the last wave, crop the
  kicker band from every frame of the render into one montage and normalise the outliers. When you script it,
  take the kicker element by balanced tags, never "up to the next closing tag" (that rewrote a roadmap's large
  circled numbers once).

- Kicker and title POSITION drifts too, not just style (DSV4.1 + K3 sharing video, 2026-10-23): 20 dispatches
  produced 13 different anchors (left 80–120 px, title top 96–134 px), and every crossfade between batches
  showed the same kicker twice, offset. HARD RULE 7 above now pins the anchors in every dispatch. It recurred
  in the PR 37909 video (2026-10-24) because the dispatch was copied from an older project without the rule
  (12 dispatches → 6 anchors, left 80–120 px). To normalise after the fact, inject
  `<style data-norm="header">#fNN-kicker{left:96px !important;top:60px !important;line-height:36px !important}
  #fNN-title{left:96px !important;top:108px !important;line-height:80px !important;margin:0 !important}</style>`
  right after each frame's root `<div id="root" …>` (for a frame that wraps both in an absolute `#fNN-head`,
  pin the wrapper instead and give the title `margin-top:12px`). The override wins over every worker style.
- SVG line draw-ons: `pathLength="1000"` and tween `strokeDashoffset` 1000 → 0. GSAP rounds px values, so a
  1 → 0 dashoffset tween jumps instead of drawing.
- `scaleX`/`scaleY` reveals of chips and bars: set `transformOrigin` in the CSS **and** in the frame's start
  `tl.set`. When it fell back to centre, a row of 1/8-width chips rendered ~84 px right of its slots and the
  last chip sat outside its card.
- `hf lint` `gsap_repeated_fromto_without_baseline` is a real bug, not noise: the last-authored `fromTo` "from"
  values become the resting state on seek, which left gather pieces floating outside their cards in the
  render. Fix with one `tl.set` baseline at 0 and `tl.to` steps only.
- `hf lint` `gsap_timeline_set_initial_hide` is also real: a zero-duration `tl.set(...)` at position 0 of a
  PAUSED timeline does not render while the playhead sits exactly at 0, so the frame's first instant shows the
  un-hidden state — visible in the render as a flash of the finished frame during the cross-fade in. Put initial
  states in `gsap.set(...)` (immediate, outside the timeline) or in the CSS; keep `tl.set` for later positions.
  Put this in the dispatch text: in the Jalapeño video (2026-12-16) 22 of 24 frames came back with it, and the
  fix across all of them was mechanical (every `tl.set` before the first `tl.to` → `gsap.set`).
  A worker measured it with real GSAP 3.12.5 in headless Chrome the same day: on a freshly built paused timeline
  `seek(0)` is a no-op, so the frame rendered at exactly t=0 shows its finished state
  (`afterCreate=1 | seek0=1 | seek0.001=0`). `tl.set(..., {..., immediateRender: true})` fixes it too
  (`seek0=0`), so the older rule above — "one `tl.set` baseline at 0" — must carry `immediateRender: true`.
  A cover built with `fromTo` is unaffected: `fromTo` immediate-renders by default.
- Animated counters and the data they count must follow the mechanism's order (data lands, then the counter
  climbs, then the read). A barrier frame that ran the counter to 8 before the buffers filled read as the
  opposite of the kernel.
- Check every code line a Scene line names against the excerpt range **before** dispatch: three Scene lines in
  one film asked to highlight lines that sat just outside the excerpt (`LaunchKernel(…)`, a test's int64 lines,
  a call's argument lines). Workers rightly refused to invent them, so the fix cost a hand edit per frame.
- Five parallel workers × ≤5 packets ran fine on this Mac (≈12–17 min per dispatch, 97 frames in ≈80 min).
  QA scaled the same way: four read-only QA agents, each pulling full-resolution end-state and mid-frame stills
  for ~24 frames with ffmpeg, found 14 minor issues in ≈8 min, including the two above that lint missed.

- Every frame carries the kicker and title, even when its Scene lines never mention them (Claude Code review video,
  2026-10-28). One worker read the Scene lines literally and left both off four frames. Put the rule in every
  dispatch: kicker text is the section in the packet's narrativeRole, the title is the packet's `## Frame N —` text,
  and all other content sits below y≈200.
- A diagram that continues across consecutive frames goes to ONE worker. Example: a table whose first row fills in
  frame 30 and whose other rows fill in frame 31. The same video split them, and the second worker invented its own
  header and geometry, so the crossfade jumped. If they must be split, let the second worker read the first frame
  and match it pixel for pixel.
- An element that recurs across sections needs an exact CSS spec in the Video direction, not a description. In the
  same video the 「N / 7」 gate badge came back at 22, 26, 34 and 48 px from four workers. Give box size, font, weight,
  size, border and position.
- Scene-line coordinates for boxes on a real figure are estimates. Tell workers to measure the figure and trust the
  pixels. One worker found that my "Daily eval run" box pointed at the wrong node and corrected it.

Retry (once per frame): SendMessage to the same worker with the exact validator/lint finding and the
check command; ask it to change only what the finding names.
- Size a real image to the card's INNER width (Humanize 2 video, 2026-10-29): three frames gave a 12 px-padded card
  the image's full width under `box-sizing:border-box`, so each figure stuck out of its card by ~13 px. Tell workers:
  img width = card width − 2 × padding − 2 × border; or widen the card. Crop web-figure footnotes such as "Hover, tap
  or use the arrow keys…" off the PNG before handing it to workers (crop the bottom only, so pointer-box coordinates
  measured from the top stay valid).
- A terminal / code body with a fixed `height` and `overflow:hidden` clips its last line (same video: the key line of a
  three-line prompt was cut for the whole frame). Size bodies from the line count, or leave the height auto.
- Never `pkill -f <generic script name>` in a worker: two workers named their preview script `shot.mjs` and one killed
  the other's run. Stop only the PIDs you started.
  The user's own tools run on the same Mac: on 2026-11-18 a worker cleaning up its previews killed a
  `chrome-headless-shell` that belonged to the user's own node studio. Never kill a browser, node or any process by
  name or pattern (chrome, chrome-headless-shell, node, preview); note the PID your launcher prints and kill only that.
- Don't put the same sentence in the title slot and again right under it: when a frame's Scene shows a tagline that
  equals the frame title, let the title carry it.
- A code-panel title bar laid out with `display:flex` drops the space between `·` and a function-name `<span>`
  (PR 43570 + 47387 video, 2026-11-01: 「gdn_backend.py ·_init_prefill_conv_block_table」). Write `·&nbsp;<span>`.
- Step counters must stay true at every step. A Scene line asked for 「128 × 1009」 →「129,152」→「≈ 310 万」 after
  「128 × 1009 × 24 =」, so the screen showed a false equation for 1.2 s. Give only values of the whole expression
  (「3,099,648」→「≈ 310 万」), or jump straight to the result.
- No bundled face has ⌈ ⌉ (or ⋮): write a ceiling as 「8065 ÷ 8，向上取整 = 1009」 in Scene lines, never ⌈…⌉.
- Hook frames put their number cards on screen at t≈0.3 s (PR 47683 video, 2026-11-02): the Scene line revealed the
  batch = 16 card at the voice cue (5 s in), so QA saw a title and a thin chip over an empty canvas for 5 s. Write hook
  Scene 1 as 「t=0.2 s 两张数字卡的外框和卡头出现」 and switch only the numbers at their cues.
- A highlight box behind code text with `z-index:-1` needs a stacking context on its parent (`isolation:isolate`, or
  `position:relative; z-index:0`), else it paints under the panel background (hf lint `negative_z_index`).
- A bit string (`hits = 0b00100100`) reads high bit on the left; when the same bits are drawn as cells, draw j = 7 … 0
  left to right, or the cleared bit shows on the mirrored cell (PR 47641 video: `hits &= hits - 1` hatched the 3rd cell
  from the left while the string cleared the 6th character).
- Give every worker one code-panel title-bar style (path in cream, function name teal #5DB8A6, no window dots); five
  workers produced three styles in one film and QA flagged each switch.
- Long films: write each worker's dispatch to `work/dispatch/<id>.txt` and give the Agent a two-line prompt pointing at
  that file. Three ~11 min films (127 frames, 26 dispatches) kept the orchestrator's context small this way.

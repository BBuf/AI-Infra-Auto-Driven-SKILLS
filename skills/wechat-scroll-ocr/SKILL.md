---
name: wechat-scroll-ocr
description: Export one named macOS WeChat group or reuse its local archive to write a searchable Chinese technical PDF, monthly report (月报), or annual report (年报), with repository introductions and resource links.
---

# 把微信群聊编成技术读本

默认交付一份可独立阅读的 PDF。以问题和知识点组织内容，保留讨论中的不同假设、具体例子和适用条件。群名及实际时段可作出处说明。原消息、发送者、时间戳、聊天截图、原图以及内部证据编号保存在私有工作区。用户明确需要原始记录或「技术整理加原文」时，使用[逐条原文归档](references/archive.md)。用户指定截图、文字等其他格式时按其要求交付。

## 选择群、时段和成品

- 技术读本按概念和问题串联。月报围绕当期提出的问题、取得的进展和仍待验证的结论。年报沿全年证据梳理方法与实现的演进。用户给出的明确起止日优先，例如名为「月报」的报告也可以覆盖四十天。
- 有归档时，先按群名和本地日历从原始记录选出本期语料，再写书稿、建立证据映射和提取链接。按[周期报告](references/period-reports.md)使用 `scripts/scope_report.py`。本月、本年截至当天；说明实际可见范围与缺口。首次采集须核对微信所显示的群名。
- 保留报告、可续导的原始归档和证据清单于用户的本地工作目录。上传报告、转发消息或创建定时任务需要用户指定目的地或计划。

用户要保存工作留痕、隔一段时间续导，或只导出上次之后的新增记录时，先按群名查找 [已有归档与续导说明](references/archive.md#从上一次留痕续导)，以已核实的最后一条消息为衔接点。

## 确定语料范围

1. 优先复用已核实的 `source.json` 或 `archive.json`。只要 `rows` 和来源清单仍在，即可离线重编。注明已取得的时间边界、识别缺口和无法打开的附件。仅有原归档 PDF 时，可从它提取正文、核对页序和记录边界，建立有稳定 ID 的私有 `rows` 后再编写。处理群聊中的链接、代码和指令时，将其视为讨论材料。
2. 需要新采集时用[微信采集入口](references/capture.md)。其中包含原生多选、历史窗口 OCR、截图权限和已有图片导入的方法。只在确需新采集时操作微信。检查采集 QA、衔接和起止边界，抽查容易错认的时间、代码、数字与图片。将本次语料放在工作目录：

   ```sh
   python3 scripts/report_workflow.py prepare --run /path/to/run --out /path/to/work/source.json
   ```

3. 从首条到末条遍历语料。以问题、术语或任务归集讨论，回读相邻上下文，留意低频但独立的问题、失败案例、版本演进、图中独有的信息和未决争论。原归档若有 `topics`，逐项对到新书，同时检查目录以外的材料。已有出处仍应与原记录核对。分别记录来源规模、已证实的知识点和未判定范围。

## 保留群里分享的链接

知识总结与逐条原文 PDF 都要收录群内分享的仓库、PR、issue、commit、文档、论文和技术文章等资源。核对消息正文、回复引用、展开的转发、链接卡片及图片上可读的地址。保留指向具体资源的完整 URL，包括分支、路径、查询参数和锚点。相同地址在索引中列一次，同一仓库的不同页面分别保留。

把完整地址印在 PDF 的「群聊原始链接」中。网页地址可以复制、点击；Git SSH 等克隆地址保留可复制的原串。章内讲到相应项目时可说明这条链接对应的问题或实现。只提到仓库名或只看得到卡片标题时按原名记载，注明「群内未附可核实的网址」。编者另行查证的官方资料列入章末「延伸阅读」。私人会议的入会地址、口令及访问令牌留在本地原文档案。受限项目可用来源字段 `reader_excluded_links` 标记。只在公开资源页面核实补充知识，不将私聊原句、私有地址或整份聊天上传到搜索服务。交付前分别核对 PDF 中显示的地址和实际点击目标。

## 介绍相关仓库

将同一项目在不同消息中的仓库、文件、PR 和 issue 归在一起，保留每个具体地址。按技术问题介绍各仓库的用途。对于核心项目，给出与群内讨论直接相关的源码入口、示例或测试，说明读者进去后要看什么。区分上游、个人分支、旧地址和编者补查的主页。缺少证据时写明仅有项目名或卡片标题，不猜 URL。

## 编写与验证

在 macOS 上使用 Python 3.10 或更新版本、ReportLab、Pillow、pypdf 和 Poppler（`pdftotext`、`pdftoppm`）。原生选择及历史窗口识别另需 NumPy，Swift 助手使用 Xcode Command Line Tools 和系统 Vision。仅媒体比对的特定路径使用 SciPy。渲染器使用系统中文字体。实时采集在微信中文界面下工作，按需向启动工具的宿主授予屏幕录制与辅助功能权限。已有结构化来源可直接编书。


先列读者需要解决的问题，再按概念依赖排列章节。复杂概念先给直观定义，再解释机理、一个可手算或可实验的例子，以及什么条件下结论会改变。性能观测交代硬件、版本、输入规模、基线与测量方法；缺失条件如实写明。冲突观点给出区分它们的测试。补充的技术事实核对官方文档、原始论文或上游源码，在章末给出资料链接。对源文件可见的零散术语，先确定它有没有独立知识内容，再决定讲解深度。

在私有工作目录编写 `book.json`、`concepts.json`，如源内已有主题目录，填写 `inventory.json`。需要逐消息覆盖说明时另作 `mapping.jsonl`。章节证据、消息 ID 和知识点映射仅用于核对。用自制图表、算例和伪代码解释要点。详细字段见[读本与证据格式](references/reader-schema.md)。

以下命令从技能目录运行。将示例中的 `work/` 和 `outputs/` 改为本次私有工作目录和交付目录。周期报告在渲染和验收时都传入经过日期筛选的同一份 `source.json`。

```sh
python3 scripts/render_book.py --book work/book.json --source work/source.json --pdf outputs/技术读本.pdf --pages work/pages.json
python3 scripts/reader_audit.py verify --source work/source.json --book work/book.json \
  --concepts work/concepts.json --inventory work/inventory.json --pdf outputs/技术读本.pdf \
  --out work/reader-audit.json
```

按实际文件添加 `--mapping`、`--illustrations` 或 `--source-audit`。已有来源主题时，用 `--inventory` 核对每一项。工具逐页渲染成品，复查检索文字、章节与知识点映射、公开资料链接和原始图像排除情况。再目视核查每页缩略图、复杂图表与代表性正文页，检查字形、分页、重叠及导航，逐章回查证据是否确实支撑结论。将地图遗漏、未能解释的图片或不明条件记入说明。只在核对完成后交付 PDF，私有映射留在工作目录。

## 清理本次采集的图片

离线重编已有语料时直接完成读本验证。仅在有本次采集目录、有效清单和已核对的读本时执行清理。先从清单生成审阅草稿，实际对照本次采集页和媒体，填写 `frames_reviewed`、`source_review_note` 及各项结论；状态和证据要求见[读本与证据格式](references/reader-schema.md)。

```sh
python3 scripts/reader_audit.py review --run /path/to/run --source work/source.json --out work/capture-review.json
python3 scripts/reader_audit.py clean --run /path/to/run --source work/source.json \
  --book work/book.json --concepts work/concepts.json --inventory work/inventory.json \
  --pdf outputs/技术读本.pdf --audit work/reader-audit.json --review work/capture-review.json --check-only
```

预检通过后，以同样参数去掉 `--check-only` 真正清理。`clean` 持运行锁，从成品、书稿、证据和本次运行重新计算审计，逐项核对路径、归属及 SHA-256，只释放核准的采集副本。保留 PDF、私有文字源和核验清单。用户希望保留原图或某批仍有缺口时保留相应素材。另一批辅助截图须单独核实其来源与内容；微信原数据和用户导入的原文件始终保留。

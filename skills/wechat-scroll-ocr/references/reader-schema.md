# 阅读版私有输入

`source.json` 至少包含 `rows`。每条有唯一字符串 `id` 与 `text`，可有 `date`、`time`、`sender` 和 `images`。`report_workflow.py prepare` 会写入本次采集来源绑定，可据此解封对应的临时图片。手工或旧版源可阅读、编书及核验；无完整运行绑定时保留采集文件。

图片、卡片或转发里能逐字符核实的额外网址可在来源顶层的 `verified_chat_links` 中补录，格式为完整 URL 字符串数组。将截图或卡片与上下文的核对依据留在私有工作区。省略号截断的地址保留可见标题及缺失说明。渲染和核验用同一份含补录的来源。

若已知某项资源受限，在私有来源的 `reader_excluded_links` 字符串数组中列入完整 URL 或 Git 克隆地址。例如，使用公开托管域名的私有仓库也可以这样标记。

已核实的文字粘连或 OCR 网址边界可保存在来源的 `verified_url_boundaries` 数组，绑定 `id`、`fingerprint`、解析到的 `extracted` 和核对依据 `evidence`，记录 `target` 或 `targets`。原文与系统补上的 URL scheme 不同时可用 `literal` 标示可见原串。按月或年选材时只沿用该期消息可复核的修正。

## 书稿

`book.json` 含 `title`、`subtitle`、`period` 与 `chapters`。`period` 写实际时间范围。默认封面只显示「技术专题」。用户明确要求署群名时才同时提供 `group` 和 `show_group: true`。标题、页眉、作者和其他字段需自行去标识。每章含 `id`、`title`、`lead`、`blocks`、`evidence`；`evidence` 是可追溯的原消息 ID。可带 `question`（目录导读）、`covers`（私有术语）、`sources`（`title` 与公共 `url`）。章末 `sources` 用于编者的延伸阅读。渲染时通过 `--source` 传入完整聊天来源，生成可单独查阅的资料索引。先筛掉不宜公开的地址，再清理已知追踪参数。手写在正文中的链接须先清理。共享来源与章末补查资料需区分。

正文块支持 `{"type":"p","text":"…"}`、`h2`、`code`、`{"type":"box","title":"…","text":"…"}` 和 `{"type":"table","headers":["情形","后果"],"rows":[["…","…"]]}`。表格的列数要一致。每块可附自制的向量时间轴 `timeline`，其字段为 `title`、`unit`、`end`、`ticks`、`lanes`。每条泳道含 `name` 和若干 `segments`，每段含 `start`、`end`、`label`。正文中新制图的标签、数据和单位应逐项核对。封面可用 `cover_lines`、`cover_note`、`cover_stages`，`provenance` 可说明材料范围。分编可用 `parts:[{title,chapters:[章节 ID]}]`，问题索引用 `index:[{terms,chapters:[章节 ID]}]`。

## 提供问题入口和教学案例

长读本在书稿顶层加入以下可选数组。每个非空数组会单独起页。若短月报只有一两条导读，放进 `question`、章内 `box` 和章末 `sources`，让读者少翻几页。导读自动分页，条目里的 `chapters` 是按阅读顺序排列的已有章节 ID，每项一到八个且不重复。章节 ID 避开 `cover` 和以 `contents` 或 `guide-` 开头的内部名称。项目标题跳转至公开入口，页码跳回相应章节。只有项目名时省略 `url`，说明哪些信息无法核实。

```json
{
  "routes": [{"title":"复查坐标计算","text":"从一个二维坐标开始，检查它指向的元素。","chapters":["layout"]}],
  "glossary": [{"title":"步长","text":"沿某一维走一步时线性偏移的变化量。这里以元素计。","chapters":["layout"]}],
  "projects": [{"title":"教学数组库","text":"从索引测试入手，比较连续数组和转置视图的偏移。","url":"https://example.org/arrays/tests","chapters":["layout"]}]
}
```

在章节的 `blocks` 中可加入如下案例。案例标题可作知识点的 `heading`。用 `problem` 交代输入和待判断的问题，`reasoning` 逐步推导，`check` 提供可观察的判据或反例。`example` 可选，接受 `p`、`code`、`steps`、`table`、`flow` 和 `replay` 块。`steps` 也可独立使用，绘制二至五个顺序节点，用图注解释箭头与成立条件。并行重叠用时间轴表示。代码按原行与缩进排版，制表符按四列展开，超宽时请按语法主动分行。

```json
{
  "type":"case",
  "title":"按步长检查一次访问",
  "problem":"两行三列，按行连续。第二行第三列距首地址多少字节？",
  "example":[
    {"type":"steps","title":"从坐标到地址","steps":["坐标 (1, 2)","偏移 5 项","偏移 20 字节"],"caption":"下标从零开始，每项四字节，行间无填充。"},
    {"type":"code","text":"offset = (1 * 3 + 2) * 4"}
  ],
  "reasoning":"先跨过首行的三项，再跳过两项，共五项。乘以每项四字节，得到二十字节。",
  "check":"若每行实际占四项，改用行步长四，结果变为二十四字节。"
}
```

## 按序回放

在正文或 `case.example` 里用 `replay` 为按序串行的教学例生成统计表和同尺度时间轴。各行独立，任务按给定顺序执行，即使后面的任务先就绪也不能插队。各行共用每段耗时 `durations`（正整数），每行的 `ready` 是对应各段的就绪时刻。`not_before` 为允许开始的最早时刻，默认 0。所有时刻从同一零点起算，使用同一单位的非负整数。可选 `ticks` 应严格递增，位于零和最迟结束时刻之间。输入来自教学假设时在正文说明，写出可复算的输入和单位。并行、抢占或可跳过任务的系统用普通 `timeline` 按实际依赖画图。

各方案使用简短且不同的名称。刻度优先标出影响结论的时刻，排版时检查有无重叠。下面是虚构的装订例子。三份材料在第 3、11、17 分钟备齐，装订各需 6、4、5 分钟。比较立即开始与等到第 7 分钟再开始。

```json
{
  "type":"replay", "title":"装订机何时空等", "unit":"分钟",
  "durations":[6,4,5], "ticks":[0,3,7,11,17,22],
  "scenarios":[
    {"name":"立即开始","ready":[3,11,17]},
    {"name":"延后开始","ready":[3,11,17],"not_before":7}
  ]
}
```

每段从就绪时刻和上一段结束时刻中取较晚者，首段则与允许开始的时刻比较。首段前的等待单列在「首次开始」，只有相邻两段之间的正间隔算空档。立即开始时第 9 至 11 分钟、第 15 至 17 分钟各等 2 分钟。第二行三段从第 7、13、17 分钟开始，全程连续。两行都在第 22 分钟完成。图中的编号对应任务顺序。核对正文时独立复算这些边界，渲染和审计共用数据转换，无法发现原始假设写错。

## 知识点与覆盖边界

`concepts.json` 是数组，每项形如 `{"id":"K01","title":"线程与地址的对应","refs":["M000120"],"heading":"从线程索引推导地址","chapter":"layout"}`。`heading` 填书内准确的章名、小标题、框题或章节 ID。`chapter` 用于去除同名标题的歧义。每章及每个知识点均需有真实证据。多个问题可共用证据。来源只提供问题、具体答案来自独立资料时在章内区分出处。

`inventory.json` 是旧来源 `topics` 到新知识点的清单，每项形如 `{"title":"来源中的完整标题","concepts":["K01"]}`。同名条目保留原次数。原归档的目录适合逐项追踪，扫描完整消息还能发现此前没有列入的讨论。有复合主题时逐项列出相关概念。

可选 `mapping.jsonl` 每条源消息一行。示例 `{"id":"M000120","disposition":"covered","concepts":["K01"]}`。`covered` 和 `supporting` 至少映射一个知识点。`nontechnical`、`unreadable`、`unclassified` 加入简短 `reason`。`unclassified` 表示未从这条消息单独提炼出新知识。未提供此表时，审计把逐条分类计数记为空。核验报告的计数说明证据和映射的范围；仍需逐项判断正文是否把问题讲对、讲全。

如使用独立图像渲染器插入新制位图，提供 `--illustrations` JSON 数组，每项含 `path`、`sha256`、`purpose`，路径相对于图像清单。脚本同时比对文件摘要、像素及原媒体清单。向量图和字形不需要位图登记。已有归档审计可通过 `--source-audit` 提供原图像像素摘要，尤其适用于历史图片已清理的情况。

## 新采集图片审阅

`review` 为 `--run` 已登记的图片及其绑定记录生成草稿。逐屏核对采集过程并在 `source_review_note` 写明覆盖和检查的依据，完成后将 `frames_reviewed` 置为 `true`。`media` 各行的 `path`、`sha256`、`source_records` 保持原值。确认技术图的内容在书中已有解释时填 `disposition:"explained"`，与文字重复时填 `duplicates-text`，两类都须列出有共同证据消息的 `concepts`。与技术内容无关的图片填 `nontechnical`。每项均需具体 `note`。仅原生记录已证实所有相关消息在区间之外时可用 `outside-scope`。保留未能辨认或尚无归属证据的媒体并继续核对。只有所有问题解决、输出 PDF 与审阅文件吻合时才可清理整次运行。

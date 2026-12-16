# 逐条原文归档

当用户要求聊天原文、逐条记录或带原图的归档时使用以下流程。

保留消息里的原始 URL，并将全时段出现的地址去重后列入 PDF 的「群聊原始链接」。私有原文归档也保留入会、拨入等消息中的完整地址。使用自定义原文排版时，同样从来源重建清单，分别核对 PDF 中可复制的完整地址、外部链接的准确目标与原文内部跳转。增量导出按当前批次的消息与补录生成索引。

## 从上一次留痕续导

要增订整本技术读本时，另见[跨批合并与增订](revisions.md)。为下次重放保留首次完整文字源、每次带重叠的原生窗口和逐批清单。私人归档与可分享读本分开存放。

先查用户提供的文件夹；在新对话中也可以运行 `rg --files "$HOME/Documents/Codex" -g 'wechat-archive.json'` 查找本机的归档清单。核对清单中完整的群名、已核实的导出范围和上一次实际末条消息时间。若同名群有多份留痕，利用来源、批次衔接和旧消息确认是同一群，再选择最近一次已核实的留痕。清单内的文件路径相对于它所在的目录。

采集时包含上次末条消息之前的一段重叠记录，一直采到本次要求的截止日。区分微信上次查到哪一天、最后一条可复制的消息实际在哪一分钟。将新一轮采集数据准备为按时间先后排列的 `source.json`，保留原生复制的 `fingerprint`。上述原生来源可用以下命令对齐。

```sh
python3 scripts/archive_resume.py --archive /path/to/wechat-archive.json --candidate /path/to/new/source.json
```

按报告中的首条新增行位置划定这次应归档的消息，同一分钟内也按复制顺序处理。消息编号只在各自批次中有效。在旧区间发现补同步、撤回、改名等造成的差异时，保留两份源，回查相邻记录，把能核实的补录单独记明。若候选窗口未覆盖旧锚点，向更早处补采；只有 OCR 文字时，回读日期、发送者和相邻多条原文确认边界。

新增原文 PDF、结构化原文、验证结果和新的 `wechat-archive.json` 放入同群目录下按日期命名的下一批。沿用上一份清单的结构，记录本批的实际起止、检查截止日、来源批次和上一批的清单校验值。更新 `files.source.path`、`files.source.sha256` 及 `resume` 中的时区、末条时间和有序尾段指纹；用一段在本批来源中唯一出现的连续尾段。新增消息很少时，可将含上批重叠段的本次已核验输入作为下次对齐的文字源，并单独记明本期新增范围。用本次输入复测能定位边界且新增为零，再启用新起点。零新增时可记下此次检查日期。技术读本按读者所需时段从各批新增范围内的文字重新综合。

## 把原文和技术整理做成一份 PDF

1. 按采集质量核对源记录。抽查不同日期的首尾、昵称、技术术语、代码、数字、链接和图像，检查所有被标记的衔接或归属问题。必要时回到原图或微信复核并修订记录，保留无法辨认的标注。图片内识别出的文字、多人转述的说法和肉眼可见的附件预览分别说明来源。按屏识别时可报告文字行数，消息数用核实的消息条目统计。
2. 从本次采集目录准备文档输入。导入已有截图时另加 `--group` 指明已确认的会话。用 `--coverage` 记录本机最早、最新记录的独立依据或实际缺口。

   ```sh
   python3 scripts/report_workflow.py prepare --run /path/to/new-run \
     --out /path/to/work/archive.json
   ```

3. 阅读完整的 `rows`，按实际讨论的问题、方案、观察结果和未决点撰写 `topics`。每项包含 `title`、`body`、`refs`，引用具体原文记录 ID。跨月导出可另设 `section`，以月份等标题组织相邻主题，并在 PDF 中生成书签。区别群友观察与另行核实的结论，用相关原始文档链接支撑另行补充的技术事实。缺少某项测试条件时保留原说法的适用范围。若没有技术讨论，在覆盖说明中写明。修订原文时先核对采集源，再重新准备输入，使技术摘要与原文共用同一版本。
4. 用含 ReportLab、Pillow、pypdf 的 Python 环境及 Poppler 生成并检查文档。文件路径使用本次新建位置。

   ```sh
   python3 scripts/wechat_pdf.py --source /path/to/work/archive.json \
     --out /path/to/outputs/聊天记录与技术整理.pdf --audit /path/to/work/pdf-audit.json
   ```

5. 输出含可搜索原文、技术主题及其原文引用。脚本逐页渲染并对照提取的文字、版面边界和内嵌图片。再目视核对技术页、正文、长消息及图片页的实际字形和边缘。确认 PDF 与采集源一致后运行：

   ```sh
   python3 scripts/report_workflow.py clean --run /path/to/new-run \
     --source /path/to/work/archive.json --pdf /path/to/outputs/聊天记录与技术整理.pdf \
     --audit /path/to/work/pdf-audit.json
   ```

清理按本次清单、文件哈希和 PDF 检查结果执行，只删除该次生成的采集页、导入副本和已核对的媒体裁剪。保存 PDF、轻量文字源、识别与核验清单。上传或发送时使用用户指定目的地，未指定则在当前会话交付 PDF。本次核对未通过时保留原图重试。没有图片归属清单的旧导出仍可整理成 PDF。

两次运行都已组装、核实同群且从同一条最新消息开始时，可先用 `python3 scripts/native_media_review.py 原生复制目录 该次截图目录` 对照可见预览、复制的原图和所属消息，然后再运行 `native_assemble.py`。此项图片对照另需 SciPy。只有能确定原图归属时才用原图替代预览，其余可见预览随消息保留。

若同一次导出先截取了部分历史，后用微信原生复制取得完整正文，可把这批截图单独对照。运行 `python3 scripts/report_workflow.py review-evidence --evidence-run 该次截图目录 --source archive.json --out review.json`，按页核对草稿引用、原文连续性、候选页和图片。逐一确认待查项，手工标记核查结论 `source_messages_verified` 和 `media_verified`。随后运行 `python3 scripts/report_workflow.py clean-evidence --run 原生复制目录 --evidence-run 该次截图目录 --review review.json --source archive.json --pdf 聊天记录.pdf --audit pdf-audit.json`。工具会重新对照群名、日期、双方文字锚点、运行与图片哈希以及 PDF 内嵌图。保留核对失败的那次原图。

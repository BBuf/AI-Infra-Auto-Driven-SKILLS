# 写作规范

## 共同

- **每个要点里要有一个具体的东西**：数字、做法、谁说的。没有的那条要点删掉。
- 要点 2–5 个。一条占满屏就太长了。
- 加粗只给**数字**和**关键结论**，一条里最多两处。满屏加粗等于没加粗。
- 不写「这标志着」「值得关注」「有望」「或将」这类话。
- 不写推测。作者说 might / could 的，译成「可能」「他认为」，不要写成定论。
- 数字一律回原帖核对，不用搜索摘要、不用转发版。两者打架以原帖为准。
- 链接写完整 URL，渲染时会自动去掉 `https://`。

## 中文版（给自己团队的那个群）

给自己人看，可以有判断，但判断要和事实分开。

- 标题一句话说清这条讲什么，不做标题党。
- 事实写完，如果有「这对我们意味着什么」，单独一个要点，用「我们这边」「值得试的是」开头。
- 口语一点没关系，但不要玩梗。
- 竞品相关的条目 `internal` 打 `true`。

好的例子：

> **北大 DAGroup：infra 优化能不能从单节点迁到千卡**
> · **kernel 级优化能干净迁移**，EP/PP 负载均衡这类宏观问题只有到规模上才出现
> · 离线标定算子和集合通信延迟之后，框架层能**纯 CPU 模拟**，计时误差 0.9–2.1%，130/130 rank 命中
> · 他们把这个类比成重正化群的粗粒化

不好的例子（没数字、在下判断、有套话）：

> **一篇很重要的 RSI 研究**
> · 这标志着 agent 做 infra 优化进入了新阶段
> · 方法很聪明，值得关注

## 英文版（给跨时区同事的那个群）

群里有不读中文的同事。**整张图不能出现一个汉字**，包括标点（`，。、「」？！：；（）` 都不行）。

- 事实和数字，中性口气。不写 "we"、"our"、不站队、不比较自家和别家谁强。
- 不写对某条新闻的态度，只写它说了什么、数字是多少、边界在哪。
- 作者的原话保持原话：says / claims / reports，不要升格成 shows / proves。
- 专有名词照原样：SGLang, DeepSeek-V4.1-Flash, Blackwell, tcgen05。

好的例子：

> **Transfer law for single-node to cluster-scale infra optimization**
> · Kernel-level work transfers cleanly; EP/PP load balancing only shows up at scale
> · After offline calibration of operator and collective latencies, the framework layer runs **CPU-only**, 0.9–2.1% timing error, 130/130 rank hits

渲染完**一定要 Read 那张 png 看一眼**，确认没有汉字漏进去。

# Roleplay-4B · v0.4.0

中文角色扮演与陪伴对话实验。公开训练语料、构建代码、训练脚本、评测与诊断。仅分发 LoRA 低秩增量。

**v0.4.0**　[实验结论](reports/v0.4.0/README.md) · [五版同题对比](reports/v0.4.0/comparison.md) · [下载与复现](ablation/RUN.md) · [发布附件](https://github.com/April-0715/roleplay-4b/releases/tag/v0.4.0)

**建议继续使用 [v0.3.0](https://github.com/April-0715/roleplay-4b/releases/tag/v0.3.0)。** 本轮同题匿名 AI 评分为 v0.3.0 44/72、v0.4.0-A 41/72、v0.4.0-B 42/72。两组均作为实验预发布。

两组使用同一份 [1,000 条训练数据](ablation/train.jsonl) 和[私聊提示](ablation/prompt.txt)。A 在原始底模上新建 LoRA，B 从 v0.3.0 的 LoRA 继续更新。两者各自独立使用。B 不需要在推理时加载 v0.3.0。

|版本|样本|发布步数|主要调整|
|---|---:|---:|---|
|[v0.1.0](versions/v0.1.0)|160|55|原创角色卡|
|[v0.2.0](versions/v0.2.0)|500|63|多轮日常与文学情境|
|[v0.3.0](versions/v0.3.0)|500|63|关系、经历与人格对照|
|[v0.4.0-A](versions/v0.4.0-A)|1000|90|新建 LoRA|
|[v0.4.0-B](versions/v0.4.0-B)|1000|90|继承 v0.3.0 LoRA|

**前三版历史结果**　[诊断与局限](diagnosis.md) · [三版同题对比](reports/三版对比.md) · [评测复现](evaluation.md)

以下历史结果使用另一套题，不能直接与 v0.4.0 的分数比较。第三版在当时的 36 道新题的匿名 AI 评阅中得 38/72，前两版为 33 和 34。第三版对经历更敏感，但情感陪伴仍不及初版。27 组候选对照显示训练步数增加没有带来持续收益。未作独立人工复评或跨参数规模测试。

## 本地运行

准备 Python 3.11、可用的 NVIDIA CUDA 环境和本地完整的 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) 目录。先安装与显卡匹配的 CUDA PyTorch，再安装其余依赖。实测 Windows、RTX 5070 Laptop 8 GiB、Python 3.11.5、torch 2.12.0.dev20260408+cu128，具体依赖见 requirements.txt。该环境使用预发布版 PyTorch，未验证其他平台。以下示例在仓库根目录运行，替换 YOUR_LOCAL_MODEL 为自己的路径。

```sh
python -m pip install -r requirements.txt
python workflow.py verify v0.4.0-A
python workflow.py plan v0.4.0-A --model YOUR_LOCAL_MODEL
python workflow.py train v0.4.0-A --model YOUR_LOCAL_MODEL
```

plan 仅打印命令。train 从本地底模训练，上例输出到 runs/v0.4.0-A，拒绝覆盖现有目录。v0.4.0 按 selection.json 选择验证损失最低的检查点。第二、三版使用输出目录顶层权重。初版使用第三段训练的 checkpoint-55，见下文。训练过程中的优化器、分词器和中间检查点仅留在本地。版本目录包含清单和 PEFT 配置，训练集路径由清单指定。

## 加载发布权重

只需在训练和下载成品两种路径中选择一种。v0.4.0 分 A 和 B 两份附件，任选一份。前三版各附一份。每份包含 252 对秩为 8 的 LoRA A/B 矩阵。配置已在对应版本目录，底模与分词器需单独提供。以下使用 GitHub CLI，也可直接从 [Releases](https://github.com/April-0715/roleplay-4b/releases) 手动下载到对应目录并命名为 adapter_model.safetensors。

```sh
gh release download v0.4.0 --repo April-0715/roleplay-4b --pattern adapter-v0.4.0-A.safetensors -O versions/v0.4.0-A/adapter_model.safetensors
python workflow.py verify v0.4.0-A --weights versions/v0.4.0-A/adapter_model.safetensors
python chat.py v0.4.0-A --model YOUR_LOCAL_MODEL --system "【角色卡】小风，话少，爱打趣。【与用户的关系】发小。" --text "周末想做点什么？"
```

verify 校验版本数据和配置摘要。指定 --weights 时还检查矩阵键名、秩、存储范围及 SHA256。chat.py 运行单轮贪心生成。多轮历史和长期记忆需由调用方提供。角色可能虚构经历或向不合适的对象透露角色背景，请勿将其当作隐私隔离机制。

## 训练流程与版本管理

每行 JSON 由 prompt 消息数组和单条 assistant 的 completion 数组组成。使用底模自带聊天模板，只对最终回复计算损失。训练配置为 NF4 双量化，BF16 计算，所有线性层 LoRA，r=8，alpha=16，dropout=0.05，最大长度 512。v0.4.0 单卡批量 4，累积 2，峰值学习率 1e-4，cosine，seed 42，独立验证 30 条，详见[对照计划](ablation/PLAN.md)。前三版单卡批量 1，累积 8，峰值学习率 2e-4，cosine，seed 42。24 条初版验证题用于过程监控。不同软件版本、硬件和浮点计算可能影响结果，未承诺重训权重逐字节相同。

初版 v0.1.0 是对历史实验的补记。原实验逐段从 1 epoch 延长到 2、3，随后也探索过第 4 轮。发布版本使用第 3 段的第 55 步（2.75 epoch），故复现脚本在第三段结束。训练用 160 条原创数据。最初探索的学习率、秩等其他试验不作为独立发布版本。data/legacy-test.jsonl 为已用过的 25 题。重做评测时应另设留出题。

后续版本新增 versions/vX.Y.Z 目录与清单，保留历史数据及标签。不得把同段对话的不同轮次拆到训练集和独立测试集。仓库按 Apache-2.0 授权，底模遵循其原许可，出处链接中的外部作品不由本仓库重新授权。


## 语料构建

v0.4.0 用 9 部作品重构 200 条现代私聊，另含日常 250、人格和关系 200、陪伴 150、认知边界 150、通用 50。646 条有对话历史。运行 `python ablation/build.py` 重建训练和验证数据。[书目与来源](ablation/SOURCES.md) · [逐条索引](ablation/index.jsonl)

v0.2.0 用 30 个文学情境重构 60 条原创起始样本与 90 条后续分支，其余为 250 条日常和 100 条专项。作品仅提供情境，未附原书正文。[来源与章节](versions/v0.2.0/sources.jsonl)按组编号关联。运行 `python versions/v0.2.0/build.py` 从整理好的文本重建数据与逐行索引。

v0.3.0 沿用 290 条，替换 210 条，保持三类规模。新增 105 段两轮对话，其中 112 条改变经历、78 条改变关系、20 条改变人格。运行 `python versions/v0.3.0/build.py`，从上版与新增情境重新生成数据。构建会写入对应版本目录，完成后用 verify 核对。训练和评测细节见 [复现说明](evaluation.md)。

## 离线检查

运行 `python -m unittest -v` 验证版本清单、诊断计数和末轮问题留出。标准库即可运行。放入发布附件后，会额外校验矩阵结构与摘要。

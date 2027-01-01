# Roleplay-4B · v0.2.0

第二版增加多轮历史、文学情境重构和记忆边界样本。回复明显缩短，需检查是否遗漏应有的关心和立场。

|版本|样本|发布步数|主要调整|
|---|---:|---:|---|
|[v0.1.0](versions/v0.1.0)|160|55|原创角色卡|
|[v0.2.0](versions/v0.2.0)|500|63|多轮日常与文学情境|

## 本地运行

准备 Python 3.11、可用的 NVIDIA CUDA 环境和本地完整的 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) 目录。先安装与显卡匹配的 CUDA PyTorch，再安装其余依赖。实测 Windows、RTX 5070 Laptop 8 GiB、Python 3.11.5、torch 2.12.0.dev20260408+cu128，具体依赖见 requirements.txt。该环境使用预发布版 PyTorch，未验证其他平台。以下示例在仓库根目录运行，替换 YOUR_LOCAL_MODEL 为自己的路径。

```sh
python -m pip install -r requirements.txt
python workflow.py verify v0.2.0
python workflow.py plan v0.2.0 --model YOUR_LOCAL_MODEL
python workflow.py train v0.2.0 --model YOUR_LOCAL_MODEL
```

plan 仅打印命令。train 从本地底模训练，默认输出到 runs/v0.2.0，拒绝覆盖现有目录。普通单轮版本使用输出目录顶层权重。初版使用第三段训练的 checkpoint-55，见下文。训练过程中的优化器、分词器和中间检查点仅留在本地。版本目录包含训练集、清单以及 PEFT 配置。

## 加载发布权重

只需在训练和下载成品两种路径中选择一种。每个 Release 仅附一个 adapter_model.safetensors，包含 252 对秩为 8 的 LoRA A/B 矩阵。配置已在对应版本目录，底模与分词器需单独提供。以下使用 GitHub CLI，也可直接从 [Releases](https://github.com/April-0715/roleplay-4b/releases) 手动下载到同名目录。

```sh
gh release download v0.2.0 --repo April-0715/roleplay-4b --pattern adapter_model.safetensors --dir versions/v0.2.0
python workflow.py verify v0.2.0 --weights versions/v0.2.0/adapter_model.safetensors
python chat.py v0.2.0 --model YOUR_LOCAL_MODEL --system "【角色卡】小风，话少，爱打趣。【与用户的关系】发小。" --text "周末想做点什么？"
```

verify 校验版本数据和配置摘要。指定 --weights 时还检查矩阵键名、秩、存储范围及 SHA256。chat.py 运行单轮贪心生成。多轮历史和长期记忆需由调用方提供。角色可能虚构经历或向不合适的对象透露角色背景，请勿将其当作隐私隔离机制。

## 训练流程与版本管理

每行 JSON 由 prompt 消息数组和单条 assistant 的 completion 数组组成。使用底模自带聊天模板，只对最终回复计算损失。训练配置为 NF4 双量化，BF16 计算，所有线性层 LoRA，r=8，alpha=16，dropout=0.05，最大长度 512，单卡批量 1，累积 8，峰值学习率 2e-4，cosine，seed 42。24 条初版验证题用于过程监控。不同软件版本、硬件和浮点计算可能影响结果，未承诺重训权重逐字节相同。

初版 v0.1.0 是对历史实验的补记。原实验逐段从 1 epoch 延长到 2、3，随后也探索过第 4 轮。发布版本使用第 3 段的第 55 步（2.75 epoch），故复现脚本在第三段结束。训练用 160 条原创数据。最初探索的学习率、秩等其他试验不作为独立发布版本。data/legacy-test.jsonl 为已用过的 25 题。重做评测时应另设留出题。

后续版本新增 versions/vX.Y.Z 目录与清单，保留历史数据及标签。不得把同段对话的不同轮次拆到训练集和独立测试集。仓库按 Apache-2.0 授权，底模遵循其原许可，出处链接中的外部作品不由本仓库重新授权。


## 语料构建

v0.2.0 用 30 个文学情境重构 60 条原创起始样本与 90 条后续分支，其余为 250 条日常和 100 条专项。作品仅提供情境，未附原书正文。[来源与章节](versions/v0.2.0/sources.jsonl)按组编号关联。运行 `python versions/v0.2.0/build.py` 从整理好的文本重建数据与逐行索引。

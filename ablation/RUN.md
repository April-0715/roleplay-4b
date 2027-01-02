# v0.4.0 复现与使用

从仓库根目录运行，环境见[首页](../README.md)。下文以 GitHub CLI 下载矩阵。下载成品和自行训练可分开进行。脚本需要 Python 3.11，训练、推理和重跑评测需要自备原始 Qwen3-4B-Instruct-2507 目录与 CUDA 环境。不要用合并过旧 LoRA 的底模。

## 直接使用

只选一组即可。每个附件都包含 252 对 LoRA A、B 矩阵，文件名末尾的 A 或 B 表示实验组。下载后统一命名为 adapter_model.safetensors，和同目录的 adapter_config.json 配套。

```sh
gh release download v0.4.0 -R April-0715/roleplay-4b -p adapter-v0.4.0-A.safetensors -O versions/v0.4.0-A/adapter_model.safetensors
python workflow.py verify v0.4.0-A --weights versions/v0.4.0-A/adapter_model.safetensors
python chat.py v0.4.0-A --model YOUR_LOCAL_MODEL --system "【角色卡】苏桥，喜欢独处，心软但答应的事会做到。【与用户的关系】大学室友。【经历】今晚已经答应去接妹妹。" --text "今晚能一起去听演唱会吗？"
```

使用另一组时，将上面三条命令里的 v0.4.0-A 全部换成 v0.4.0-B。B 也只挂载一个文件，推理无需下载 v0.3.0。chat.py 默认在这两组的角色卡前加入 [prompt.txt](prompt.txt)，另加 --plain 可关闭。自行调用时只拼一次提示，再按聊天模板输入角色、关系、当前经历、已有对话和用户消息。模型不会自行存储跨会话记忆或定时发消息。

## 重训

```sh
python ablation/build.py
python -m unittest -q
gh release download v0.3.0 -R April-0715/roleplay-4b -p adapter_model.safetensors -D versions/v0.3.0
python experiment.py --model YOUR_LOCAL_MODEL
python export_ab.py
```

experiment.py 先 A 后 B，B 启动前核对 v0.3.0 的清单和矩阵摘要。若只需一组，添加 --arm A 或 --arm B。A 无需下载旧矩阵。两组用相同的训练文件、验证文件和超参数，详见[预先确定的方案](PLAN.md)。每组输出至 runs/v0.4.0-A 或 runs/v0.4.0-B，目录必须尚不存在。再次实验时给 experiment.py 指定 --out 新目录，给 export_ab.py 指定 --runs 同一目录。

两组均成功后，export_ab.py 校验步数、数据、选点和矩阵，按 selection.json 将选中的两份矩阵复制到 runs/release。文件是各自完整的 LoRA 增量。重训可能因环境差异产生不同摘要。仅在用于新实验的独立副本中运行 python export_ab.py --archive，才会覆盖该副本中的两组配置、权重、清单和训练报告。不要把重训摘要当作官方发布摘要。

## 重跑对比

先下载前三版的 adapter_model.safetensors 和上面的两个 v0.4.0 附件，分别放在对应 versions 子目录。若已经为 B 组下载 v0.3.0 则跳过相应命令。

```sh
gh release download v0.1.0 -R April-0715/roleplay-4b -p adapter_model.safetensors -D versions/v0.1.0
gh release download v0.2.0 -R April-0715/roleplay-4b -p adapter_model.safetensors -D versions/v0.2.0
gh release download v0.3.0 -R April-0715/roleplay-4b -p adapter_model.safetensors -D versions/v0.3.0
python ab_eval.py --model YOUR_LOCAL_MODEL
```

默认写入 runs/ab-eval，重跑可用 --out 指定新目录。每次只激活一个适配器，推理批量 6。先只看 blind.txt，按[标准](PLAN.md)逐题给 A 至 E 评分，在该目录写 scores.txt，每行按空格分隔题号、五位分数和说明。例如 `1 20122 第一个回答符合设定，第二个颠倒双方，第三个遗漏时间限制`。再使用同目录的 key.json 和 outputs.json 解码。复制匹配的 training.json 至该目录后执行 `python ab_report.py --folder runs/ab-eval`。单独运行 `python ab_report.py` 会用仓库已存档的评分重建[对照表](../reports/v0.4.0/comparison.md)。

# 复现实验

在项目根目录使用 README 的依赖与同一个本地底模。先运行 python workflow.py verify v0.3.0 核验数据。每个版本从同名 Release 获取唯一的 safetensors 文件，放到 versions/版本号/ 下，和 adapter_config.json 同级。初版的 v0.1.0、第二版 v0.2.0、第三版 v0.3.0 对应 first、second、third。

## 三版开放式比较

```sh
python compare.py --model YOUR_LOCAL_MODEL
```

输出写到新建的 runs/comparison，如已存在可用 --out 指向另一个新目录。共用 4-bit 基座，依次激活三个 LoRA，贪心生成 72 题。参考答案只用于另算 NLL 与 token 准确率，不进入自由回答输入。先看 blind.md 评阅，再用 key.json 揭晓。历史 [AI 评分](reports/ratings.json) 和 [自动指标](reports/metrics.json) 仅供对照。报告的评分标准在 [guide.md](reports/guide.md)。

## 底模、训练进度与提示对照

```sh
python diagnose.py --model YOUR_LOCAL_MODEL --adapter v1=versions/v0.1.0 --adapter v2=versions/v0.2.0 --adapter v3=versions/v0.3.0 --out my-results.json
python summarize.py my-results.json
```

需要中间步骤时，先用 workflow.py train v0.3.0 训练，向上面 diagnose.py 命令追加 --adapter s21=runs/v0.3.0/checkpoint-21 --adapter s42=runs/v0.3.0/checkpoint-42。发布附件不提供训练检查点。默认给 base 和 v3 各加测一次提示。脚本不提供 --out 时会写 run-results.json，建议单独指定新文件以保留归档。只查看已发布诊断数字可直接运行 python summarize.py。

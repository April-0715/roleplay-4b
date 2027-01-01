"""Decode anonymous guided scores and tabulate the two prompt settings."""

import argparse
from pathlib import Path

from ab_eval import MODES, TAGS
from workflow import ROOT, load

GROUPS = ["人格", "关系", "经历", "认知", "陪伴", "日常"]


def decode(folder):
    outputs = load(folder / "outputs.json")
    key = load(folder / "key.json")
    grades = (folder / "scores.txt").read_text(encoding="utf-8-sig").splitlines()
    assert len(grades) == len(key) == 36 and set(outputs) == set(TAGS)
    scores = {tag: [] for tag in TAGS}
    for i, (line, order) in enumerate(zip(grades, key), 1):
        num, marks, note = line.split(maxsplit=2)
        assert int(num) == i and note and len(marks) == 5 and set(marks) <= set("012")
        assert sorted(order) == sorted(TAGS)
        for tag, mark in zip(order, marks):
            scores[tag].append(int(mark))
    return scores, outputs


def render(folder):
    scores, outputs = decode(folder)
    lines = [
        "# v0.4.0 同题对照",
        "",
        "## 新提示下的自由生成",
        "",
        "每类 6 题，单题 0 至 2 分。每对条件都得 2 分且回答不同才算一对合格。评分来自一次隐藏版本顺序的 AI 评阅，未经独立人工复核。",
        "",
        "|版本|总分 /72|合格 /18|" + "|".join(GROUPS) + "|",
        "|---|" + "---:|" * 8,
    ]
    for tag, s in scores.items():
        replies = outputs[tag]["guided"]["replies"]
        good = sum(
            s[i : i + 2] == [2, 2] and replies[i]["reply"] != replies[i + 1]["reply"]
            for i in range(0, 36, 2)
        )
        lines.append(
            f"|{tag}|{sum(s)}|{good}|"
            + "|".join(str(sum(s[i : i + 6])) for i in range(0, 36, 6))
            + "|"
        )
    lines += [
        "",
        "逐题比较，胜负以左侧版本为准。",
        "",
        "|比较|胜|平|负|",
        "|---|---:|---:|---:|",
    ]
    for a, b in [(TAGS[-2], TAGS[-1])] + [(t, u) for t in TAGS[-2:] for u in TAGS[:3]]:
        d = [x - y for x, y in zip(scores[a], scores[b])]
        lines.append(
            f"|{a} 对 {b}|{sum(x > 0 for x in d)}|{d.count(0)}|{sum(x < 0 for x in d)}|"
        )
    lines += [
        "",
        "## 两种提示下的自动指标",
        "",
        "plain 仅提供原角色上下文，guided 在上下文前加统一提示。NLL 是正确参考回复含结束符的逐 token 平均负对数似然，越低表示越贴近参考。候选单侧命中要求本侧参考的平均损失严格低于另一侧参考，双侧命中要求同一对两侧都选对。参考答案不会传入自由生成。",
        "",
        "后四列统计自由生成的平均字数、正常结束、疑似重复与空回复。重复指连续 8 字片段中有片段出现至少 4 次，或不同片段占比低于 80%。",
        "",
        "|版本|提示|NLL|单侧 /36|双侧 /18|字数|结束|重复|空|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in TAGS:
        for mode in MODES:
            x = outputs[tag][mode]
            lines.append(
                f"|{tag}|{mode}|{x['nll']:.3f}|{x['correct']}|{x['both']}|{x['mean_chars']:.2f}|{x['stops']}|{x['loops']}|{x['empty']}|"
            )
    lines += [
        "",
        "## 检查点选择",
        "",
        "|版本|训练秒数|选中步数|验证损失|",
        "|---|---:|---:|---:|",
    ]
    for tag, r in load(folder / "training.json").items():
        lines.append(
            f"|{tag}|{r['elapsed_sec']}|{r['best']}|{r['losses'][str(r['best'])]:.5f}|"
        )
    lines += [
        "",
        "详见[实验计划](../../ablation/PLAN.md)、[训练记录](training.json)、[题目](../../ablation/test.txt)、[原始输出](outputs.json)、[逐题顺序](key.json)与[匿名评分](scores.txt)。评分文件依次记录题号、按该题 A 至 E 顺序的五个分数、评语。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT / "reports/v0.4.0")
    folder = p.parse_args().folder
    (folder / "comparison.md").write_bytes(render(folder).encode())

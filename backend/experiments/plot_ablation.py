"""Render the saved routing comparison for the course report."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.font_manager import fontManager

root = Path(__file__).resolve().parents[2] / "results/routing"


def main():
    report = json.loads((root / "ablation.json").read_text(encoding="utf8"))
    data = report["methods"]
    series = [("recall", "自动召回率", "#087b71"), ("false_rate", "误升级率", "#d66637"),
              ("review_rate", "人工复核比例", "#655cac")]
    fonts = {f.name for f in fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC") if f in fonts), "sans-serif")
    plt.rcParams.update({"font.family": font, "font.size": 11, "text.color": "#213748",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#dce4e9", "xtick.color": "#435668", "ytick.color": "#435668"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6.4), gridspec_kw={"width_ratios": [1.3, 1]})
    fig.subplots_adjust(left=.06, right=.97, top=.72, bottom=.22, wspace=.23)
    fig.text(.055,.90,"客服路由实验  /  自动升级与人工复核",size=21,weight="bold")
    fig.text(.055,.82,"人工构造的 32 条场景    ·    17 条预期优先，15 条非优先    ·    情绪置信度门槛 0.40 / 0.50",size=12)
    for axis in (left, right):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e4ebef")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_ylim(0,1.04)
        axis.tick_params(length=0, pad=7)
    left.set_title("不同信号组合",loc="left",size=13)
    for i,(key,label,color) in enumerate(series):
        bars = left.bar([j+(i-1)*.25 for j in range(len(data))], [r[key] for r in data],
                        width=.22,label=label,color=color)
        left.bar_label(bars,labels=[f"{r[key]:.1%}" if r[key] else "" for r in data],fontsize=7,padding=2)
        right.plot([r["threshold"] for r in report["thresholds"]], [r[key] for r in report["thresholds"]],
                   color=color,marker="o",ms=5,lw=2)
    left.set_xticks(range(len(data)),["A\n情绪","B\n语义","C\n双信号","D\n加入趋势","D+\n加入等待","E\n完整门控"])
    right.set_title("完整门控组的优先分数门槛",loc="left",size=13)
    right.axvline(.47,ls="--",color="#83919c",lw=1)
    right.text(.478,.93,"当前 0.47",size=10)
    right.set_xticks([.30,.35,.40,.45,.50,.55,.60,.65])
    fig.legend(loc="lower center",bbox_to_anchor=(.5,.055),ncol=3,frameon=False)
    fig.text(.055,.025,"复核不算自动命中。D+ 与 E 仅相差置信度门控。数据用于规则验证，不能推断真实客服准确率。",size=10)
    fig.savefig(root / "ablation.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

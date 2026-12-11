"""Render report diagrams from the measured audit and preflight manifests."""

from functools import lru_cache
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(sys.argv[1])
PLOTS = ROOT / "预检证据"


@lru_cache
def font(size, bold=False):
    weight = "Medium" if bold else "Light"
    return ImageFont.truetype(f"/System/Library/Fonts/STHeiti {weight}.ttc", size)


def layout(title, detail, items, name, *, arrows=True):
    bg, ink, blue, slate = "#f7fafc", "#15283a", "#167f7c", "#405b6c"
    image = Image.new("RGB", (1650, 500), bg)
    draw = ImageDraw.Draw(image)
    draw.text((55, 40), title, font=font(47, True), fill=ink)
    draw.text((58, 114), detail, font=font(25), fill=slate)
    count = len(items)
    box_width = (1530 - (count - 1) * 49) // count
    for i, (headline, lines) in enumerate(items):
        left = 56 + i * (box_width + 49)
        draw.rounded_rectangle((left, 189, left + box_width, 405),
                               radius=23, fill="white", outline="#ccdde4", width=2)
        draw.text((left + 22, 214), headline, font=font(31, True), fill=blue)
        for j, line in enumerate(lines):
            draw.text((left + 22, 279 + j * 38), line, font=font(23), fill=ink)
        if arrows and i + 1 < count:
            x0 = left + box_width + 5
            draw.line((x0, 298, x0 + 32, 298), fill=blue, width=4)
            draw.polygon(((x0+28, 290), (x0+39, 298), (x0+28, 306)), fill=blue)
    image.save(PLOTS / name)


def main():
    layout("原封存面板与历史面板", "既有回执 · 四域 · 源数据只读 · 沿用确定性判分", [
        ("适配训练", ["前瞻 400 题", "历史每种子 400 题"]),
        ("验证选档", ["前瞻 200 题", "历史每种子 200 题"]),
        ("冻结回放", ["前瞻 760 题", "历史每种子 385 题"]),
        ("离线统计", ["五个历史重分割", "配对效用与前沿"]),
    ], "offline-data.png")
    layout("匹配质量估计器后比较路由规则", "先训练与选档，再回放已经开放的原封存集", [
        ("读签名回执", ["原策略与输入摘要", "旧盲测只用于回放"]),
        ("训练与验证", ["15d／18d 对照", "验证集选阈值"]),
        ("冻结回放", ["对等成本与终点", "三个定价前沿"]),
        ("统计检验", ["10k 点估计重采样", "2k 前沿重采样"]),
    ], "offline-flow.png")
    layout("固定阈值与顺序敏感度", "同一 760 道题 · 逐题配对 · 顺序改变使用原冻结动作", [
        ("固定阈值", ["两种 λ、五档 θ", "四个 15d 估计器"]),
        ("顺序重排", ["200 个共同排列", "正常与静默退化"]),
        ("安全门控", ["S4 三轮分切", "原 δ 与容差对照"]),
        ("读数", ["通过率、停点 IQR", "效用与 bootstrap"]),
    ], "certification-flow.png")
    layout("Track 3 开发探针与候选池", "去除 740 道训练题和 24 道评测题，另做 NFKC 文本去重", [
        ("MATH", ["兼容原判分 4,347", "预留 10 道开发题"]),
        ("MMLU", ["去重后 98,412", "预留 10 道开发题"]),
        ("RLPR", ["去重后 77,453", "预留 10 道开发题"]),
        ("计划指标", ["K、有效率、准确率", "同题专家末步替换"]),
    ], "gpu-data.png", arrows=False)
    layout("30 道开发题的本地 GPU 预检", "四张 H200 按阶段重新占用 · 0 商业请求 · 问题池未切分", [
        ("旧池与 7B", ["固定 Figure 13 提示", "三 worker Base 执行"]),
        ("核验回占", ["核对原 PID 与命令", "显存及利用率回执"]),
        ("本地专家", ["同样 30 道开发题", "直答与同前缀末步"]),
        ("汇总", ["配对赢／输", "时长、token 与失败"]),
    ], "gpu-flow.png")
    summary_path = PLOTS / "development-summary.json"
    if not summary_path.exists():
        return
    data = json.loads(summary_path.read_bytes())
    names = ("base", "llama-3.3-70b", "qwen2.5-72b", "glm-5.3-flash")
    labels = ("7B + 旧池", "Llama 3.3 70B", "Qwen2.5 72B", "GLM 5.3 Flash")
    cards = []
    for label, key in zip(labels, names):
        row = data.get(key, {})
        if "error" in row or "by_domain" not in row:
            cards.append((label, ["本次采集未完成", "错误见预检日志"]))
            continue
        by = row["by_domain"]
        if key == "base":
            parts = [f"{name} {x['correct']}/{x['n']}" for name, x in by.items()]
        else:
            parts = [f"{name} {x['last']}/{x['last_n']}" for name, x in by.items()]
        cards.append((label, parts))
    layout("开发题准确率和末步替换结果", "旧池展示 Base，候选展示冻结前缀的 Last · 无法判分的参考答案从分母排除",
           cards, "gpu-results.png", arrows=False)


if __name__ == "__main__":
    main()

"""Render a <=60 second project demo video from real system outputs."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

from src.data_loader import Benchmark
from src.pipeline import LowResourceReasoner, ReasoningConfig

OUT = Path(__file__).resolve().parent / "demo.mp4"
W, H, FPS, DURATION = 1280, 720, 12, 45
FONT = "C:/Windows/Fonts/msyh.ttc"
FONT_MONO = "C:/Windows/Fonts/consola.ttf"


def font(size, mono=False):
    p = FONT_MONO if mono else FONT
    try:
        return ImageFont.truetype(p, size)
    except OSError:
        return ImageFont.load_default()


def wrap(draw, text, f, max_w):
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=f) > max_w and cur:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def text_block(draw, text, x, y, f, fill, max_w, spacing=6):
    for line in wrap(draw, text, f, max_w):
        draw.text((x, y), line, font=f, fill=fill)
        y += f.size + spacing
    return y


def base(title, stage, t):
    img = Image.new("RGB", (W, H), "#f6f8fb")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 68], fill="#1e3a8a")
    d.text((30, 16), title, font=font(24), fill="white")
    d.text((W - 250, 22), f"Stage {stage}/5", font=font(17), fill="#bfdbfe")
    d.rectangle([0, H - 8, W, H], fill="#e2e8f0")
    d.rectangle([0, H - 8, int(W * t / DURATION), H], fill="#2563eb")
    return img, d


def card(d, box, title, accent="#2563eb"):
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, radius=12, fill="white", outline="#dbe3ee", width=2)
    d.rounded_rectangle([x0, y0, x0 + 6, y1], radius=3, fill=accent)
    d.text((x0 + 20, y0 + 14), title, font=font(18), fill=accent)


def main():
    bench = Benchmark()
    calib, test = bench.split()
    model = LowResourceReasoner(bench, ReasoningConfig())
    model.fit(calib)
    q = next(x for x in test if x["id"] == "sw_q07")
    res = model.answer(q["question"], q["language"], q["question_en"])
    metrics = json.loads((ROOT / "experiments/results/metrics.json").read_text(encoding="utf-8"))
    systems = metrics["systems"]

    writer = imageio.get_writer(str(OUT), fps=FPS, codec="libx264", quality=7,
                                macro_block_size=None, ffmpeg_log_level="error")
    try:
        for frame in range(FPS * DURATION):
            t = frame / FPS
            stage = min(5, int(t / 9) + 1)
            img, d = base("低资源语言检索增强多跳推理系统 · DEMO", stage, t)

            if stage == 1:
                card(d, (40, 95, 1240, 300), "1. 输入低资源语言问题（Swahili + 英文概念桥接）")
                text_block(d, q["question"], 70, 155, font(24), "#1d2939", 1120)
                text_block(d, "English pivot: " + q["question_en"], 70, 215, font(18), "#475467", 1120)
                card(d, (40, 325, 1240, 610), "基准数据概况", "#0d9488")
                d.text((70, 385), f"语言：Swahili / Bengali / Telugu   |   文档：{len(bench.documents)} 篇（含 264 篇关系冲突干扰）",
                       font=font(19), fill="#1d2939")
                d.text((70, 430), f"多跳问答：{len(bench.questions)} 条（2–3 跳）   |   小样本校准：{len(calib)} 条   |   测试：{len(test)} 条",
                       font=font(19), fill="#1d2939")
                d.text((70, 490), "核心问题：语料稀疏、跨语言对齐弱时，如何实现可追溯多跳问答并抑制幻觉？",
                       font=font(18), fill="#475467")

            elif stage == 2:
                card(d, (40, 95, 1240, 610), "2. 跨语言混合检索：BM25 + 字符 n-gram + 双语概念词典")
                top = res["retrieval_top"]
                mx = max(x["score"] for x in top) or 1
                shown = min(len(top), max(1, int((t - 9) / 1.4) + 1))
                for i, item in enumerate(top[:shown]):
                    y = 160 + i * 68
                    d.text((70, y), item["doc_id"], font=font(16, mono=True), fill="#1d2939")
                    bw = int(620 * item["score"] / mx)
                    d.rounded_rectangle([230, y + 2, 230 + bw, y + 26], radius=6, fill="#14b8a6")
                    d.text((880, y), f"score {item['score']:.2f}", font=font(15), fill="#475467")
                d.text((70, 555), "Score 已按语言归一化，供证据图边权重使用", font=font(16), fill="#667085")

            elif stage == 3:
                card(d, (40, 95, 1240, 610), "3. A* 主搜索 + MCTS 兜底：问题—关系链有序对齐")
                d.text((70, 148), "期望关系链：" + " → ".join(
                    ["write", "kept"]), font=font(18), fill="#2563eb")
                for i, e in enumerate(res["path"]):
                    y = 205 + i * 150
                    if t - 18 < i * 2.2:
                        continue
                    d.rounded_rectangle([70, y, 1210, y + 130], radius=10, fill="#f8fafc", outline="#cbd5e1")
                    d.text((95, y + 14), f"Hop {i+1}:  {e['subject_text']}  —[{e['gloss_en']}]→  {e['object_text']}",
                           font=font(20), fill="#0f766e")
                    text_block(d, e["text"], 95, y + 52, font(16), "#344054", 1080, 2)
                    d.text((95, y + 96), e["text_en"] + f"   [{e['doc_id']}]", font=font(14), fill="#667085")

            elif stage == 4:
                card(d, (40, 95, 620, 610), "4. 小样本特征校准 + 对比检索增强", "#7c3aed")
                d.text((70, 160), "最终答案", font=font(17), fill="#667085")
                d.text((70, 195), res["answer_en"], font=font(30), fill="#2563eb")
                d.text((70, 255), f"综合置信度  {res['confidence']*100:.1f}%", font=font(18), fill="#1d2939")
                d.text((70, 295), f"幻觉风险    {res['hallucination_risk']*100:.1f}%", font=font(18), fill="#0d9488")
                d.text((70, 345), "候选答案重排：", font=font(17), fill="#475467")
                for i, c in enumerate(res["candidates"]):
                    d.text((70, 385 + i * 42),
                           f"{i+1}. {c['answer_en']:<26} score {c['score']:.3f}  risk {c['risk']:.2f}",
                           font=font(16, mono=True), fill="#1d2939")
                card(d, (650, 95, 1240, 610), "风险判定机制", "#d97706")
                d.text((680, 160), "· 难负例：同实体但关系冲突的干扰路径", font=font(17), fill="#1d2939")
                d.text((680, 210), "· InfoNCE 对比损失训练线性重排器", font=font(17), fill="#1d2939")
                d.text((680, 260), "· L2 逻辑回归 + 温度缩放校准置信度", font=font(17), fill="#1d2939")
                d.text((680, 310), "· 风险超过阈值时阻断答案并提示拒答", font=font(17), fill="#1d2939")

            else:
                card(d, (40, 95, 1240, 610), "5. 对比实验与消融结果（78 条测试问答）")
                names = ["BM25", "Top-3 RAG", "A* only", "+Glossary",
                         "+Alignment", "+Calibration", "Full"]
                shown = min(len(systems), max(1, int((t - 36) / 1.1) + 1))
                for i in range(shown):
                    s = systems[i]
                    y = 155 + i * 60
                    d.text((70, y), names[i], font=font(16), fill="#1d2939")
                    d.rounded_rectangle([250, y + 2, 250 + int(560 * s["EM"]), y + 26],
                                        radius=6, fill="#2563eb")
                    d.text((840, y), f"EM {s['EM']:.3f}  幻觉 {s['hallucination_rate']:.3f}",
                           font=font(16), fill="#475467")
                d.text((70, 570), "完整系统 EM 0.885，相比 BM25 基线提升 +0.744，幻觉率由 0.859 降至 0.115",
                       font=font(17), fill="#0f766e")

            writer.append_data(__import__("numpy").array(img))
    finally:
        writer.close()
    print("Wrote", OUT, f"({DURATION}s, {FPS} fps)")


if __name__ == "__main__":
    main()

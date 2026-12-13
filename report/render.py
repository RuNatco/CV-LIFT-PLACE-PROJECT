import csv
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from matplotlib.font_manager import findfont
from results import write_csv
from common import C, RUN, METHODS, MODELS, read, save

dest = RUN / "report"
dest.mkdir(exist_ok=True)
comparison = read(RUN / "comparison.json")
rows = comparison["rows"]
timing_note = ("Все модели измерены заново на одной GPU." if comparison["rebench"] else
               "Ускорение относительно локального SD 2.1 каждой стадии. SD 2.1 и исходный Tiny в таблице взяты из стадии 1.")
write_csv(dest / "results.csv", rows)

fig, axes = plt.subplots(1, 2, figsize=(11,4))
for m in METHODS:
    with (RUN / "training" / m / "loss.csv").open() as f:
        logs = list(csv.DictReader(f))
    for ax, key in zip(axes, ["diffusion", "out_mse"]):
        ax.plot([int(r["step"]) for r in logs], [float(r[key]) for r in logs],
                label=m, alpha=.75, linewidth=.9)
        ax.set(xlabel="Шаг", ylabel=key)
        ax.legend()
fig.tight_layout()
fig.savefig(dest / "training.png", dpi=160)
plt.close(fig)

records = read(RUN / "coco.json")[:5]
grid = Image.new("RGB", (256 * len(MODELS), 40 + 256*len(records)), "white")
draw = ImageDraw.Draw(grid)
font = ImageFont.truetype(findfont("DejaVu Sans"), 19)
for j, m in enumerate(MODELS):
    draw.text((256*j + 12, 7), m, fill="black", font=font)
    for i, r in enumerate(records):
        with Image.open(RUN / "images" / m / f"{r['id']:05}.png") as im:
            grid.paste(im.resize((256,256)), (j*256, 40+i*256))
grid.save(dest / "grid.png")
save(dest / "prompts.json", records)
budget = read(RUN / "budget.json")
lines = ["# Ускорение генерации изображений", "", timing_note, "",
         f"SD 2.1 Base, исходный BK-SDM-Tiny v2 и четыре варианта его дообучения. Шагов на метод — {budget['steps']}.",
         "baseline — SD 2.1 Base; tiny_pretrained — опубликованный BK-SDM-Tiny v2 без дополнительных шагов.",
         f"LAION — {C['train_n']} пар. COCO — {C['eval_n']} подписей. Seed — {C['seed']}.",
         f"DDIM, {C['inference_steps']} шагов, CFG {C['guidance']}, 512×512. CLIP — {C['clip']}.",
         "", "| Метод | FID ↓ | CLIPScore ↑ | с/кадр ↓ | Пик GiB ↓ | Ускорение |",
         "|---|---:|---:|---:|---:|---:|"]
for r in rows:
    lines.append("| {model} | {fid:.2f} | {clipscore:.3f} | {seconds:.3f} | {peak_gib:.2f} | {speedup:.2f}× |".format(**r))
lines += ["", "## Изменение метрик после дообучения относительно исходного Tiny"]
by_name = {r["model"]: r for r in rows}
initial = by_name["tiny_pretrained"]
for method in METHODS:
    result = by_name[method]
    lines.append(f"- tiny_pretrained → {method}, ΔFID {result['fid']-initial['fid']:+.2f}, "
                 f"ΔCLIPScore {result['clipscore']-initial['clipscore']:+.3f}.")
lines += ["", "## Изменение метрик относительно предыдущего метода"]
for a,b in zip(rows[1:], rows[2:]):
    lines.append(f"- {a['model']} → {b['model']}, ΔFID {b['fid']-a['fid']:+.2f}, "
                 f"ΔCLIPScore {b['clipscore']-a['clipscore']:+.3f}.")
lines += ["", "Ускорение относительно SD 2.1 связано со сжатием U-Net. "
          "Метод дистилляции меняет обучение при одинаковой архитектуре студента.",
          "Один seed и малый COCO ограничивают выводы. FID нельзя напрямую сопоставлять с COCO-30k.",
          "", "![Обучение](training.png)", "", "![Первые подписи COCO](grid.png)"]
(dest / "report.md").write_text("\n".join(lines))
for name in ["config.json", "budget.json", "baselines.csv", "revisions.json"]:
    shutil.copyfile(RUN / name, dest / name)
html_rows = "".join(
    "<tr><td>{model}</td><td>{fid:.2f}</td><td>{clipscore:.2f}</td>"
    "<td>{seconds:.3f}</td><td>{peak_gib:.2f}</td><td>{speedup:.2f}×</td></tr>".format(**r)
    for r in rows)
base, mod = rows[-2:]
slides = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<title>LIFT и PLACE</title>
<style>
body{{margin:0;color:#16344b;font:2vw Arial,sans-serif}}
section{{height:100vh;box-sizing:border-box;padding:5vh 7vw;page-break-after:always;
display:flex;flex-direction:column;justify-content:center;align-items:flex-start}}
h1{{font-size:4vw;margin:0 0 3vh;color:#00665d}}
p,li{{line-height:1.45}} img{{max-width:100%;max-height:72vh;align-self:center}}
table{{width:100%;border-collapse:collapse;text-align:right}}td,th{{padding:1vw;border-bottom:1px solid #ccc}}
td:first-child,th:first-child{{text-align:left}}th{{color:#00665d}}
@page{{size:landscape;margin:0}}
</style>
<section><h1>Ускорение генерации изображений</h1>
<p>SD 2.1 Base, исходный BK-SDM-Tiny v2 и его дообучение</p>
<p>Как сжатие влияет на скорость и память? Поможет ли переменный размер группы сохранить качество?</p></section>
<section><h1>Четыре варианта дообучения</h1>
<ol><li>KD — квадратичная ошибка выходов.</li><li>LIFT — оценка масштаба и сдвига, затем коррекция остатка.</li>
<li>PLACE — LIFT по группам из 16 элементов, отсортированных по ошибке.</li>
<li>Adaptive PLACE — меняем K по третям обучения, 64 → 32 → 16.</li></ol>
<p>Общий старт Tiny v2, {C['train_n']} пар LAION, {budget['steps']} шагов, batch {C['batch']}.
Строка tiny_pretrained — качество исходного чекпойнта до этих шагов.</p></section>
<section><h1>Динамика обучения</h1><img src="training.png"></section>
<section><h1>COCO · {C['eval_n']} подписей</h1><table>
<tr><th>Метод</th><th>FID ↓</th><th>CLIP ↑</th><th>с/кадр</th><th>GiB</th><th>Ускорение</th></tr>
{html_rows}</table><p>DDIM · {C['inference_steps']} шагов · 512 × 512 · batch 1 для замера времени<br>{timing_note}</p></section>
<section><h1>Одинаковые подписи и шум</h1><img src="grid.png"></section>
<section><h1>Эффект изменения K</h1>
<p>Adaptive PLACE относительно PLACE при K = 16</p>
<p>ΔFID {mod['fid']-base['fid']:+.2f} · ΔCLIPScore {mod['clipscore']-base['clipscore']:+.3f}</p>
<p>У всех студентов одна архитектура. Разницу в скорости между студентами следует проверить повторными замерами.</p>
<p>Ограничения — один seed, малая выборка COCO, предобученный студент.</p></section></html>"""
(dest / "slides.html").write_text(slides)
print(dest)

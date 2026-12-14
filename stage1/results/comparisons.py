"""Lay out four pairs of unmodified Stage 1 outputs and their prompt metadata."""
from pathlib import Path
import csv, json, textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
src=root.parent/'runs/block1'
records=json.loads((src/'coco.json').read_text())
with (root/'paired_clip.csv').open() as f:
    pairs=list(csv.DictReader(f))
ids=[476,399,132,365]
labels=['Окрас и размер шляпы','Птица на вазе','Пропавший пульт','Пропавшая карусель']
fig=plt.figure(figsize=(10.5,12.5),facecolor='white')
for x,name in [(.038,'Подпись COCO'),(.554,'SD 2.1 Base'),(.839,'Tiny v2 после KD')]:
    fig.text(x,.962,name,ha='left' if x<.3 else 'center',size=16,color='#18334b',weight='bold')
for i,n in enumerate(ids):
    y=.718-.234*i
    r=records[n]
    c=pairs[n]
    assert int(c['seed'])==r['seed'] and n==r['id']==int(c['id'])
    fig.text(.038,y+.182,labels[i],weight='bold',size=14,color='#18334b')
    fig.text(.038,y+.152,textwrap.fill(r['text'],31),size=13,va='top',linespacing=1.36,color='#18334b')
    fig.text(.038,y+.056,f"ID {n}     seed {r['seed']}",size=11,color='#50657a')
    delta=float(c['kd'])-float(c['baseline'])
    fig.text(.038,y+.021,f"ΔCLIPScore   {delta:+.2f}".replace('.',','),size=13,weight='bold',
             color='#007663' if delta>0 else '#ba4a22')
    for j,m in enumerate(['baseline','kd']):
        a=fig.add_axes([.423+j*.285,y,.262,.220])
        a.imshow(plt.imread(src/'images'/m/f'{n:05d}.png'))
        a.axis('off')
fig.savefig(root/'comparison.jpg',dpi=180,pil_kwargs={'quality':94})

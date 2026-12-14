"""Rebuild the two figures from the accompanying CSV files (NumPy, Matplotlib)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent
loss = np.genfromtxt(root/'loss.csv', delimiter=',', names=True)
pairs = np.genfromtxt(root/'paired_clip.csv', delimiter=',', names=True)
assert np.array_equal(loss['step'], np.arange(1,3001))
assert np.isfinite(loss.view(float)).all()
assert np.allclose(loss['total'], loss['diffusion']+loss['output']+loss['features'], atol=2e-6)
assert np.array_equal(loss['output'],loss['out_mse'])
assert len(pairs)==500
ink,blue,teal,orange,grid='#18334b','#255c98','#007663','#ba4a22','#dfe7ed'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,
                     'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#ccd8df'})
def style(ax):
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',color=grid,linewidth=.7)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'.replace('.',',')))

fig,axes=plt.subplots(2,2,figsize=(11,6.7))
fig.subplots_adjust(left=.085,right=.977,top=.855,bottom=.115,wspace=.26,hspace=.48)
for ax,(key,title) in zip(axes.flat,[('total','Суммарная потеря'),('features','Согласование признаков'),
                                    ('diffusion','Ошибка предсказания шума'),('output','Согласование выходов (MSE)')]):
    style(ax)
    y=loss[key]
    ax.plot(loss['step'],y,linewidth=.45,color='#b5cedf',alpha=.8)
    ax.plot(np.arange(100,3001),np.convolve(y,np.ones(100)/100,'valid'),color=blue,lw=2)
    ax.set_title(title,loc='left',size=13,pad=9,weight='bold',color=ink)
    ax.set_xlim(0,3000)
    ax.set_xticks([0,750,1500,2250,3000])
    print(key, y[:300].mean(), y[-300:].mean(), 100*(y[-300:].mean()/y[:300].mean()-1))
fig.legend([Line2D([],[],color='#b5cedf',lw=3),Line2D([],[],color=blue,lw=2)],
           ['Отдельный шаг','Среднее за последние 100 шагов'],loc='upper center',
           ncol=2,frameon=False,fontsize=12)
fig.text(.53,.022,'Шаг оптимизатора',ha='center',size=12)
fig.savefig(root/'losses.png',dpi=180)
plt.close(fig)

diff=pairs['kd']-pairs['baseline']
interval=np.quantile(np.random.default_rng(42).choice(diff,(10000,len(diff))).mean(axis=1),[.025,.975])
print('KD minus SD:',diff.mean(),'95% bootstrap',interval)
fig,ax=plt.subplots(figsize=(10.5,3.55))
fig.subplots_adjust(left=.09,right=.96,top=.82,bottom=.24)
style(ax)
bins=np.arange(np.floor(diff.min()),np.ceil(diff.max())+.5,.5)
counts,edges=np.histogram(diff,bins)
ax.bar(edges[:-1]+.25,counts,width=.46,color=np.where(edges[:-1]<0,orange,teal))
ax.axvline(0,color=ink,lw=1)
ax.axvline(diff.mean(),color=ink,lw=1.5,ls='--')
ax.set_xlabel('Разница CLIPScore на одной подписи (KD − SD 2.1)',labelpad=9)
ax.set_ylabel('Число пар',labelpad=10)
ax.set_xticks(np.arange(-8,7,2))
for x,label,c in [(.09,f'Выше у SD 2.1  ({sum(diff<0)})',orange),(.44,'Среднее  −0,75',ink),(.73,f'Выше у KD  ({sum(diff>0)})',teal)]:
    fig.text(x,.90,label,fontsize=12,color=c,weight='bold')
fig.savefig(root/'clip_deltas.png',dpi=180)

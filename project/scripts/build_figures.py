"""Generate publication figures from verified retained data."""
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.deps/submission-work/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageDraw

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none'})
D=ROOT/'results/final';A=ROOT/'docs/assets';A.mkdir(exist_ok=True)
s=json.loads((D/'summary.json').read_text());p=json.loads((D/'iphone/report.json').read_text())
colors=['#193F47','#087F6B','#46727C','#193F47','#087F6B']
labels=['Mac FP32 CPU','Mac INT8 CPU','Mac FP32 GPU','iPhone FP32 CPU','iPhone INT8 CPU']
values=[s['mac'][k]['p50_ms'] for k in ['pytorch_cpu_fp32','desktop_qnnpack_int8','pytorch_mps_fp32']]+[s['iphone'][k]['p50_ms'] for k in ['fp32','int8']]
p95=[s['mac'][k]['p95_ms'] for k in ['pytorch_cpu_fp32','desktop_qnnpack_int8','pytorch_mps_fp32']]+[s['iphone'][k]['p95_ms'] for k in ['fp32','int8']]
fig,ax=plt.subplots(figsize=(8,3.5));ax.barh(labels,values,color=colors,height=.6);ax.scatter(p95,range(5),marker='|',s=150,color='#C65A37',label='p95');ax.invert_yaxis();ax.set_xlim(0,275);ax.set_xlabel('Задержка forward, мс');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
for i,v in enumerate(values):ax.text(v+3,i,f'{v:.1f}',va='center',fontsize=10)
ax.legend(loc='lower right',frameon=False);fig.tight_layout();fig.savefig(A/'latency-supplementary.png',dpi=210);plt.close(fig)
# Primary comparison runs the exact same mobile PTE pair on both devices.
labels=['Mac FP32 XNNPACK','Mac INT8 XNNPACK','iPhone FP32 XNNPACK','iPhone INT8 XNNPACK']
items=[s[device][variant] for device in ('mac_xnnpack','iphone') for variant in ('fp32','int8')]
values=[x['p50_ms'] for x in items];p95=[x['p95_ms'] for x in items]
fig,ax=plt.subplots(figsize=(8,3.1));ax.barh(labels,values,color=['#193F47','#087F6B']*2,height=.6)
ax.scatter(p95,range(4),marker='|',s=150,color='#C65A37',label='p95');ax.invert_yaxis();ax.set_xlim(0,max(p95)*1.15)
ax.set_xlabel('Задержка forward, мс · одинаковые .pte и ExecuTorch 1.5.1')
ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
for i,v in enumerate(values):ax.text(v-4,i,f'{v:.1f}',ha='right',va='center',fontsize=10,color='white',fontweight='bold')
ax.legend(loc='lower right',frameon=False);fig.tight_layout();fig.savefig(A/'latency.png',dpi=210);fig.savefig(A/'latency.svg');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,3.1))
for variant,color in [('fp32','#193F47'),('int8','#087F6B')]:ax.plot(range(1,61),p[variant]['samplesMS'],label=variant.upper(),lw=1.5,color=color)
ax.set_xlabel('Номер парного измерения');ax.set_ylabel('Задержка, мс');ax.grid(alpha=.15);ax.legend(frameon=False);fig.tight_layout();fig.savefig(A/'iphone-drift.png',dpi=210);plt.close(fig)
profile=s['profile_shares_percent'];cats=['Convolution','Activation / residual','Quantize / dequantize','GroupNorm','Resize','Padding','Other'];pal=['#193F47','#087F6B','#D58551','#5791A4','#A7C4C3','#D6E1DC','#B5BEC5'];fig,ax=plt.subplots(figsize=(8,2.6));lefts=[0,0]
for cat,color in zip(cats,pal):
 vals=[profile[v].get(cat if cat!='Convolution' else ('FP32 convolution' if v=='fp32' else 'INT8 convolution'),0) for v in ['fp32','int8_qnnpack']]
 ax.barh(['FP32','INT8 QNNPACK'],vals,left=lefts,label=cat,color=color,height=.52);lefts=[a+b for a,b in zip(lefts,vals)]
ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Доля self CPU time в диагностическом профиле Mac, %');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.28),ncol=3,frameon=False,fontsize=8);fig.tight_layout();fig.savefig(A/'cpu-profile.png',dpi=210,bbox_inches='tight');plt.close(fig)
for name in ['coffee','motorcycle']:
 for suffix in ['input','pytorch_cpu_fp32','desktop_qnnpack_int8']:
  Image.open(ROOT/f'results/final/reference-images/{name}_{suffix}.png').convert('RGB').save(A/f'{name}_{suffix}.jpg',quality=94)
# Screenshot crops retain the actual app pixels, never reconstructed UI.
for filename,box,out in [('IMG_9251.PNG',(48,690,1272,1914),'cat-input'),('IMG_9252.PNG',(48,1497,1272,2721),'cat-fp32'),('IMG_9253.PNG',(48,477,1272,1701),'cat-int8')]:
 im=Image.open(A/filename.replace('.PNG','.jpg')).crop(tuple(v//2 for v in box)).convert('RGB');im.resize((512,512),Image.Resampling.LANCZOS).save(A/(out+'.jpg'),quality=93)
contact=Image.new('RGB',(900,300),'white')
for i,n in enumerate(['cat-input','cat-fp32','cat-int8']):contact.paste(Image.open(A/(n+'.jpg')).resize((300,300)),(i*300,0))
contact.save(ROOT/'.deps/submission-work/cat-contact.jpg')
# Keep the complete 12-case evidence in the repository, with credit metadata.
gallery=ROOT/'docs/gallery';gallery.mkdir(exist_ok=True)
meta=json.loads((D/'visual-review.json').read_text())
for record in meta['images']:
 for kind in ['inputs','fp32','int8']:
  target=gallery/kind;target.mkdir(exist_ok=True)
  Image.open(ROOT/'results/final/visual-images'/record['files'][kind]).convert('RGB').save(target/(record['name']+'.jpg'),quality=92)
print('Saved figures, app screenshots, and all 12 comparison triplets')

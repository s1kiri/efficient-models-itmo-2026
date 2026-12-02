"""Local PDF preview of the authoritative team PPTX; no uploads or older slide template."""
from pathlib import Path
import sys,zipfile,xml.etree.ElementTree as E,posixpath,io,re,html
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'.deps/report-python'))
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
N={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','c':'http://schemas.openxmlformats.org/drawingml/2006/chart','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
F=Path('/System/Library/Fonts/Supplemental')
for name,fn in [('Arial','Arial.ttf'),('Arial-Bold','Arial Bold.ttf'),('Arial-Italic','Arial Italic.ttf'),('Arial-BoldItalic','Arial Bold Italic.ttf'),('Times','Times New Roman.ttf'),('Times-Bold','Times New Roman Bold.ttf'),('Times-Italic','Times New Roman Italic.ttf'),('Times-BoldItalic','Times New Roman Bold Italic.ttf')]:pdfmetrics.registerFont(TTFont(name,str(F/fn)))
for fam in ['Arial','Times']:pdfmetrics.registerFontFamily(fam,normal=fam,bold=fam+'-Bold',italic=fam+'-Italic',boldItalic=fam+'-BoldItalic')
W,H=1280,720; EM=9525
z=zipfile.ZipFile(R/'docs/presentation.pptx');c=canvas.Canvas(str(R/'docs/presentation-team-updated.pdf'),pagesize=(W,H));c.setTitle('Мобильный инференс квантованной GAN');c.setAuthor('Кирилл Сидорский; Илья Маршев')
def color(node,default='25221F'):
 if node is None:return default
 s=node.find('.//a:srgbClr',N)
 return s.get('val') if s is not None else default

def box(sp):
 tr=sp.find('p:spPr/a:xfrm',N)
 if tr is None:tr=sp.find('p:xfrm',N)
 if tr is None:return None
 a=tr.find('a:off',N);b=tr.find('a:ext',N)
 return tuple(float(x)/EM for x in [a.get('x'),a.get('y'),b.get('cx'),b.get('cy')])
def rect(x,y,w,h,fill):c.setFillColor(HexColor('#'+fill));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def text(body,b,defaultcolor='25221F',cell=False):
 x,y,w,h=b;bp=body.find('a:bodyPr',N);bp=bp if bp is not None else E.Element('bodyPr');l=float(bp.get('lIns','91440'))/EM;r=float(bp.get('rIns','91440'))/EM;t=float(bp.get('tIns','45720'))/EM
 paras=[]
 default=body.find('a:lstStyle/a:defPPr/a:defRPr',N)
 for p in body.findall('a:p',N):
  pp=p.find('a:pPr',N);de=pp.find('a:defRPr',N) if pp is not None else None;de=de if de is not None else default
  if de is None:de=E.Element('def',sz='1800')
  size=float(de.get('sz','1800'))/75;markup=[]
  for run in list(p):
   if run.tag.endswith('}br'):markup.append('<br/>');continue
   if not run.tag.endswith('}r'):continue
   rp=run.find('a:rPr',N);rp=rp if rp is not None else de
   sz=float(rp.get('sz',de.get('sz','1800')))/75;size=max(size,sz) if not markup else size
   face=rp.find('a:latin',N);face=face if face is not None else de.find('a:latin',N);face=face.get('typeface','Arial') if face is not None else 'Arial';face='Times' if 'Times' in face else 'Arial';face+=('-BoldItalic' if rp.get('b',de.get('b'))=='1' and rp.get('i',de.get('i'))=='1' else '-Bold' if rp.get('b',de.get('b'))=='1' else '-Italic' if rp.get('i',de.get('i'))=='1' else '')
   txt=html.escape(run.findtext('a:t','',N));markup.append(f'<font name="{face}" size="{sz}" color="#{color(rp,color(de,defaultcolor))}">{txt}</font>')
  if not markup:continue
  lvl=int(pp.get('lvl','0')) if pp is not None else 0;mar=float(pp.get('marL','0'))/EM if pp is not None else 0
  alignment={'ctr':1,'r':2,'just':4}.get(pp.get('algn','l') if pp is not None else 'l',0)
  lead=size*1.12
  if pp is not None:
   ln=pp.find('a:lnSpc/a:spcPct',N)
   if ln is not None:lead=size*int(ln.get('val'))/100000
  style=ParagraphStyle('p',fontName='Arial',fontSize=size,leading=lead,textColor=HexColor('#'+color(de,defaultcolor)),alignment=alignment,leftIndent=mar,spaceAfter=0)
  bullet=pp.find('a:buChar',N) if pp is not None else None
  par=Paragraph(''.join(markup),style,bulletText=bullet.get('char') if bullet is not None else None);pw,ph=par.wrap(max(w-l-r,10),2000)
  after=pp.find('a:spcAft/a:spcPts',N) if pp is not None else None;gap=float(after.get('val'))/75 if after is not None else 0
  paras.append((par,ph,gap))
 total=sum(ph+gap for _,ph,gap in paras);anchor=bp.get('anchor','t');yy=y+t+(max(0,h-t-total)/2 if anchor=='ctr' else max(0,h-t-total) if anchor=='b' else 0)
 for par,ph,gap in paras:par.drawOn(c,x+l,H-yy-ph);yy+=ph+gap

def data(ser,key):
 el=ser.find('c:'+key,N)
 if el is None:return []
 return [float(p.findtext('c:v','0',N)) for p in el.findall('.//c:pt',N)]
def chart(path,b):
 root=E.fromstring(z.read(path));x,y,w,h=b;dark=color(root.find('c:spPr',N))=='282623';bg='#282623' if dark else '#F3EFE6';fg='#EEE7DA' if dark else '#25221F';fig,ax=plt.subplots(figsize=(w/100,h/100),dpi=160);fig.patch.set_facecolor(bg);ax.set_facecolor(bg);font=14;ax.tick_params(colors=fg,labelsize=font)
 for s in ax.spines.values():s.set_visible(False)
 series=root.findall('.//c:ser',N);labels=[]
 if root.find('.//c:scatterChart',N) is not None:
  for ser in series:
   name=ser.findtext('c:tx/c:v',None,N) or ser.findtext('c:tx/c:strRef/c:strCache/c:pt/c:v','',N);ax.plot(data(ser,'xVal'),data(ser,'yVal'),color='#'+color(ser.find('c:spPr',N)),label=name,lw=2)
  ax.set(xlim=(180,460),ylim=(0,100),xlabel='мс');ax.set_yticks([0,25,50,75,100],['0%','25%','50%','75%','100%']);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,frameon=False,labelcolor=fg,fontsize=12);fig.subplots_adjust(left=.09,right=.98,top=.96,bottom=.28)
 elif root.find('.//c:lineChart',N)is not None:
  for ser in series:ax.plot(range(1,61),data(ser,'val'),color='#'+color(ser.find('c:spPr',N)),label=ser.findtext('c:tx/c:v','',N),lw=2)
  ax.set(xlabel='Номер вызова',ylabel='мс');ax.legend(frameon=False);fig.tight_layout()
 else:
  stacked=root.find('.//c:grouping',N).get('val')=='stacked';cats=[p.findtext('c:v','',N) for p in series[0].findall('c:cat//c:pt',N)];left=[0]*len(cats)
  for ser in series:
   vals=data(ser,'val');name=ser.findtext('c:tx/c:v',None,N) or ser.findtext('c:tx/c:strRef/c:strCache/c:pt/c:v','',N);base='#'+color(ser.find('c:spPr',N));colors=[base]*len(vals)
   for pt in ser.findall('c:dPt',N):
    idx=int(pt.find('c:idx',N).get('val'));colors[idx]='#'+color(pt.find('c:spPr',N),base.lstrip('#'))
   ax.barh(cats,vals,left=left if stacked else None,color=colors,height=.58,label=name)
   if stacked:left=[a+b for a,b in zip(left,vals)]
   else:
    for i,v in enumerate(vals):ax.text(v+.1,i,f'{v:.1f}',color=fg,va='center',fontsize=14)
  if stacked:ax.set(xlim=(0,100),xlabel='Доля времени forward, %');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.37),ncol=4,frameon=False,labelcolor=fg,fontsize=11);fig.subplots_adjust(left=.09,right=.98,top=.96,bottom=.41)
  else:fig.subplots_adjust(left=.2,right=.88,top=.96,bottom=.15)
 ax.grid(axis='y' if root.find('.//c:scatterChart',N)is not None else 'x',alpha=.2,color=fg);ax.set_axisbelow(True);ax.xaxis.label.set_color(fg);ax.yaxis.label.set_color(fg)
 mem=io.BytesIO();fig.savefig(mem,format='png',facecolor=bg);plt.close(fig);mem.seek(0);c.drawImage(ImageReader(mem),x,H-y-h,w,h)

for i in range(1,16):
 root=E.fromstring(z.read(f'ppt/slides/slide{i}.xml'));rels={r.get('Id'):posixpath.normpath('ppt/slides/'+r.get('Target')) for r in E.fromstring(z.read(f'ppt/slides/_rels/slide{i}.xml.rels'))};bg=color(root.find('p:cSld/p:bg/p:bgPr',N),'FFFFFF');rect(0,0,W,H,bg)
 for sp in root.find('p:cSld/p:spTree',N):
  b=box(sp)
  if b is None:continue
  x,y,w,h=b
  if sp.tag.endswith('}sp'):
   fill=sp.find('p:spPr/a:solidFill',N)
   if fill is not None:rect(x,y,w,h,color(fill))
   body=sp.find('p:txBody',N)
   if body is not None:text(body,b)
  elif sp.tag.endswith('}pic'):
   blip=sp.find('.//a:blip',N);target=rels[blip.get('{'+N['r']+'}embed')];im=ImageReader(io.BytesIO(z.read(target)));c.drawImage(im,x,H-y-h,w,h,mask='auto')
  elif sp.tag.endswith('}graphicFrame'):
   ch=sp.find('.//c:chart',N)
   if ch is not None:chart(rels[ch.get('{'+N['r']+'}id')],b)
   table=sp.find('.//a:tbl',N)
   if table is not None:
    widths=[float(col.get('w'))/EM for col in table.find('a:tblGrid',N)];yy=y
    for tr in table.findall('a:tr',N):
     hh=float(tr.get('h'))/EM;xx=x
     for cell,ww in zip(tr.findall('a:tc',N),widths):
      fill=cell.find('a:tcPr/a:solidFill',N);rect(xx,yy,ww,hh,color(fill,'FFFFFF'));text(cell.find('a:txBody',N),(xx,yy,ww,hh),cell=True);xx+=ww
     yy+=hh
 c.showPage()
c.save();import shutil;shutil.copy2(R/'docs/presentation-team-updated.pdf',R/'docs/presentation.pdf');print(R/'docs/presentation-team-updated.pdf')

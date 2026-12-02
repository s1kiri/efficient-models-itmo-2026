"""Create a local vector PDF from the same evidence/layout source as the editable deck."""
from pathlib import Path
import sys,json,math
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.deps/report-python'))
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

spec=json.loads((ROOT/'docs/presentation/source.json').read_text())
if spec.get('format') == 'team-native-pptx':
    import runpy
    runpy.run_path(str(ROOT/'scripts/render_team_presentation_pdf.py'),run_name='__main__')
    raise SystemExit(0)

FONTDIR=Path('/System/Library/Fonts/Supplemental')
for key,file in [('Arial','Arial.ttf'),('ArialBold','Arial Bold.ttf'),('ArialItalic','Arial Italic.ttf'),('ArialBoldItalic','Arial Bold Italic.ttf'),('Times New Roman','Times New Roman.ttf'),('Times New RomanBold','Times New Roman Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(key,str(FONTDIR/file)))
W,H=spec['width'],spec['height']
out=ROOT/'docs/presentation.pdf'
c=canvas.Canvas(str(out),pagesize=(W,H),pageCompression=1)
c.setTitle('Paprika на iPhone — решения, измерения и A/B')
c.setAuthor('Кирилл Сидорский; Илья Маршев')

def fill(color):c.setFillColor(HexColor(color))
def stroke(color,width=.7):c.setStrokeColor(HexColor(color));c.setLineWidth(width)
def rect(x,y,w,h,color):fill(color);c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def line(x,y,x2,y2,color,width=.7):stroke(color,width);c.line(x,H-y,x2,H-y2)
def txt(t,x,y,size=24,font='Arial',color='#25221F',align='left'):
    fill(color);c.setFont(font,size)
    if align=='center':c.drawCentredString(x,H-y,t)
    elif align=='right':c.drawRightString(x,H-y,t)
    else:c.drawString(x,H-y,t)
def wrap(text,font,size,width):
    lines=[]
    for paragraph in text.split('\n'):
        words=paragraph.split(' ');current=''
        for word in words:
            test=(current+' '+word).strip()
            if current and pdfmetrics.stringWidth(test,font,size)>width:lines.append(current);current=word
            else:current=test
        lines.append(current)
    return lines
def textbox(e):
    font=e['font']+('Bold' if e['bold'] else '')+('Italic' if e['italic'] else '')
    if font not in pdfmetrics.getRegisteredFontNames():font='ArialItalic' if e['italic'] else 'Arial'
    size=e['size'];lines=wrap(e['text'],font,size,e['w']-20)
    ascent=pdfmetrics.getAscent(font)*size/1000
    for i,t in enumerate(lines):txt(t,e['x']+10,e['y']+8+ascent+i*size*1.2,size,font,e['color'])
    assert 8+ascent+(len(lines)-1)*size*1.2<=e['h']+3,(e['text'],len(lines),e['h'])
def table(e):
    values=[e['headers'],*e['rows']];widths=[e['w']*v for v in e['widths']];rh=e['h']/len(values)
    for row,items in enumerate(values):
        xx=e['x'];yy=e['y']+row*rh
        for col,value in enumerate(items):
            rect(xx,yy,widths[col],rh,'#25221F' if row==0 else '#FFFFFF' if row%2 else page['background'])
            line(xx,yy+rh,xx+widths[col],yy+rh,'#D4CABC',.5)
            for li,t in enumerate(wrap(value,'ArialBold' if row==0 else 'Arial',e['font'],widths[col]-20)):
                txt(t,xx+10,yy+e['font']+7+li*e['font']*1.1,e['font'],'ArialBold' if row==0 else 'Arial','#FFFFFF' if row==0 else '#25221F')
            xx+=widths[col]
def bars(e):
    fg='#EEE7DA' if e['dark'] else '#25221F';grid='#555049' if e['dark'] else '#D9D2C7'
    maxcat=max(pdfmetrics.stringWidth(v,'Arial',23) for v in e['categories'])
    x=e['x']+maxcat+25;right=e['x']+e['w']-42;top=e['y']+18
    bottom=e['y']+e['h']-(94 if e['legend'] else 74);pw=right-x;ph=bottom-top
    maximum=e['maximum'];step=25 if maximum==100 else 60 if maximum>=300 else 40 if maximum==280 else 2
    for val in range(0,maximum+1,step):
        xx=x+pw*val/maximum;line(xx,top,xx,bottom,grid)
        txt(str(val),xx,bottom+27,20,color=fg,align='center')
    for k,idx in enumerate(reversed(range(len(e['categories'])))):
        cy=top+ph*(k+.5)/len(e['categories']);bh=ph/len(e['categories'])*.56
        txt(e['categories'][idx],x-18,cy+8,23,color=fg,align='right')
        offset=0
        for series in e['series']:
            value=series['values'][idx];color=series.get('color',series.get('colors',[fg]*len(e['categories']))[idx]);bw=pw*value/maximum
            rect(x+offset,cy-bh/2,bw,bh,color);offset+=bw
            if e['grouping']!='stacked':txt(f'{value:.1f}'.replace('.',','),x+bw+10,cy+9,25,'ArialBold',fg)
    if e['axis_title']:txt(e['axis_title'],x+pw/2,bottom+61,20,color=fg,align='center')
    if e['legend']:
        widths=[pdfmetrics.stringWidth(v['name'],'Arial',21)+40 for v in e['series']]
        xx=e['x']+(e['w']-sum(widths))/2;yy=e['y']+e['h']-8
        for series,ww in zip(e['series'],widths):
            rect(xx,yy-14,12,12,series['color']);txt(series['name'],xx+19,yy,21,color=fg);xx+=ww
def plot(e):
    x=e['x']+53;right=e['x']+e['w']-18;top=e['y']+14;bottom=e['y']+e['h']-68
    pw=right-x;ph=bottom-top;mn=e['minimum'];mx=e['maximum']
    for v in range(mn,mx+1,10):
        y=bottom-ph*(v-mn)/(mx-mn);line(x,y,right,y,'#D9D2C7');txt(str(v),x-11,y+6,19,color='#746D62',align='right')
    for idx in range(0,60,4):txt(str(idx+1),x+pw*idx/59,bottom+24,13,color='#746D62',align='center')
    for series in e['series']:
        pts=[(x+pw*i/59,bottom-ph*(v-mn)/(mx-mn)) for i,v in enumerate(series['values'])]
        for (xx,yy),(xx2,yy2) in zip(pts,pts[1:]):line(xx,yy,xx2,yy2,series['color'],2.2)
    for j,series in enumerate(e['series']):
        xx=x+pw/2-108+j*128;line(xx,bottom+51,xx+24,bottom+51,series['color'],2.2);txt(series['name'],xx+30,bottom+57,21,color='#746D62')
    c.saveState();fill('#746D62');c.setFont('Arial',18);c.translate(e['x']+9,H-(top+ph/2));c.rotate(90);c.drawCentredString(0,0,'мс');c.restoreState()

def ecdf(e):
    x=e['x']+64;right=e['x']+e['w']-22;top=e['y']+12;bottom=e['y']+e['h']-102
    width=right-x;height=bottom-top
    for value in (0,25,50,75,100):
        y=bottom-height*value/100;line(x,y,right,y,'#D9D2C7')
        txt(str(value)+'%',x-10,y+6,18,color='#746D62',align='right')
    for value in range(180,461,40):
        xx=x+width*(value-180)/280;txt(str(value),xx,bottom+24,18,color='#746D62',align='center')
    for series in e['series']:
        points=[(x+width*(xx-180)/280,bottom-height*yy/100) for xx,yy in zip(series['xValues'],series['values'])]
        for (xx,yy),(xx2,yy2) in zip(points,points[1:]):line(xx,yy,xx2,yy2,series['color'],2.3)
    txt('мс',x+width/2,bottom+53,19,color='#746D62',align='center')
    widths=[pdfmetrics.stringWidth(s['name'],'Arial',19)+39 for s in e['series']]
    xx=e['x']+(e['w']-sum(widths))/2
    for series,ww in zip(e['series'],widths):
        yy=e['y']+e['h']-9;line(xx,yy-6,xx+24,yy-6,series['color'],2.3)
        txt(series['name'],xx+30,yy,19,color='#25221F');xx+=ww

for index,page in enumerate(spec['slides'],1):
    rect(0,0,W,H,page['background']);c.bookmarkPage(str(index));c.addOutlineEntry(page['title'],str(index),level=0)
    for e in page['items']:
        if e['kind']=='text':textbox(e)
        elif e['kind']=='image':c.drawImage(str(ROOT/spec['assets'][e['key']]),e['x'],H-e['y']-e['h'],e['w'],e['h'],preserveAspectRatio=True,anchor='c',mask='auto')
        elif e['kind']=='table':table(e)
        elif e['kind']=='chart':bars(e)
        elif e['kind']=='linechart':plot(e)
        elif e['kind']=='ecdfchart':ecdf(e)
    c.showPage()
c.save();print(out)

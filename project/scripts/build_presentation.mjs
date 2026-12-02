/** Build the editable deck from docs/presentation/source.json in an Artifact Tool session. */
export function buildSlides(presentation, spec, images, indices) {
 if(spec.format==='team-native-pptx') throw new Error('The team 15-slide PPTX is authoritative. Edit docs/presentation.pptx directly; do not rebuild it with the older 12-slide template.');
 const none={style:'solid',fill:'none',width:0};
 for(const index of indices){
  const s=spec.slides[index];const slide=presentation.slides.add();slide.background.fill=s.background;
  slide.speakerNotes.text=s.notes;
  for(const e of s.items){
   const position={left:e.x,top:e.y,width:e.w,height:e.h};
   if(e.kind==='text'){
    const shape=slide.shapes.add({geometry:'textbox',position,fill:'none',line:none});
    shape.text=e.text;shape.text.style={typeface:e.font,fontSize:e.size,color:e.color,bold:e.bold,italic:e.italic};
   }else if(e.kind==='image'){
    slide.images.add({path:images[e.key],alt:e.key,fit:'contain',position});
   }else if(e.kind==='table'){
    const values=[e.headers,...e.rows];const t=slide.tables.add({rows:values.length,columns:e.headers.length,left:e.x,top:e.y,width:e.w,height:e.h,values,columnWidths:e.widths?.map(v=>v*e.w)});
    t.borders.assign({style:'solid',fill:'#D4CABC',width:.5});
    for(let y=0;y<values.length;y++)for(let x=0;x<e.headers.length;x++){
     const c=t.getCell(y,x);c.fill=y===0?'#25221F':(y%2?'#FFFFFF':s.background);
     c.text.style={typeface:'Arial',fontSize:e.font,bold:y===0,color:y===0?'#FFFFFF':'#25221F'};
    }
   }else if(e.kind==='chart'){
    const fg=e.dark?'#EEE7DA':'#25221F',grid=e.dark?'#555049':'#D9D2C7';
    const series=e.series.map(v=>({name:v.name,values:v.values,fill:v.color??v.colors?.[0]??fg,points:v.colors?.map((c,i)=>({idx:i,fill:c}))}));
    const c=slide.charts.add('bar',{position,categories:e.categories,series,hasLegend:e.legend,barOptions:{direction:'bar',grouping:e.grouping,gapWidth:e.grouping==='stacked'?85:60},chartFill:s.background,plotAreaFill:s.background,chartLine:none,plotAreaLine:none,xAxis:{textStyle:{typeface:'Arial',fontSize:23,fill:fg},line:none},yAxis:{min:0,max:e.maximum,textStyle:{typeface:'Arial',fontSize:20,fill:fg},majorGridlines:{style:'solid',fill:grid,width:.7},line:none,title:e.axis_title?{text:e.axis_title,textStyle:{typeface:'Arial',fontSize:20,fill:fg}}:undefined},legend:{position:'bottom',overlay:false,textStyle:{typeface:'Arial',fontSize:21,fill:fg}},dataLabels:e.grouping==='stacked'?{showValue:false}:{showValue:true,position:'outEnd',numberFormatCode:'0.0',textStyle:{typeface:'Arial',fontSize:25,bold:true,fill:fg}}});
   }else if(e.kind==='ecdfchart'){
    slide.charts.add('scatter',{position,series:e.series.map(v=>({name:v.name,xValues:v.xValues,values:v.values,line:{style:'solid',fill:v.color,width:2.3},marker:{symbol:'none'}})),scatterOptions:{style:'line'},hasLegend:true,legend:{position:'bottom',overlay:false,textStyle:{typeface:'Arial',fontSize:19}},chartFill:s.background,plotAreaFill:s.background,chartLine:none,plotAreaLine:none,xAxis:{min:e.minimum_x,max:e.maximum_x,title:{text:'мс',textStyle:{typeface:'Arial',fontSize:19}},textStyle:{typeface:'Arial',fontSize:18},line:none},yAxis:{min:0,max:100,numberFormatCode:'0"%"',textStyle:{typeface:'Arial',fontSize:18},majorGridlines:{style:'solid',fill:'#D9D2C7',width:.7},line:none}});
   }else if(e.kind==='linechart'){
    slide.charts.add('line',{position,categories:e.categories,series:e.series.map(v=>({name:v.name,values:v.values,line:{style:'solid',fill:v.color,width:2.4},marker:{symbol:'none'}})),lineOptions:{smooth:false},hasLegend:true,legend:{position:'bottom',textStyle:{typeface:'Arial',fontSize:21}},chartFill:s.background,plotAreaFill:s.background,chartLine:none,plotAreaLine:none,xAxis:{textStyle:{typeface:'Arial',fontSize:13},line:none},yAxis:{min:e.minimum,max:e.maximum,title:{text:'мс',textStyle:{typeface:'Arial',fontSize:20}},textStyle:{typeface:'Arial',fontSize:19},majorGridlines:{style:'solid',fill:'#D9D2C7',width:.7},line:none}});
   }
  }
 }
 return {added:indices.map(i=>i+1),total:presentation.slides.items.length};
}

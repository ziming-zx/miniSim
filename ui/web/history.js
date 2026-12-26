import {wellColor} from './pad.js'
const $=id=>document.getElementById(id)
const colors=['#53dfbe','#ffac6a','#74baff']
const fmt=v=>Number(v.toPrecision(5)).toLocaleString('en-US',{maximumSignificantDigits:5})


export function summary(data,seek){
  const well=$('well').selectedIndex-1
  const total=row=>well<0?row.reduce((a,b)=>a+b,0):row[well]
  const options=[]
  if(data.matrix_pressure && data.fracture_pressure)
    options.push(['Average pressure','MPa',['Matrix',data.matrix_pressure],['Fracture',data.fracture_pressure]])
  if(data.avg_pressure)options.push(['Average pressure','bar',['Reservoir',data.avg_pressure]])
  for(const [key,label] of Object.entries({oil:'Oil',water:'Water',gas:'Gas',injection:'Water injection',gas_injection:'Gas injection'})){
    for(const cum of [false,true]){
      const field=data[cum?'cum_'+key:key+'_rate']
      if(field)options.push([cum?'Cumulative '+label:label+' rate',cum?'Sm³':'Sm³/d',[label,field.map(total)]])
    }
  }
  const oil=data.oil_rate.map(total),water=data.water_rate.map(total)
  options.push(['Water cut','%',['Water cut',oil.map((q,i)=>q+water[i]?100*water[i]/(q+water[i]):0)]])
  if(data.gas_rate)options.push(['Producing GOR','Sm³/Sm³',['GOR',data.gas_rate.map((v,i)=>oil[i]?total(v)/oil[i]:0)]])
  if(data.bhp){
    const b=data.bhp
    const series=data.well_names.flatMap((name,i)=>well<0||i===well?[[name,b.map(v=>typeof v==='number'?v:v[i])]]:[])
    if(series.length)options.push([data.well_control?'BHP / shut connection pressure':'Bottom-hole pressure',data.graph?'MPa':'bar',...series])
  }
  const select=$('curve'), svg=$('chart'),old=select.selectedIndex
  select.replaceChildren(...options.map(([name,unit])=>new Option(name+' · '+unit)))
  select.selectedIndex=old>=0 && old<options.length?old:0
  const days=data.times, end=days.at(-1)||1, x=t=>44+214*t/end
  let series,step=days.length-1,marker
  function update(i){
    step=i
    marker.setAttribute('x1',x(days[i]))
    marker.setAttribute('x2',x(days[i]))
    $('readout').textContent='Day '+fmt(days[i])
    series.forEach(([label,values],j)=>{
      $('series').children[j].textContent=label+'  '+fmt(values[i])
    })
  }
  function plot(){
    series=options[select.selectedIndex].slice(2)
    let low=Infinity,high=-Infinity
    for(const [,values] of series)for(const v of values){low=Math.min(low,v);high=Math.max(high,v)}
    if(low===high){low-=.5;high+=.5}
    const y=v=>142-126*(v-low)/(high-low)
    let content=''
    for(let i=0;i<=3;i++){
      const v=low+(high-low)*i/3
      content+='<path stroke="#304253" d="M44 '+y(v)+'H258"/><text x="39" y="'+(y(v)+4)+'" text-anchor="end">'+Number(v.toPrecision(3))+'</text>'
    }
    content+='<text x="44" y="163">0</text><text x="258" y="163" text-anchor="end">'+fmt(end)+' days</text>'
    for(const [i,seconds] of (data.event_time||[]).entries()){
      if(well>=0 && data.event_well[i]!==data.well_names[well])continue
      const at=x(seconds/86400)
      content+='<path stroke="#ffb579" stroke-opacity=".6" stroke-dasharray="2 2" d="M'+at+' 12V142"/>'
    }
    $('series').replaceChildren()
    series.forEach(([name,values],j)=>{
      const label=document.createElement('span')
      const i=data.trajectories?data.well_names.indexOf(name):-1
      const color=i<0?colors[j%colors.length]:wellColor(i)
      label.style.color=color
      $('series').append(label)
      content+='<polyline fill="none" stroke="'+color+'" stroke-width="1" points="'+
        Array.from(values,(v,i)=>{
          const step=data.event_time && i>0 && options[select.selectedIndex][0].endsWith(' rate')
          return (step?x(days[i-1])+','+y(v)+' ':'')+x(days[i])+','+y(v)
        }).join(' ')+'"/>'
    })
    svg.innerHTML=content+'<line y1="10" y2="145" stroke="#deedfa" stroke-dasharray="3 3"/>'
    marker=svg.lastChild
    update(step)
  }
  function scrub(e){
    const pos=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse())
    const day=(pos.x-44)*end/214
    let i=0
    while(i+1<days.length && day>(days[i]+days[i+1])/2)i++
    seek(i)
  }
  svg.onpointerdown=e=>{svg.setPointerCapture(e.pointerId);scrub(e)}
  svg.onpointermove=e=>{if(e.buttons&1)scrub(e)}
  select.onchange=plot
  plot()
  return update
}

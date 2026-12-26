// Frac Studio uses SI internally. The form converts rates, BHP and time at its boundary.
const $=id=>document.getElementById(id)
const day=86400
export const wellColor=i=>['#ffe16a','#5ce4ee','#ff956b','#cb9eff','#a2ec84','#ffa8d6'][i%6]
const fracFields=[
  ['n_stages','Stages'],['clusters_per_stage','Clusters / stage'],['half_length','Half-length (m)'],
  ['height','Height (m)'],['width_m','Aperture (mm)',1000],['kf_mD','Perm (mD)'],['porosity','Porosity']
]
const wellFields=[
  ['stage_spacing','Stage pitch (m)'],['cluster_spacing','Cluster pitch (m)'],
  ['length_variation','Length ± (%)',100],['conductivity_variation','Conductivity ± (%)',100],
  ['seed','Seed'],['target_rate','Oil (m³/d)',day],['bhp_min','BHP min (MPa)',1e-6],['radius','Radius (m)']
]
function field(parent,obj,[key,label,scale=1],fallback,optional=false){
  const wrap=document.createElement('label'),el=document.createElement('input')
  wrap.append(label,el)
  parent.append(wrap)
  el.type=key==='name'?'text':'number'
  el.step='any'
  el.required=!optional
  const format=v=>el.type==='text'?v:Number((v*scale).toPrecision(12))
  if(obj[key]!=null)el.value=format(obj[key])
  if(optional)el.placeholder=fallback==null?'Auto':format(fallback)
  el.oninput=()=>{
    if(optional && !el.value)delete obj[key]
    else obj[key]=el.type==='text'?el.value:el.valueAsNumber/scale
  }
  return el
}
function draw(box,wells){
  const ctx=$('padMap').getContext('2d'),[X,Y]=box.size,[nx,ny]=box.shape
  const k=Math.min(730/X,475/Y),x0=(820-k*X)/2,y0=(560-k*Y)/2
  ctx.clearRect(0,0,820,560)
  ctx.save()
  ctx.translate(x0,y0)
  function line(x,y,u,v,color,width){
    ctx.strokeStyle=color;ctx.lineWidth=width
    ctx.beginPath();ctx.moveTo(k*x,k*y);ctx.lineTo(k*u,k*v);ctx.stroke()
  }
  for(let i=0;i<=nx;i+=Math.ceil(nx/120))line(X*i/nx,0,X*i/nx,Y,'#273949',1.6)
  for(let j=0;j<=ny;j+=Math.ceil(ny/100))line(0,Y*j/ny,X,Y*j/ny,'#273949',1.6)
  ctx.strokeStyle='#60798b';ctx.strokeRect(0,0,k*X,k*Y)
  ctx.font='21px Segoe UI';ctx.fillStyle='#9ab7ca'
  ctx.fillText('X   '+X+' m',0,-12);ctx.fillText('Y   '+Y+' m',0,k*Y+29)
  wells.forEach(({name,x,end,y,clusters},i)=>{
    const color=wellColor(i)
    line(x,y,end,y,color,6)
    for(const [a,h] of clusters){
      line(a,y-h,a,y+h,color,3)
      ctx.fillStyle='white';ctx.beginPath();ctx.arc(k*a,k*y,4.8,0,Math.PI*2);ctx.fill()
    }
    ctx.fillStyle=color;ctx.fillText(name,x*k,k*y-11)
  })
  ctx.restore()
}

export function installPad(api,build){
  const dialog=document.createElement('dialog')
  dialog.id='padEditor'
  dialog.innerHTML=`<form id="padForm">
    <div class="padHead"><b>Frac Studio</b> Parallel horizontal wells
      <button type="button" id="padClose">Cancel</button></div>
    <div class="padBody">
      <div id="padInputs">
        <h3>Reservoir</h3><label>Primary fracture representation
        <select id="padMethod"><option value="lgr">DPDK + local grid refinement</option>
          <option value="dpdk">DPDK</option></select></label><div id="padBox" class="fields"></div>
        <h3>Well layout</h3>
        <div class="fields">
          <label>Well count<input id="padCount" type="number" min="1" required></label>
          <label>Spacing (m)<input id="padSpace" type="number" min="0.001" step="any" required></label>
          <button type="button" id="padArrange">Center &amp; space</button>
        </div>
        <p>Apply spacing to update Y. Uncheck a well to omit it and its events. Layers start at 1.</p>
        <div id="padWells"></div>
        <h3>Schedule</h3><div class="fields" id="padDuration"></div>
        <div id="padEvents"></div><button type="button" id="padAdd">+ Add event</button>
        <details><summary>Shared fracture &amp; well defaults</summary><div class="fields" id="padDefaults"></div></details>
        <details><summary>Advanced settings · SI</summary>
          <p>Rock properties, refinement, natural and induced fractures, fluids and time steps. Apply edits before building.</p>
          <textarea id="padExtra" rows="12" spellcheck="false"></textarea>
          <button type="button" id="padApply">Apply settings</button>
        </details>
      </div>
      <div class="padSide">
        <h3>Plan view · snapped clusters</h3>
        <canvas id="padMap" width="820" height="560"></canvas>
        <div id="padLegend"></div>
        <p id="padNote" role="status"></p>
      </div>
    </div>
    <div class="padFoot"><label>New case<input id="padName" required pattern="[A-Za-z][A-Za-z0-9_\\-]{0,50}"></label>
      <span>miniSim deck and graph</span><button id="padBuild">Build &amp; open</button></div>
  </form>`
  document.body.append(dialog)
  const form=$('padForm')
  let c,seq=0,timer,advanced=false,spacingChanged=false
  const note=(text,error=false)=>{
    $('padNote').textContent=text
    $('padNote').classList.toggle('error',error)
  }
  function config(){
    const cfg=structuredClone(c)
    cfg.well.events=cfg.well.events.filter(e=>!cfg.wells.some(w=>w.active===false && w.name===e.well))
      .sort((a,b)=>a.time-b.time)
    return cfg
  }
  function refresh(){
    const ticket=++seq
    clearTimeout(timer)
    $('padBuild').disabled=true
    $('padMap').style.opacity=.28
    timer=setTimeout(async()=>{
      try{
        if(advanced)throw Error('Apply the advanced settings to continue.')
        if(!form.checkValidity())throw Error('Check required fields and case name.')
        if(spacingChanged||+$('padCount').value!==c.wells.length)throw Error('Click Center & space to apply the new count or spacing.')
        const wells=await api.pad_preview(config())
        if(ticket!==seq)return
        draw(c.box,wells)
        $('padMap').style.opacity=1
        $('padLegend').replaceChildren(...wells.map((w,i)=>{
          const tag=document.createElement('div')
          tag.style.color=wellColor(i)
          tag.textContent=w.name+'   ·   '+Number((w.end-w.x).toFixed(2))+' m   ·   '+w.clusters.length+' clusters'
          return tag
        }))
        note(wells.length+' producers  /  '+wells.reduce((n,w)=>n+w.clusters.length,0)+' clusters  /  '+c.main.method.toUpperCase())
        $('padBuild').disabled=false
      }catch(e){if(ticket===seq)note(e.message,true)}
    },200)
  }
  function events(){
    const list=$('padEvents')
    list.replaceChildren()
    c.well.events.forEach((event,i)=>{
      const row=document.createElement('div')
      row.className='fields event'
      field(row,event,['time','Day',1/day])
      function choose(label,key,options){
        const wrap=document.createElement('label'),el=document.createElement('select')
        wrap.append(label,el);row.append(wrap)
        options.forEach(name=>el.add(new Option(name,name)))
        el.value=event[key];el.required=true
        el.onchange=()=>{
          event[key]=el.value
          if(key==='action'){
            delete event.value
            if(el.value==='RATE')event.value=c.well.target_rate
            if(el.value==='BHP')event.value=c.well.bhp_min
            events()
          }
          refresh()
        }
      }
      choose('Well','well',c.wells.map(w=>w.name))
      choose('Control','action',['SHUT','OPEN','RATE','BHP'])
      if('value' in event)field(row,event,event.action==='RATE'?['value','m³/d',day]:['value','MPa',1e-6])
      const del=document.createElement('button')
      del.type='button';del.textContent='×';del.title='Remove event'
      del.onclick=()=>{c.well.events.splice(i,1);events();refresh()}
      row.append(del);list.append(row)
    })
  }
  function rows(){
    const list=$('padWells')
    list.replaceChildren()
    for(const w of c.wells){
      const card=document.createElement('div'),line=document.createElement('div')
      card.className='padCard';line.className='fields lateral'
      const on=document.createElement('input')
      on.type='checkbox';on.title='Include well';on.checked=w.active!==false
      on.onchange=()=>{w.active=on.checked}
      line.append(on)
      let old=w.name
      field(line,w,['name','Well']).onchange=()=>{
        for(const ev of c.well.events)if(ev.well===old)ev.well=w.name
        old=w.name;events();refresh()
      }
      for(const pair of [['x_start','Start X'],['y','Y (m)'],['length','Length'],['layer','Layer']])field(line,w,pair)
      card.append(line)
      const details=document.createElement('details')
      details.innerHTML='<summary>Fractures & controls</summary><p>Leave blank to inherit shared settings or use automatic spacing.</p><div class="fields"></div>'
      const grid=details.lastChild
      w.main??={}
      for(const f of fracFields)field(grid,w.main,f,c.main[f[0]],true)
      if(w.main.conductivity!=null||c.main.conductivity!=null)
        field(grid,w.main,['conductivity','Override k·w (mD·m)',1/9.869233e-16],c.main.conductivity,true)
      for(const f of wellFields)field(grid,w,f,c.well[f[0]],true)
      card.append(details);list.append(card)
    }
    events()
  }
  $('padSpace').oninput=()=>{spacingChanged=true}
  $('padArrange').onclick=()=>{
    const n=+$('padCount').value,d=+$('padSpace').value
    if(!Number.isInteger(n)||n<1||d<=0||(n-1)*d>=c.box.size[1])return note('Check count and spacing against the Y extent.',true)
    if(n<c.wells.length && !confirm('Remove trailing wells and their events?'))return
    const removed=c.wells.splice(n).map(w=>w.name)
    c.well.events=c.well.events.filter(e=>!removed.includes(e.well))
    while(c.wells.length<n){
      const {x_start,length,layer}=c.wells[0]
      let j=c.wells.length+1
      while(c.wells.some(w=>w.name.toUpperCase()==='H'+j))j++
      c.wells.push({name:'H'+j,x_start,length,layer})
    }
    spacingChanged=false
    c.wells.forEach((w,i)=>w.y=c.box.size[1]/2+(i-(n-1)/2)*d)
    rows();refresh()
  }
  $('padAdd').onclick=()=>{
    c.well.events.push({time:0,well:c.wells[0].name,action:'SHUT'})
    events();refresh()
  }
  $('padExtra').oninput=()=>{advanced=true}
  $('padApply').onclick=()=>{
    try{
      const extra=JSON.parse($('padExtra').value)
      const {rock,timestep,...rest}=extra
      for(const k of ['lgr','natural','induced','pvt','scal_regions','sw_frac'])if(k in rest)c[k]=rest[k]
      for(const k of ['top','por_m','kx_m','ky_m','kz_m','block_lengths','layer_k_scale'])
        if(k in rock)c.box[k]=rock[k]
      for(const k of ['report_steps','dt_init','dt_max'])if(k in timestep)c.well[k]=timestep[k]
      advanced=false;refresh()
    }catch(e){note(e.message,true)}
  }
  $('pad').onclick=async()=>{
    try{
      c=await api.pad_template()
      spacingChanged=false
      advanced=false
      const {box,well,main,wells,...rest}=c
      const {shape,size,...rock}=box
      const {duration,events:ev,radius,bhp_min,target_rate,...timestep}=well
      $('padExtra').value=JSON.stringify({rock,timestep,...rest},null,2)
      const base='Parallel_'+wells.length+'W'
      const existing=new Set(Array.from($('library').options,o=>o.value.toLowerCase()))
      let title=base
      for(let i=2;existing.has(title.toLowerCase());i++)title=base+'_'+i
      $('padName').value=title
      $('padMethod').value=main.method
      $('padMethod').onchange=()=>{main.method=$('padMethod').value;refresh()}
      $('padCount').value=wells.length
      $('padSpace').value=Math.abs(wells[1]?.y-wells[0].y)||size[1]/(wells.length+1)
      const grid=$('padBox'),defaults=$('padDefaults')
      grid.replaceChildren();defaults.replaceChildren();$('padDuration').replaceChildren()
      for(let i=0;i<3;i++)field(grid,size,[i,'XYZ'[i]+' (m)'])
      for(let i=0;i<3;i++)field(grid,shape,[i,'N'+'IJK'[i]])
      for(const f of fracFields)field(defaults,main,f).onchange=rows
      if(main.conductivity!=null)field(defaults,main,['conductivity','Override k·w (mD·m)',1/9.869233e-16],null,true).onchange=rows
      for(const f of wellFields.slice(-3))field(defaults,well,f).onchange=rows
      field($('padDuration'),well,['duration','Duration (d)',1/day])
      rows();dialog.showModal();refresh()
    }catch(e){$('status').textContent=e.message}
  }
  dialog.oncancel=e=>{if(form.inert)e.preventDefault()}
  $('padClose').onclick=()=>dialog.close()
  form.oninput=refresh
  form.onsubmit=async e=>{
    e.preventDefault()
    if($('padBuild').disabled)return
    form.inert=true;note('Building the shared grid…')
    try{
      await build($('padName').value,config(),()=>dialog.close())
      if(dialog.open)note($('status').textContent,true)
    }finally{form.inert=false}
  }
}

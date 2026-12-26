import {surface,surfaceMaterial} from './surface.js'
import {knife} from './knife.js'
import {wellColor,installPad} from './pad.js'
import {graphGrid} from './graph.js'
import {decodeArrays,unpack} from './transport.js'
import {summary} from './history.js'
import * as T from 'three'
import {OrbitControls} from './vendor/OrbitControls.js'

const $ = id => document.getElementById(id)
const view = $('view'), time = $('time'), property = $('property')
const scene = new T.Scene(), camera = new T.PerspectiveCamera(38,1,.01,1000)
const renderer = new T.WebGLRenderer({antialias:true,alpha:true})
renderer.setPixelRatio(Math.min(devicePixelRatio,2))
view.append(renderer.domElement)
const orbit = new OrbitControls(camera,renderer.domElement)
const colors = ['#3959cb','#259edb','#32d4ae','#ffdc64','#f46045']
$('scale').style.background = 'linear-gradient(to right,'+colors.join(',')+')'
const palette = colors.map(c=>new T.Color(c))
let data, mesh, positions, cuts, low, high, timer, labels=[], heights
let spacing,visible,grid
let overlays=[],updateChart,medium='all'
let autoZ=1
const mediaColors=['#609edb','#35d5bd','#ff7849'].map(c=>new T.Color(c))
const accepts=[()=>true,d=>d===0,d=>d!==0,d=>d===2]
const axis=$('axes').getContext('2d')
const directions=[
  ['X','#ff797b',new T.Vector3(1,0,0)],
  ['Y','#60db9e',new T.Vector3(0,0,1)],
  ['Z','#6faaff',new T.Vector3(0,-1,0)]
]
function drawAxes(){
  axis.setTransform(2,0,0,2,104,104)
  axis.clearRect(-52,-52,104,104)
  axis.font='bold 12px Segoe UI'
  axis.textAlign='center'
  axis.textBaseline='middle'
  const markers=[]
  for(const [label,color,dir] of directions){
    const v=dir.clone().transformDirection(camera.matrixWorldInverse)
    const x=v.x,y=-v.y
    axis.strokeStyle=axis.fillStyle=color
    axis.lineWidth=2
    axis.beginPath()
    axis.moveTo(0,0)
    axis.lineTo(x*31,y*31)
    axis.stroke()
    axis.beginPath()
    axis.arc(x*31,y*31,3,0,Math.PI*2)
    axis.fill()
    markers.push({label,color,x:x*42,y:y*42})
  }
  for(const [i,mark] of markers.entries()){
    const {label,color,x,y}=mark
    let offset=0
    for(let j=0;j<markers.length;j++){
      const other=markers[j]
      if(i!==j && Math.hypot(x-other.x,y-other.y)<16)offset=i<j?-9:9
    }
    const tx=x+(Math.abs(y)>Math.abs(x)?offset:0)
    const ty=y+(Math.abs(y)>Math.abs(x)?0:offset)
    axis.fillStyle=color
    axis.strokeStyle='#101923'
    axis.lineWidth=3
    axis.strokeText(label,tx,ty)
    axis.fillText(label,tx,ty)
  }
}
const sight=new T.Raycaster()
function draw(){
  renderer.render(scene,camera)
  drawAxes()
  for(const [el,anchor] of labels){
    const pos=anchor.clone().multiply(scene.scale)
    const v=pos.clone().project(camera)
    el.style.left=(v.x+1)*50+'%'
    el.style.top=(1-v.y)*50+'%'
    el.hidden=Math.abs(v.z)>1 || (data.graph && !$('wellLayer').checked)
    if(!el.hidden && mesh.visible && !mesh.material.transparent && camera.position.y<pos.y){
      sight.setFromCamera(v,camera)
      sight.far=camera.position.distanceTo(pos)
      el.hidden=sight.intersectObject(mesh,false).length>0
    }
  }
}
function fit(){
  orbit.target.set(0,0,0)
  if(data?.graph){
    const d=new T.Vector3(.78,.57,1).normalize()
    const right=new T.Vector3().crossVectors(camera.up,d).normalize()
    const up=new T.Vector3().crossVectors(d,right)
    const tangent=Math.tan(camera.fov*Math.PI/360)
    let distance=0
    for(const corner of grid.extremes){
      const p=corner.clone().multiply(scene.scale)
      const halfHeight=Math.max(Math.abs(p.dot(up))/.76,Math.abs(p.dot(right))/camera.aspect/.88)
      distance=Math.max(distance,p.dot(d)+halfHeight/tangent)
    }
    camera.position.copy(d).multiplyScalar(distance)
  }else{
    camera.position.set(1.1,1.25,1.5).multiplyScalar(Math.max(1,1/camera.aspect))
    if(scene.scale.y>1){
      const bounds=new T.Box3().setFromObject(scene)
      const radius=Math.max(bounds.min.length(),bounds.max.length())
      const distance=radius/Math.sin(T.MathUtils.degToRad(camera.fov/2))*Math.max(1,1/camera.aspect)
      if(distance>camera.position.length())camera.position.setLength(distance)
    }
  }
  orbit.update()
  draw()
}
orbit.addEventListener('change',draw)
$('reset').onclick=fit
function verticalScale(value){
  // The original automatic exaggeration is already baked into model coordinates.
  // Three.js Y represents reservoir depth. Scaling the scene keeps all mesh buffers intact.
  scene.scale.y=value/autoZ
  $('zScale').value=value
  $('zValue').textContent=Number(value.toFixed(2))+'×'
  $('zActual').setAttribute('aria-pressed',value===1)
  $('zAuto').setAttribute('aria-pressed',value===autoZ)
  if(data.graph)grid.rescale()
  draw()
}
$('zScale').oninput=()=>verticalScale($('zScale').valueAsNumber)
$('zActual').onclick=()=>verticalScale(1)
$('zAuto').onclick=()=>verticalScale(autoZ)
new ResizeObserver(()=>{
  renderer.setSize(view.clientWidth,view.clientHeight)
  camera.aspect=view.clientWidth/view.clientHeight
  camera.updateProjectionMatrix()
  draw()
}).observe(view)
fit()

function stop(){
  clearInterval(timer)
  timer=null
  $('play').textContent='Play'
}
$('play').onclick=()=>{
  if(timer || !data) return stop()
  if(time.value===time.max) time.value=0
  paint()
  $('play').textContent='Pause'
  timer=setInterval(()=>{
    time.value=Number(time.value)+1
    paint()
    if(time.value===time.max) stop()
  },150)
}
time.oninput=()=>{stop();paint()}
function report(){
  if(data.solved===false)return
  const step=Number(time.value), well=$('well').selectedIndex-1
  if(data.well_control){
    const states=data.well_control[step].map((mode,i)=>
      data.well_names[i]+' '+(data.well_limited?.[step][i]?'BHP limit':mode))
    const state=$('controlState')
    state.title=states.join(' · ')
    state.textContent=well>=0?states[well]:states.length<=2?state.title:
      data.well_control[step].filter(v=>v==='SHUT').length+' shut / '+states.length
  }
  const cumulative=$('mode').selectedIndex===1
  const values={}
  const fields=['oil','water','injection']
  if(data.gas_rate)fields.push('gas','free_gas','gas_injection')
  for(const phase of fields){
    const row=data[cumulative?'cum_'+phase:phase+'_rate'][step]
    const v=well<0?row.reduce((a,b)=>a+b,0):row[well]
    values[phase]=v
    $(phase).textContent=v.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2})
  }
  for(const el of document.querySelectorAll('.gas'))el.hidden=!data.gas_rate
  if(data.gas_rate){
    $('gor').parentElement.hidden=cumulative
    $('gor').textContent=values.oil?(values.gas/values.oil).toFixed(1):'—'
  }
  const total=values.oil+values.water
  $('cut').textContent=total?(100*values.water/total).toFixed(1)+'%':'—'
  $('cut').parentElement.hidden=cumulative
}
$('mode').onchange=report
$('well').onchange=()=>{report();chart()}
function chart(){
  if(data.solved===false)return
  updateChart=summary(data,i=>{time.value=i;time.oninput()})
  updateChart(Number(time.value))
}
function toggleCharts(on){
  $('history').hidden=!on
  $('charts').textContent=on?'3D Model':'2D Results'
  $('charts').setAttribute('aria-pressed',on)
  for(const id of ['zControl','property','reset','sectionBar'])$(id).hidden=on
}
$('charts').onclick=()=>toggleCharts($('history').hidden)
function paint(){
  if(!data)return
  report()
  const step=Number(time.value), field=data[property.value]
  if(updateChart)updateChart(step)
  if(!field)return
  const dynamic=Array.isArray(field[0]) || ArrayBuffer.isView(field[0])
  const values=dynamic?field[step]:field
  $('day').textContent=data.solved===false?'Static model':'Day '+data.times[step].toFixed(2)
  if(low===undefined)return
  for(const part of [mesh,...overlays]){
    if(part.geometry.userData.painted===values)continue
    paintFaces(part,values)
    part.geometry.userData.painted=values
  }
  draw()
}
function paintFaces(part,values){
  const {owners}=part.geometry.userData
  const colors=part.geometry.attributes.color
  const color=new T.Color(),rgb=colors.array
  const domain=property.value==='domain'
  for(let f=0;f<owners.length;f++){
    const t=low===high?2:4*(values[owners[f]]-low)/(high-low)
    const a=Math.min(3,Math.floor(t))
    if(domain && data.mainWell && values[owners[f]]===2)color.set(wellColor(data.mainWell[data.host[owners[f]]]))
    else if(domain)color.copy(mediaColors[values[owners[f]]])
    else color.copy(palette[a]).lerp(palette[a+1],t-a)
    const p=f*12
    for(let k=p;k<p+12;k+=3){
      rgb[k]=color.r;rgb[k+1]=color.g;rgb[k+2]=color.b
    }
  }
  colors.needsUpdate=true
}

function styleSurface(){
  const fill=$('fill').checked, lines=$('lines').checked
  const alpha=1-Number($('alpha').value)/100
  $('pct').textContent=$('alpha').value+'%'
  $('legend').hidden=!fill || alpha===0
  for(const part of [mesh,...overlays]){
    let opacity=alpha
    if(overlays.length && part===overlays[1])opacity=1-(1-alpha)**11
    if(overlays.length && part===overlays[0])opacity=alpha*alpha
    setStyle(part,fill,lines,opacity)
  }
  draw()
}
function setStyle(part,fill,lines,alpha){
  const mat=part.material
  mat.uniforms.fill.value=fill && alpha>0
  mat.uniforms.lines.value=lines
  mat.uniforms.alpha.value=alpha
  part.visible=mat.uniforms.fill.value || lines
  const transparent=!fill || alpha<1
  if(mat.transparent!==transparent){
    mat.transparent=transparent
    mat.depthWrite=!transparent
    mat.needsUpdate=true
  }
}
for(const key of ['alpha','fill','lines'])$(key).oninput=styleSurface

function rebuild(planes,validate=false){
  const [nx,ny]=data.shape, [i,j,k]=cuts.map(s=>Number(s.value))
  const mask=new Uint8Array(positions.length)
  let count=0,before=0,changed=!visible
  const active=accepts[$('domain').selectedIndex]
  for(let c=0;c<positions.length;c++){
    const id=grid?grid.ids[c]:c
    if((!data.graph || active(data.domain[c])) && id%nx<i && Math.floor(id/nx)%ny<j && Math.floor(id/(nx*ny))<k){
      let n=0
      while(n<planes.length && planes[n].distanceToPoint(positions[c])>=0)n++
      if(n>=planes.length-1)before++
      if(n===planes.length){mask[c]=1;count++}
    }
    if(!changed && visible[c]!==mask[c])changed=true
  }
  if(validate && (!count || count===before))return false
  if(data.graph)grid.clip(planes,[i,j,k])
  if(changed){
    visible=mask
    mesh.geometry.dispose()
    if(data.graph){
      mesh.geometry=grid.surface(mask,medium==='all'?'matrix':medium)
      overlays.forEach((part,i)=>{
        part.geometry.dispose()
        part.geometry=grid.surface(mask,i?'main':'secondary')
      })
    }else mesh.geometry=surface(data.shape,spacing,heights,mask,grid)
    paint()
  }else if(data.graph)draw()
  return true
}
const cutter=knife(renderer.domElement,camera,orbit,rebuild,()=>{
  for(const slider of cuts){
    slider.value=slider.max
    slider.previousElementSibling.textContent=slider.previousElementSibling.textContent[0]+' '+slider.value
  }
},scene.scale)
const ranges=new WeakMap()
function range(rows,active){
  low=Infinity;high=-Infinity
  for(const row of rows){
    for(let i=0;i<row.length;i++){
      if(active && !active(data.domain[i]))continue
      const v=row[i]
      low=Math.min(low,v);high=Math.max(high,v)
    }
  }
}
function select(){
  const values=data[property.value]
  if(!values)return
  const rows=Array.isArray(values[0])||ArrayBuffer.isView(values[0])?values:[values]
  const region=data.graph?$('domain').selectedIndex:0
  if(!ranges.has(values))ranges.set(values,[])
  const cached=ranges.get(values)
  if(!cached[region]){
    range(rows,region?accepts[region]:null)
    cached[region]=[low,high]
  }
  ;[low,high]=cached[region]
  $('unit').textContent=data.property_names[property.selectedIndex]+' · '+data.property_units[property.selectedIndex]
  $('ticks').replaceChildren(...[low,(low+high)/2,high].map(v=>{
    const el=document.createElement('span')
    el.textContent=Number(v.toPrecision(5))
    return el
  }))
  const discrete=property.value==='phase_state'
  $('scale').style.background=discrete?
    'linear-gradient(to right,#3959cb 50%,#f46045 50%)':
    'linear-gradient(to right,'+colors.join(',')+')'
  if(discrete){
    low=0;high=1
    $('ticks').firstChild.textContent='No free gas'
    $('ticks').children[1].textContent=''
    $('ticks').lastChild.textContent='Saturated'
  }
  $('scale').style.opacity=low===high?0:1
  if(property.value==='domain'){
    $('scale').style.background='linear-gradient(to right,#609edb 33%,#35d5bd 33% 67%,#ff7849 67%)'
    if(data.mainWell){
      const n=data.well_names.length
      const stripes=data.well_names.map((_,i)=>wellColor(i)+' '+(67+33*i/n)+'% '+(67+33*(i+1)/n)+'%')
      $('scale').style.background='linear-gradient(to right,#609edb 33%,#35d5bd 33% 67%,'+stripes.join(',')+')'
    }
    $('scale').style.opacity=1
    ;['Matrix','Secondary',data.mainWell?'Main by well':'Main'].forEach((s,i)=>$('ticks').children[i].textContent=s)
  }
  paint()
}
property.onchange=async()=>{
  const current=data,key=property.value
  if(!current.graph || current[key])return select()
  stop()
  property.disabled=true
  $('status').textContent='Loading '+property.selectedOptions[0].text+'…'
  try{
    const values=await unpack(await window.pywebview.api.field(current.token,key))
    if(current!==data)return
    current[key]=current.times.map((_,i)=>values.subarray(i*current.nodes,(i+1)*current.nodes))
    $('status').textContent='Results loaded'
    select()
  }catch(e){
    if(current!==data)return
    $('status').textContent=e.message
    property.value='domain'
    select()
  }finally{if(current===data)property.disabled=false}
}

function setMedium(){
  medium=$('domain').value
  for(const obj of overlays){
    obj.geometry.dispose()
    obj.material.dispose()
    scene.remove(obj)
  }
  overlays=[]
  if(medium==='all'){
    for(let i=0;i<2;i++){
      const part=new T.Mesh(new T.BufferGeometry(),surfaceMaterial())
      part.frustumCulled=false
      part.renderOrder=i?-1:-2
      overlays.push(part)
      scene.add(part)
    }
  }
  $('alpha').value=medium==='all'?52:0
  visible=null
  low=undefined
  cutter.refresh()
  styleSurface()
  select()
}
$('domain').onchange=setMedium
$('dfn').onchange=$('wellLayer').onchange=()=>{grid.layers();draw()}

function show(result){
  if(!result)return
  stop()
  cutter.clear()
  visible=null
  $('alpha').value=0
  $('fill').checked=true
  $('lines').checked=!!result[1].graph || result[1].solved===false
  data=result[1]
  updateChart=null
  overlays=[]
  $('medium').hidden=!data.graph
  renderer.localClippingEnabled=!!data.graph
  $('tools').hidden=false
  scene.traverse(obj=>{
    if(obj===scene)return
    obj.dispose?.()
    obj.geometry?.dispose()
    obj.material?.dispose()
  })
  scene.clear()
  scene.scale.y=1
  labels=[]
  $('labels').replaceChildren()
  $('source').textContent=result[0]+(data.graph || data.black || data.sg?' | Black oil':' | Oil / water')
  $('well').replaceChildren(new Option('All wells'),...data.well_names.map(name=>new Option(name)))
  $('controlState').hidden=!data.well_control
  $('report').hidden=data.solved===false
  for(const el of [property,time,$('reset'),$('play')])el.disabled=false
  property.replaceChildren(...data.property_keys.map((key,i)=>new Option(data.property_names[i],key)))
  property.value=data.graph?'domain':data.solved===false?'por':'sw'
  time.max=data.times.length-1
  time.value=time.max
  toggleCharts(false)
  $('charts').disabled=data.solved===false
  time.disabled=$('play').disabled=data.solved===false
  $('curve').replaceChildren()
  chart()
  $('slices').textContent='Show through'
  cuts=data.shape.map((n,a)=>{
    const el=document.createElement('input'), label=document.createElement('span')
    el.type='range';el.min=1;el.max=n;el.value=n
    const update=()=>label.textContent='IJK'[a]+' '+el.value
    update()
    el.oninput=()=>{update();cutter.refresh()}
    $('slices').append(label,el)
    return el
  })
  const [x,y,z]=data.size.map((v,i)=>v*data.shape[i])
  const length=Math.max(x,y,z), exaggeration=Math.min(5,Math.max(1,.25*length/z))
  autoZ=exaggeration
  $('zControl').hidden=false
  $('title').textContent=data.shape.join(' × ')
  mesh=new T.Mesh(new T.BufferGeometry(),surfaceMaterial())
  mesh.frustumCulled=false
  scene.add(mesh)
  if(data.graph){
    $('title').textContent+=' · '+data.nodes.toLocaleString('en-US')+' active'
    $('domain').value=data.trajectories?'main':'all'
    $('domain').options[3].text='Main frac '+data.method.toUpperCase()
    $('dfn').checked=!!data.dfn.length
    $('dfn').disabled=!data.dfn.length
    $('wellLayer').checked=true
    grid=graphGrid(data,length,exaggeration,scene)
    if(data.trajectories)grid.anchors.forEach((point,w)=>{
      const el=document.createElement('div')
      el.textContent=data.well_names[w]
      el.style.color=wellColor(w)
      $('labels').append(el)
      labels.push([el,point])
    })
    positions=grid.positions

    setMedium()
    verticalScale(autoZ)
    fit()
    return
  }
  const [dx,dy,dz]=data.size.map(v=>v/length)
  heights=(data.layer_dz || Array(data.shape[2]).fill(data.size[2])).map(h=>h/data.size[2])
  const mid=data.active_ids?z/2:data.xyz[0][2]+(z-data.size[2]*heights[0])/2
  positions=data.xyz.map(([i,j,k])=>new T.Vector3((i-x/2)/length,(mid-k)*exaggeration/length,(j-y/2)/length))
  grid=null
  if(data.active_ids){
    const index=new Int32Array(data.shape.reduce((a,b)=>a*b))
    data.active_ids.forEach((id,c)=>index[id]=c)
    const vertices=data.corners.map(cell=>cell.map(([i,j,k])=>
      [(i-x/2)/length,(mid-k)*exaggeration/length,(j-y/2)/length]))
    grid={index,ids:data.active_ids,vertices}
    $('title').textContent+=' · '+positions.length.toLocaleString('en-US')+' active'
  }
  spacing=[dx,dy]
  heights=heights.map(h=>h*dz*exaggeration)
  data.well_cells.forEach(([first,last],w)=>{
    const point=positions[first].clone()
    point.y=z*exaggeration/(2*length)+.13
    const bottom=grid?Math.min(...grid.vertices[last].map(v=>v[1])):
      positions[last].y-heights[Math.floor(last/(data.shape[0]*data.shape[1]))]/2
    const h=point.y-bottom
    const kind=data.well_types[w]
    const color=kind==='GINJ'?'#d99bff':kind==='PROD'?'#ffc275':'#71efff'
    const line=new T.Mesh(new T.CylinderGeometry(.004,.004,h,12),
                           new T.MeshBasicMaterial({color}))
    line.position.copy(point);line.position.y-=h/2
    scene.add(line)
    const el=document.createElement('div')
    el.style.color=color
    el.textContent=data.well_names[w]
    $('labels').append(el)
    labels.push([el,point])
  })
  low=undefined
  cutter.refresh()
  styleSurface()
  select()
  verticalScale(autoZ)
  fit()
}


let reference=false
let original='',eol='\n',dirty=false
function contents(){
  return Array.from($('editor').querySelectorAll('textarea'),box=>{
    if(box.value===box.initial)return box.raw
    return box.value.replace(/\n/g,eol)
  }).reduce((a,b)=>a+(a && b && !/[\r\n]$/.test(a)?eol:'')+b,'')
}
function compatible(){
  const text=contents()
  const restricted=!/^\s*BLACK_OIL\b/im.test(text)||/^\s*EXPORT_GNN\s+TRUE\b/im.test(text)
  for(const option of $('solver').options)
    option.disabled=restricted && !['default','direct'].includes(option.value)
  if($('solver').selectedOptions[0]?.disabled)$('solver').value='default'
}
function changed(){
  dirty=contents()!==original
  compatible()
  $('status').textContent='Deck changed · Run to update results'
}
function edit(deck){
  if(!deck)return
  stop()
  $('filename').textContent=deck[0]
  $('library').value=''
  original=deck[1]
  dirty=false
  eol=original.match(/\r?\n/)?.[0]||'\n'
  $('model').textContent=/BLACK_OIL/i.test(original)?'BLACK OIL':'OIL / WATER'
  $('editor').replaceChildren()
  $('editor').scrollTop=0
  const blocks=original.split(/(?=^[ \t]*\*[a-zA-Z_])/m)
  for(const raw of blocks){
    const name=raw.match(/^[ \t]*\*(\w+)/)?.[1]||'Comments'
    const group=document.createElement('details'),title=document.createElement('summary')
    const box=document.createElement('textarea')
    title.textContent=name
    group.open=['GRID','PROPERTIES','SCHEDULE'].includes(name.toUpperCase())
    box.dataset.name=name
    box.setAttribute('aria-label',name+' keyword')
    box.raw=raw
    box.value=raw
    box.initial=box.value
    box.rows=Math.min(10,box.value.trimEnd().split('\n').length+1)
    box.spellcheck=false
    box.oninput=changed
    group.append(title,box)
    $('editor').append(group)
  }
  compatible()
}
async function action(fn){
  const buttons=['pad','run','open','load','library','save','copy','solver','attach'].map($)
  buttons.forEach(b=>b.disabled=true)
  $('editor').inert=true
  $('progress').value=0
  $('status').textContent='Ready'
  try{await fn()}catch(e){$('status').textContent=e.message}
  finally{
    $('editor').inert=false
    buttons.forEach(b=>b.disabled=false)
    for(const id of ['save','copy','run','solver'])$(id).disabled=reference || !$('editor').childElementCount
  }
}
async function init(){
  const api=window.pywebview.api
  const discard=()=>!dirty||confirm('Discard unsaved deck changes?')
  async function open(item){
    if(!item)return
    await decodeArrays(item[1])
    if(item[1]?.deck){
      reference=!!item[1].reference
      edit(item[1].deck)
      if(reference)$('model').textContent=item[1].graph||item[1].sg?'BLACK OIL':'OIL / WATER'
      for(const box of $('editor').querySelectorAll('textarea'))box.readOnly=reference
      $('library').value=item[1].graph?item[0]:item[1].deck[0]
    }
    if(item[1]?.graph){
      show(item)
      $('status').textContent=data.reference?'Reference loaded · External schedule · View only':data.stale?'Loaded archived model · Deck differs · Rerun to update':
        data.solved?'Results loaded':'Static grid · Ready to run'
    }else{
      show(item)
      $('status').textContent=data.reference?'Results loaded · No matching deck':data.solved===false?'Deck loaded · Initial grid · Ready to run':'Results loaded'
    }
  }
  installPad(api,async(name,config,complete)=>{
    if(!discard())return
    await action(async()=>{
      const item=await api.build_pad(name,config)
      $('library').add(new Option(name,name))
      await open(item)
      complete()
    })
  })
  $('library').onchange=()=>action(async()=>{
    const name=$('library').value
    if(!name || !discard())return
    $('status').textContent='Opening '+name+'…'
    await open(await api.deck(false,name))
  })
  $('open').onclick=()=>action(async()=>{if(discard())await open(await api.deck(true))})
  $('load').onclick=()=>action(async()=>{if(discard())await open(await api.results(true))})
  for(const id of ['save','copy'])$(id).onclick=()=>action(async()=>{
    const saved=await api.save(contents(),id==='copy')
    if(saved){edit(saved);$('status').textContent='Saved '+saved[0]+' · Run to update results'}
  })
  $('attach').onclick=()=>action(async()=>{
    const item=await api.attach()
    if(!item)return
    const [name,layer]=item
    await decodeArrays(layer)
    $('dfn').disabled=false
    $('dfn').checked=true
    grid.replacePlanes(layer)
    draw()
    const text=contents()
    if(/^\s*GRAPH\s+/im.test(text)){
      const value='FILE "'+name.replaceAll('\\','/')+'"'
      const next=/^[ \t]*FILE[ \t]+/im.test(text)?text.replace(/^[ \t]*FILE[ \t]+[^\r\n]*/im,()=>value):
        text+eol+'*DFN'+eol+value+eol
      const saved=original
      edit([$('filename').textContent,next])
      original=saved
      changed()
    }
    $('status').textContent='Loaded '+layer.induced.length+' DFN planes · Display only'
  })
  $('run').onclick=()=>action(async()=>{
    stop()
    $('status').textContent='Running simulation…'
    let busy=true
    const poll=setInterval(async()=>{
      const [fraction,message]=await api.status()
      if(busy){$('progress').value=fraction;$('status').textContent=message}
    },300)
    try{
      const result=await api.simulate(contents(),$('solver').value)
      await open(result)
      const r=data.runInfo
      $('status').textContent=r.linear_solver+' · '+r.runtime.toFixed(2)+' s · '+r.steps+' steps\n'+
        r.solves+' Newton · '+r.rejected+' cuts · '+r.linear_iterations+' linear\nSaved '+r.path
      $('progress').value=1
    }finally{busy=false;clearInterval(poll)}
  })
  await action(async()=>{
    for(const [key,label] of Object.entries(await api.solvers()))$('solver').add(new Option(label,key))
    const groups=new Map()
    for(const [name,label] of Object.entries(await api.cases())){
      if(!groups.has(label)){
        const group=document.createElement('optgroup')
        group.label=label
        $('library').append(group)
        groups.set(label,group)
      }
      groups.get(label).append(new Option(name,name))
    }
    const last=await api.results(false)
    await open(last || await api.deck(false,'five_spot_3d.dat'))
  })
}
if(window.pywebview?.api)init()
else window.addEventListener('pywebviewready',init,{once:true})

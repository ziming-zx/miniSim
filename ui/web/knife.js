import * as T from 'three'

const $=id=>document.getElementById(id)

// Store cuts in the original model coordinates, even when drawn after a Z change.
function planeFromStroke(start,end,canvas,camera,verticalScale){
  const ray=([x,y])=>new T.Vector3(2*x/canvas.clientWidth-1,1-2*y/canvas.clientHeight,.5)
    .unproject(camera).sub(camera.position)
  const normal=ray(start).cross(ray(end)).normalize()
  const plane=new T.Plane().setFromNormalAndCoplanarPoint(normal,camera.position)
  plane.normal.y*=verticalScale
  return plane.normalize()
}

export function knife(canvas,camera,orbit,preview,resetSlices,modelScale){
  let planes=[],armed=false,start=null,draft=null,frame=0,pointer=null
  const hint=$('hint'),defaultHint=hint.textContent
  const point=e=>{
    const rect=canvas.getBoundingClientRect()
    return [e.clientX-rect.left,e.clientY-rect.top]
  }
  function controls(){
    $('knife').setAttribute('aria-pressed',armed)
    $('flip').disabled=$('undo').disabled=!planes.length
    $('cutCount').textContent=planes.length?planes.length+' cut'+(planes.length===1?'':'s'):''
    orbit.enabled=!armed
    canvas.style.cursor=armed?'crosshair':''
    hint.textContent=armed?'Drag across the model · Release to cut · Esc to cancel':defaultHint
  }
  function cancel(){
    cancelAnimationFrame(frame)
    frame=0
    start=draft=pointer=null
    $('stroke').hidden=true
    armed=false
    controls()
  }
  function restore(){
    cancel()
    preview(planes)
  }
  function reset(){
    planes=[]
    cancel()
    resetSlices()
    preview(planes)
  }
  function update(e){
    const end=point(e),dx=end[0]-start[0],dy=end[1]-start[1]
    const length=Math.hypot(dx,dy)
    draft=length>=6?planeFromStroke(start,end,canvas,camera,modelScale.y):null
    const line=$('stroke')
    line.hidden=!draft
    line.style.left=start[0]+'px'
    line.style.top=start[1]+'px'
    line.style.transform='rotate('+Math.atan2(dy,dx)+'rad)'
    if(!frame)frame=requestAnimationFrame(()=>{
      frame=0
      if(start)preview(draft?[...planes,draft]:planes)
    })
  }
  $('knife').onclick=()=>{
    if(armed)return restore()
    armed=true
    controls()
  }
  canvas.addEventListener('pointerdown',e=>{
    if(!armed || e.button!==0 || start)return
    pointer=e.pointerId
    canvas.setPointerCapture(pointer)
    start=point(e)
  })
  canvas.addEventListener('pointermove',e=>{
    if(e.pointerId===pointer)update(e)
  })
  canvas.addEventListener('pointerup',e=>{
    if(e.pointerId!==pointer)return
    update(e)
    const plane=draft
    cancel()
    if(!plane)return preview(planes)
    if(preview([...planes,plane],true)){
      planes.push(plane)
      controls()
    }else{
      preview(planes)
      hint.textContent='No cut made · Draw across visible cell centers'
    }
  })
  canvas.addEventListener('lostpointercapture',e=>{
    if(e.pointerId===pointer)restore()
  })
  window.addEventListener('keydown',e=>{
    if(armed && e.key==='Escape')restore()
  })
  canvas.addEventListener('pointercancel',e=>{
    if(e.pointerId===pointer)restore()
  })
  window.addEventListener('blur',()=>{if(armed)restore()})
  $('flip').onclick=()=>{
    cancel()
    const last=planes.at(-1)
    last.negate()
    if(!preview(planes,true)){
      last.negate()
      preview(planes)
      hint.textContent='Opposite side empty · Expand the I, J, K limits'
    }
  }
  $('undo').onclick=()=>{planes.pop();restore()}
  $('clearCuts').onclick=reset
  return {clear(){planes=[];cancel()},refresh:()=>preview(planes)}
}

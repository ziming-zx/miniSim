import {wellColor} from './pad.js'
import * as T from 'three'
import {corners,quads} from './surface.js'

const $=id=>document.getElementById(id)
// Convert absolute SI coordinates to the same (I, -K, J) system as the deck viewer.
// One set of physical bounds serves both media. The field index always stays a node ID.
export function graphGrid(data,length,exaggeration,scene){
  const {boxes,host,parent,matrix,interfaces}=data
  const extent=data.size.map((v,i)=>v*data.shape[i])
  const [x,y,z]=extent
  const point=(i,j,k)=>new T.Vector3((i-x/2)/length,(data.top+z/2-k)*exaggeration/length,(j-y/2)/length)
  const centers=[],outer=[]
  for(let c=0;c<matrix;c++){
    const b=c*6
    centers.push(point((boxes[b]+boxes[b+3])/2,(boxes[b+1]+boxes[b+4])/2,(boxes[b+2]+boxes[b+5])/2))
    for(let a=0;a<3;a++){
      const origin=a===2?data.top:0
      if(Math.abs(boxes[b+a]-origin)<1e-9)outer.push(c*6+2*a)
      if(Math.abs(boxes[b+a+3]-origin-extent[a])<1e-9)outer.push(c*6+2*a+1)
    }
    for(let j=0;j<6;j+=3){
      const p=point(boxes[b+j],boxes[b+j+1],boxes[b+j+2])
      boxes[b+j]=p.x;boxes[b+j+1]=p.z;boxes[b+j+2]=-p.y
    }
  }
  const ids=host.map(h=>parent[h])
  const positions=Array.from(host,h=>centers[h])
  const anchors=[]
  const completions=(data.trajectories||[data.trajectory]).map((line,w)=>{
    const [start,end]=line.map(p=>point(...p))
    anchors.push(start.clone())
    const completion=new T.Group()
    completion.position.y=start.y
    start.y=end.y=0
    const tube=new T.Mesh(new T.CylinderGeometry(.0023,.0023,start.distanceTo(end),12),
      new T.MeshBasicMaterial({color:wellColor(w)}))
    tube.position.copy(start).lerp(end,.5)
    tube.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),end.clone().sub(start).normalize())
    const points=data.perfs.filter((_,i)=>(data.perfWell?.[i]??0)===w)
    const perfs=new T.InstancedMesh(new T.SphereGeometry(.0052,12,8),
      new T.MeshBasicMaterial({color:'#fff7cf'}),points.length)
    points.forEach((p,i)=>perfs.setMatrixAt(i,new T.Matrix4().setPosition(point(...p).sub(completion.position))))
    completion.add(tube,perfs)
    scene.add(completion)
    return completion
  })
  let dfn=planes(data,point)
  if(dfn)scene.add(dfn)

  function layers(){
    for(const c of completions)c.visible=$('wellLayer').checked
    if(dfn)dfn.visible=$('dfn').checked
  }

  let localPlanes=[]
  function rescale(){
    for(const c of completions)c.scale.y=1/scene.scale.y
    const transform=new T.Matrix4().makeScale(1,scene.scale.y,1)
    const world=localPlanes.map(p=>p.clone().applyMatrix4(transform))
    for(const obj of [...completions.flatMap(c=>c.children),dfn])if(obj)obj.material.clippingPlanes=world
  }

  function clip(cuts,limits){
    const boundaries=[[-1,0,0],[0,0,-1],[0,1,0]]
    localPlanes=[...cuts]
    limits.forEach((v,a)=>{
      if(v<data.shape[a])localPlanes.push(new T.Plane(new T.Vector3(...boundaries[a]),
        (v/data.shape[a]-.5)*extent[a]*(a===2?exaggeration:1)/length))
    })
    rescale()
  }

  // Test each shared patch once. A coarse face may have several smaller neighbours.
  // Emit only the uncovered subrectangles, including newly exposed knife boundaries.
  const owner=new Int32Array(matrix)
  function surface(mask,medium){
    owner.fill(-1)
    const first=medium==='matrix'?0:matrix,last=medium==='matrix'?matrix:data.nodes
    for(let c=first;c<last;c++){
      if(!mask[c] || (medium==='main' && data.domain[c]!==2) ||
         (medium==='secondary' && data.domain[c]!==1))continue
      owner[host[c]]=c
    }
    const patches=[],nodes=[]
    for(const id of outer){
      const c=Math.floor(id/6)
      if(owner[c]>=0){patches.push(id,c);nodes.push(owner[c])}
    }
    for(let p=0;p<interfaces.length;p+=3){
      const i=interfaces[p],j=interfaces[p+1],a=interfaces[p+2]
      const fi=owner[i],fj=owner[j]
      if((fi<0)===(fj<0))continue
      if(fi>=0){patches.push(6*i+2*a+1,j);nodes.push(fi)}
      else{patches.push(6*j+2*a,i);nodes.push(fj)}
    }
    const xyz=new Float32Array(nodes.length*12)
    for(let f=0;f<nodes.length;f++){
      const id=patches[2*f],face=id%6,axis=face>>1,b=id-face,d=6*patches[2*f+1]
      const order=corners[face]
      for(let v=0;v<4;v++){
        const bits=order[v],p=12*f+3*v
        for(let a=0;a<3;a++){
          // K grows downwards. The Three.js +Y corner is the shallower bound.
          const high=(bits^2)&[1,4,2][a]
          const offset=a+(high?3:0)
          const u=boxes[b+offset],w=boxes[d+offset]
          const val=a===axis?u:high?Math.min(u,w):Math.max(u,w)
          xyz[p+[0,2,1][a]]=a===2?-val:val
        }
      }
    }
    return quads(xyz,Uint32Array.from(nodes))
  }
  layers()
  const extremes=Array.from({length:8},(_,i)=>point(i&1?x:0,i&2?y:0,data.top+(i&4?z:0)))
  function replacePlanes(layer){
    if(dfn){
      scene.remove(dfn)
      dfn.geometry.dispose()
      dfn.material.dispose()
    }
    dfn=planes(layer,point)
    if(dfn)scene.add(dfn)
    rescale()
    layers()
  }
  return {anchors,ids,positions,surface,layers,clip,extremes,rescale,replacePlanes}
}

function planes(data,point){
  const n=data.induced.length
  if(!n)return null
  const xyz=new Float32Array(n*12),colors=new Float32Array(n*12),indices=new Uint32Array(n*6)
  const tint=[new T.Color('#4debd3'),new T.Color('#bc8aff')]
  for(let i=0;i<n;i++){
    const j=i*4
    for(let v=0;v<4;v++){
      const p=(j+v)*3
      point(data.dfn[p],data.dfn[p+1],data.dfn[p+2]).toArray(xyz,p)
      tint[data.induced[i]].toArray(colors,p)
    }
    indices.set([j,j+1,j+2,j,j+2,j+3],6*i)
  }
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.BufferAttribute(xyz,3))
  g.setAttribute('color',new T.BufferAttribute(colors,3))
  g.setIndex(new T.BufferAttribute(indices,1))
  const material=new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,
    depthWrite:false,transparent:true,opacity:Math.min(.09,.73/Math.sqrt(n))})
  material.forceSinglePass=true
  const mesh=new T.Mesh(g,material)
  mesh.renderOrder=-3
  return mesh
}

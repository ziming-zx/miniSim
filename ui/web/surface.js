import * as T from 'three'

// Corners use bits X=1, Y=2, Z=4 in Three.js space (I, -K, J).
// Each face winds counterclockwise from outside.
export const corners=[
  [0,4,6,2],[1,3,7,5], // -I, +I
  [0,2,3,1],[4,5,7,6], // -J, +J
  [2,6,7,3],[0,1,5,4]  // -K, +K
]

// IJK neighbours across a fault can have different physical faces. Compare
// each pair once in normalized scene coordinates and keep both sides of a split.
function splitFaces(shape,grid){
  const [nx,ny,nz]=shape
  const split=new Uint8Array(nx*ny*nz)
  const active=new Uint8Array(split.length)
  for(const id of grid.ids)active[id]=1
  const strides=[1,nx,nx*ny], bits=[1,4,2]
  for(const id of grid.ids){
    const a=grid.vertices[grid.index[id]]
    for(let axis=0;axis<3;axis++){
      const stride=strides[axis], next=id+stride
      if(Math.floor(id/stride)%shape[axis]===shape[axis]-1 || !active[next])continue
      const b=grid.vertices[grid.index[next]], face=axis*2+1
      for(const v of corners[face]){
        const p=a[v], q=b[v^bits[axis]]
        if(Math.max(Math.abs(p[0]-q[0]),Math.abs(p[1]-q[1]),Math.abs(p[2]-q[2]))>1e-7){
          split[id]|=1<<face
          split[next]|=1<<(face-1)
          break
        }
      }
    }
  }
  return split
}

export function surface(shape,spacing,heights,mask,grid=null){
  const [nx,ny,nz]=shape, layer=nx*ny
  const [dx,dy]=spacing
  const levels=[heights.reduce((sum,h)=>sum+h,0)/2]
  for(const h of heights)levels.push(levels.at(-1)-h)
  const faces=[]
  // Active fields use compact active-cell indices, neighbours use logical IJK.
  if(grid){
    grid.split??=splitFaces(shape,grid)
    const logical=new Uint8Array(nx*ny*nz)
    grid.ids.forEach((id,c)=>logical[id]=mask[c])
    mask=logical
  }
  for(let c=0;c<mask.length;c++){
    if(!mask[c])continue
    const i=c%nx,j=Math.floor(c/nx)%ny,k=Math.floor(c/layer)
    const split=grid?grid.split[c]:0
    if(i===0 || !mask[c-1] || (split&1))faces.push(6*c)
    if(i===nx-1 || !mask[c+1] || (split&2))faces.push(6*c+1)
    if(j===0 || !mask[c-nx] || (split&4))faces.push(6*c+2)
    if(j===ny-1 || !mask[c+nx] || (split&8))faces.push(6*c+3)
    if(k===0 || !mask[c-layer] || (split&16))faces.push(6*c+4)
    if(k===nz-1 || !mask[c+layer] || (split&32))faces.push(6*c+5)
  }
  const n=faces.length
  const owners=new Uint32Array(n)
  const vertices=new Float32Array(12*n)
  for(let f=0;f<n;f++){
    const id=faces[f],c=Math.floor(id/6)
    owners[f]=grid?grid.index[c]:c
    const x=c%nx-nx/2,z=Math.floor(c/nx)%ny-ny/2,k=Math.floor(c/layer)
    const order=corners[id%6]
    for(let v=0;v<4;v++){
      const bits=order[v],p=12*f+3*v
      if(grid){
        vertices.set(grid.vertices[owners[f]][bits],p)
        continue
      }
      vertices[p]=(x+(bits&1))*dx
      vertices[p+1]=levels[k+(bits&2?0:1)]
      vertices[p+2]=(z+(bits>>2))*dy
    }
  }
  return quads(vertices,owners)
}

export function quads(vertices,owners){
  const n=owners.length, uv=new Uint8Array(8*n)
  const indices=new (n*4>65535?Uint32Array:Uint16Array)(6*n)
  for(let f=0;f<n;f++){
    const a=f*4
    uv.set([0,0,1,0,1,1,0,1],8*f)
    indices.set([a,a+1,a+2,a,a+2,a+3],6*f)
  }
  const geometry=new T.BufferGeometry()
  geometry.setAttribute('position',new T.BufferAttribute(vertices,3))
  geometry.setAttribute('uv',new T.BufferAttribute(uv,2))
  geometry.setAttribute('color',new T.BufferAttribute(new Float32Array(12*n),3).setUsage(T.DynamicDrawUsage))
  geometry.setIndex(new T.BufferAttribute(indices,1))
  geometry.userData.owners=owners
  return geometry
}

// One draw call. UV distance draws only quad edges, never triangle diagonals.
export function surfaceMaterial(){
  return new T.ShaderMaterial({
    uniforms:{fill:{value:true},lines:{value:false},alpha:{value:1}},
    vertexColors:true,
    vertexShader:`
      varying vec2 faceUV;
      varying vec3 tint;
      void main(){
        faceUV=uv;
        tint=color;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
      }`,
    fragmentShader:`
      varying vec2 faceUV;
      varying vec3 tint;
      uniform bool fill,lines;
      uniform float alpha;
      void main(){
        float border=0.;
        if(lines){
          vec2 px=min(faceUV,1.-faceUV)/max(fwidth(faceUV),vec2(1.e-6));
          border=1.-smoothstep(.12,1.08,min(px.x,px.y));
        }
        if(!fill && border<.02)discard;
        vec3 rgb=fill?mix(tint,vec3(.004,.014,.025),.85*border):vec3(.42,.69,.82);
        gl_FragColor=vec4(rgb,fill?alpha:border);
        #include <colorspace_fragment>
      }`
  })
}

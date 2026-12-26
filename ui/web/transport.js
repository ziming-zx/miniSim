// Either side of the bridge can arrive first. Release the native mapping after copying.
const pending=new Map()
const types={'<f8':Float64Array,'<f4':Float32Array,'<i4':Int32Array,'<u4':Uint32Array,u1:Uint8Array}
function slot(id){
  if(!pending.has(id)){
    let resolve
    const promise=new Promise(done=>{resolve=done})
    const timer=setTimeout(()=>{pending.delete(id);resolve(null)},30000)
    pending.set(id,{promise,resolve,timer})
  }
  return pending.get(id)
}
window.chrome?.webview?.addEventListener('sharedbufferreceived',event=>{
  const buffer=event.getBuffer()
  try{slot(event.additionalData).resolve(buffer.slice(0))}
  finally{window.chrome.webview.releaseBuffer(buffer)}
})

export async function unpack(item){
  const Type=types[item.type]
  if(item.shared){
    const entry=slot(item.shared)
    const buffer=await entry.promise
    clearTimeout(entry.timer)
    pending.delete(item.shared)
    if(!buffer)throw Error('Display transfer expired. Reopen the case.')
    return new Type(buffer)
  }
  const binary=atob(item.deflate),bytes=new Uint8Array(binary.length)
  for(let i=0;i<bytes.length;i++)bytes[i]=binary.charCodeAt(i)
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'))
  return new Type(await new Response(stream).arrayBuffer())
}

export async function decodeArrays(data){
  await Promise.all(Object.entries(data).map(async ([key,item])=>{
    if(!item?.deflate && !item?.shared)return
    const array=await unpack(item)
    if(!item.shape){data[key]=array;return}
    const [n,width,depth]=item.shape
    if(depth){
      data[key]=Array.from({length:n},(_,i)=>Array.from({length:width},(_,j)=>{
        const offset=(i*width+j)*depth
        return array.subarray(offset,offset+depth)
      }))
    }else if(width){
      data[key]=Array.from({length:n},(_,i)=>array.subarray(i*width,(i+1)*width))
    }else data[key]=array
  }))
}

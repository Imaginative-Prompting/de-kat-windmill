// Keep original vertex records, filters, materials, transforms, and pivots. Packed glTFs share a
// handful of large views across meshes, so compact the vertices before re-encoding selected faces.
import { MeshoptDecoder, MeshoptEncoder } from "meshoptimizer";
import { readGlb, writeGlb } from "../../tools/pack/glb.mjs";

export async function geometrySubset(bytes, wanted, quantize = false) {
  await Promise.all([MeshoptDecoder.ready, MeshoptEncoder.ready]);
  const {json,bin}=readGlb(bytes);
  if (json.animations?.length || json.skins?.length) throw new Error("Pack requires a rigid-node source scene");
  const decoded=new Map(), meshes=[], meshIds=new Map(), views=[], accessors=[], chunks=[], shared=new Map();
  let length=0, fallback=0;
  const semantics=new Map();
  for(const mesh of json.meshes) for(const prim of mesh.primitives) {
    for(const [name,id] of Object.entries(prim.attributes)) semantics.set(id,name);
  }
  let quantizedNormals=false;
  function source(id, filtered=true) {
    const acc=json.accessors[id], view=json.bufferViews[acc.bufferView], ext=view.extensions?.EXT_meshopt_compression;
    if (!ext || acc.sparse) throw new Error("Expected meshopt-compressed attributes or indices");
    const key=acc.bufferView+"/"+(filtered ? "encoded" : "decoded");
    if (!decoded.has(key)) {
      const data=Buffer.alloc(view.byteLength), start=ext.byteOffset??0;
      MeshoptDecoder.decodeGltfBuffer(data,ext.count,ext.byteStride,bin.subarray(start,start+ext.byteLength),ext.mode,filtered ? "NONE" : ext.filter);
      decoded.set(key,data);
    }
    return {acc,view,ext,data:decoded.get(key),start:acc.byteOffset??0,stride:ext.byteStride};
  }
  function store(id,raw,count,index,limits={}) {
    const {acc,view,ext}=source(id);
    let stride=ext.byteStride, filter=ext.filter, layout=acc;
    if(quantize && !index && !filter && acc.componentType===5126) {
      const name=semantics.get(id), values=new Float32Array(raw.buffer,raw.byteOffset,raw.length/4);
      if(name==="NORMAL" && stride===12) {
        const padded=new Float32Array(count*4);
        for(let i=0;i<count;i++)padded.set(values.subarray(i*3,i*3+3),i*4);
        stride=4; raw=MeshoptEncoder.encodeFilterOct(padded,count,stride,8);
        layout={...acc,normalized:true,componentType:5120};
        filter="OCTAHEDRAL";quantizedNormals=true;
      } else if(name==="POSITION" || name?.startsWith("TEXCOORD_")) {
        raw=MeshoptEncoder.encodeFilterExp(values,count,stride,name==="POSITION"?18:16,"SharedComponent");
        filter="EXPONENTIAL";
        if(name==="POSITION") {
          const decoded=Buffer.from(raw);
          const encoded=MeshoptEncoder.encodeGltfBuffer(raw,count,stride,"ATTRIBUTES");
          MeshoptDecoder.decodeGltfBuffer(decoded,count,stride,encoded,"ATTRIBUTES",filter);
          const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
          for(let i=0;i<count;i++)for(let c=0;c<3;c++){
            const v=decoded.readFloatLE(i*stride+c*4);
            min[c]=Math.min(min[c],v);max[c]=Math.max(max[c],v);
          }
          limits={min,max};
        }
      }
    }
    const mode=index?"TRIANGLES":"ATTRIBUTES";
    const compressed=MeshoptEncoder.encodeGltfBuffer(raw,count,stride,mode,0);
    const payload=Buffer.alloc(Math.ceil(compressed.length/4)*4);
    payload.set(compressed);
    const extension={buffer:0,byteOffset:length,byteLength:compressed.length,byteStride:stride,count,mode};
    if (!index && filter) extension.filter=filter;
    const bufferView=views.push({buffer:1,byteOffset:fallback,byteLength:raw.length,target:view.target,
      ...(index?{}:{byteStride:stride}),extensions:{EXT_meshopt_compression:extension}})-1;
    chunks.push(payload); length+=payload.length; fallback+=Math.ceil(raw.length/4)*4;
    return accessors.push({...layout,...limits,count,byteOffset:0,bufferView})-1;
  }
  function whole(id,index) {
    if (!shared.has(id)) {
      const {acc,data,start,stride}=source(id);
      shared.set(id,store(id,data.subarray(start,start+acc.count*stride),acc.count,index));
    }
    return shared.get(id);
  }
  function compact(prim,faces) {
    const src=source(prim.indices), stride=src.stride;
    if (![2,4].includes(stride)) throw new Error("Unsupported index stride");
    const indices=[];
    for (const face of [...faces].sort((a,b)=>a-b)) {
      if (!Number.isSafeInteger(face) || face<0 || face*3+2>=src.acc.count) throw new Error("Face outside primitive");
      for(let j=0;j<3;j++) indices.push(src.data.readUIntLE(src.start+(face*3+j)*stride,stride));
    }
    const vertices=[...new Set(indices)].sort((a,b)=>a-b);
    const remap=new Map(vertices.map((v,i)=>[v,i]));
    const compactIndex=Buffer.alloc(indices.length*stride);
    indices.forEach((old,i)=>compactIndex.writeUIntLE(remap.get(old),i*stride,stride));
    const indexId=store(prim.indices,compactIndex,indices.length,true,src.acc.min?{min:[0],max:[vertices.length-1]}:{});
    const attributes={};
    for (const [name,id] of Object.entries(prim.attributes)) {
      const a=source(id), raw=Buffer.alloc(vertices.length*a.stride);
      const limits={};
      if (a.acc.min || a.acc.max) {
        if (a.acc.componentType!==5126) throw new Error("Expected float attribute with bounds");
        const components={SCALAR:1,VEC2:2,VEC3:3,VEC4:4}[a.acc.type];
        const unfiltered=source(id,false);
        limits.min=Array(components).fill(Infinity);limits.max=Array(components).fill(-Infinity);
        for(const v of vertices) for(let c=0;c<components;c++) {
          const val=unfiltered.data.readFloatLE(unfiltered.start+v*a.stride+c*4);
          limits.min[c]=Math.min(limits.min[c],val);limits.max[c]=Math.max(limits.max[c],val);
        }
      }
      for(const [i,v] of vertices.entries()) {
        if(v>=a.acc.count) throw new Error("Vertex outside attribute");
        a.data.copy(raw,i*a.stride,a.start+v*a.stride,a.start+(v+1)*a.stride);
      }
      attributes[name]=store(id,raw,vertices.length,false,limits);
    }
    return {...prim,attributes,indices:indexId};
  }
  for (const [mi,mesh] of json.meshes.entries()) {
    const primitives=[];
    for(const [pi,prim] of mesh.primitives.entries()) {
      const key=mi+"/"+pi;
      if (!wanted.has(key)) continue;
      if ((prim.mode??4)!==4 || prim.indices===undefined || prim.targets?.length) throw new Error("Expected indexed rigid triangles");
      const faces=wanted instanceof Map ? wanted.get(key) : null;
      const provenance={...prim,extras:{...prim.extras,openingPrimitive:key}};
      if (faces && faces.size*3<json.accessors[prim.indices].count) {
        if(faces.size) primitives.push(compact(provenance,faces));
      } else {
        const attributes=Object.fromEntries(Object.entries(prim.attributes).map(([name,id])=>[name,whole(id,false)]));
        primitives.push({...provenance,attributes,indices:whole(prim.indices,true)});
      }
    }
    if(primitives.length) meshIds.set(mi,meshes.push({...mesh,primitives})-1);
  }
  const nodes=json.nodes.map(node=>{
    if(node.mesh===undefined)return node;
    const {mesh,...pivot}=node;
    return meshIds.has(mesh)?{...pivot,mesh:meshIds.get(mesh)}:pivot;
  });
  const buffers=[{byteLength:length},{byteLength:fallback,extensions:{EXT_meshopt_compression:{fallback:true}}}];
  if(quantizedNormals) for(const key of ["extensionsUsed","extensionsRequired"]) {
    json[key]=[...new Set([...(json[key]??[]),"KHR_mesh_quantization"])];
  }
  return writeGlb({...json,buffers,bufferViews:views,accessors,meshes,nodes},Buffer.concat(chunks));
}

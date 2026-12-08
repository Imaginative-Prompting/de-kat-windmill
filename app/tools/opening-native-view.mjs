// Rebuild native 4x4 GPU block levels from the build-time table. Shared by the render comparison and opening loader.
export function nativeMipmaps(file, payload) {
  return file.levels.map(({offset,bytes,width,height,blocks,whole}) => {
    const size=file.blockBytes, end=offset+bytes;
    if (whole) {
      const expected=Math.ceil(width/4)*Math.ceil(height/4)*size;
      if (!Number.isSafeInteger(offset) || offset<0 || width<1 || height<1 || bytes!==expected || end>payload.byteLength) throw new Error("Invalid whole mip for "+file.url);
      return {data:new Uint8Array(payload,offset,bytes),width,height};
    }
    if (!Number.isSafeInteger(offset) || bytes<4 || offset<0 || end>payload.byteLength || blocks!==Math.ceil(width/4)*Math.ceil(height/4)) {
      throw new Error("Invalid native level for "+file.url);
    }
    const dst=new Uint8Array(blocks*size);
    // A legal opaque black void-extent block for unobserved ASTC cells.
    if(file.format===37808) {
      const block=Uint8Array.of(252,253,255,255,255,255,255,255,0,0,0,0,0,0,255,255);
      dst.set(block);
      for(let filled=size;filled<dst.length;filled*=2) dst.copyWithin(filled,0,Math.min(filled,dst.length-filled));
    }
    applyBlockRuns(dst,payload,{offset,bytes,blocks},size);
    return {data:dst,width,height};
  });
}

/** Fill only the listed native blocks; initial-view blocks stay byte-identical. */
export function applyBlockRuns(dst,payload,{offset,bytes,blocks},size){
  const end=offset+bytes,buf=new DataView(payload);
  if(!Number.isSafeInteger(offset) || offset<0 || bytes<4 || end>payload.byteLength || dst.length!==blocks*size)
    throw Error("Invalid native block destination or range");
  const count=buf.getUint32(offset,true);
  let cursor=offset+4+count*8,next=0;
  if(cursor>end)throw Error("Truncated native runs");
  for(let i=0;i<count;i++){
    const first=buf.getUint32(offset+4+i*8,true),length=buf.getUint32(offset+8+i*8,true);
    if(!length || first<next || first+length>blocks || cursor+length*size>end)throw Error("Invalid native block run");
    dst.set(new Uint8Array(payload,cursor,length*size),first*size);cursor+=length*size;next=first+length;
  }
  if(cursor!==end)throw Error("Unconsumed native blocks");
}

export async function installNativeTrial(W, spec, payload, catalog) {
  const files=new Map(spec.files.map(f=>[f.url,f])), textures=new Map(), patches=new Map();
  let differingFormat=0;
  function replace(holder,key,value) {
    let keys=patches.get(holder);
    if (!keys) patches.set(holder,keys=new Map());
    if (!keys.has(key)) keys.set(key,{original:holder[key],candidate:value});
  }
  function mapFor(url,original) {
    const file=files.get(url);
    if (!file || !original?.isCompressedTexture) return null;
    if(textures.has(url)) return textures.get(url);
    if(original.format!==file.format) differingFormat++;
    const t=new original.constructor(nativeMipmaps(file,payload),file.width,file.height,file.format,original.type);
    for(const prop of ["colorSpace","wrapS","wrapT","anisotropy","minFilter","magFilter","flipY","channel"]) t[prop]=original[prop];
    t.needsUpdate=true;
    W.view.renderer.initTexture(t);textures.set(url,t);
    return t;
  }
  const seen=new Set();
  W.view.scene.traverse(o=>{
    for(const m of [o.material].flat()) {
      if(!m || seen.has(m)) continue;
      seen.add(m);
      const pick=m.userData.library, card=m.args?.[1] ?? catalog[pick?.material]?.variants[pick?.variant];
      if(card && m.u) {
        const maps=card.maps.phone??card.maps["1k"]??{};
        const detail=card.detail && catalog[card.detail.material]?.variants[card.detail.variant];
        const detailMap=detail?.maps.phone?.basecolor??detail?.maps["1k"]?.basecolor;
        const dust=catalog["chalk-dust-overlay"]?.variants.default.maps;
        for(const [tex,flag,url] of [
          ["tBase","uHasBase",maps.basecolor],["tOrm","uHasOrm",maps.orm],["tNormal","uHasNormal",maps.normal],
          ["tDetailMap","uHasDetailMap",detailMap],["tDust","uHasDust",dust?.phone?.basecolor??dust?.["1k"]?.basecolor],
          ["tBasePrev","uHasBasePrev",null],["tOrmPrev","uHasOrmPrev",null]
        ]) {
          if(!m.u[tex] || !m.u[flag]) continue;
          const t=mapFor(url,m.u[tex].value);
          replace(m.u[tex],"value",t);replace(m.u[flag],"value",t?1:0);
        }
      }
      if(m.lightMap) {
        const url="bake/"+spec.area+"/lightmap_1k.ktx2";
        replace(m,"lightMap",mapFor(url,m.lightMap));
      }
    }
  });
  return {differingFormat,maps:textures.size,set(on) {
    for(const [holder,fields] of patches) for(const [key,p] of fields) {
      holder[key]=on?p.candidate:p.original;
      if(key==="lightMap") holder.needsUpdate=true;
    }
  }};
}

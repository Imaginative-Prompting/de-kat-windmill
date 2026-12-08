// Static opening geometry keeps its original lightmap UVs. Keep every native
// block a retained triangle can sample, from any eye or reflection, with a
// filter border at each mip. Nothing is inferred from rendered surface colours.
import { readFileSync } from "node:fs";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";

export async function lightmapTriangles(file) {
  const data=readFileSync(file);
  const {scene}=await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder)
    .parseAsync(data.buffer.slice(data.byteOffset,data.byteOffset+data.length),"");
  const triangles=[],seen=new Set();
  scene.traverse(o=>{
    if(!o.isMesh || seen.has(o.geometry))return;
    const {index,attributes:{uv1}}=o.geometry;
    if(!uv1 || !index)throw Error("Opening static geometry is missing indexed lightmap UVs");
    seen.add(o.geometry);
    for(let i=0;i<index.count;i++){
      const j=index.getX(i);
      triangles.push(uv1.getX(j),uv1.getY(j));
    }
  });
  if(!triangles.length)throw Error("Opening has no static lightmap triangles");
  return Float32Array.from(triangles);
}

export function lightmapBlocks(triangles,width,height) {
  const nx=Math.ceil(width/4),ny=Math.ceil(height/4),mask=new Uint8Array(nx*ny);
  const guard=8; // bilinear + up to four anisotropic taps in each selected mip
  for(let i=0;i<triangles.length;i+=6) {
    const xs=[triangles[i]*width,triangles[i+2]*width,triangles[i+4]*width];
    const ys=[triangles[i+1]*height,triangles[i+3]*height,triangles[i+5]*height];
    const firstY=Math.max(0,Math.min(ny-1,Math.floor((Math.min(...ys)-guard)/4)));
    const lastY=Math.max(0,Math.min(ny-1,Math.floor((Math.max(...ys)+guard)/4)));
    for(let y=firstY;y<=lastY;y++){
      const low=y===0?-Infinity:4*y-guard,high=y===ny-1?Infinity:4*(y+1)+guard;
      let left=Infinity,right=-Infinity;
      // Intersect the triangle with this horizontal strip. Its minimum and
      // maximum x occur at an enclosed vertex or at an edge-strip crossing.
      for(let a=0;a<3;a++){
        const b=(a+1)%3,x=xs[a],y0=ys[a],y1=ys[b];
        if(y0>=low && y0<=high){left=Math.min(left,x);right=Math.max(right,x);}
        for(const cut of [low,high]){
          if((y0<cut && cut<y1) || (y1<cut && cut<y0)){
            const cross=x+(xs[b]-x)*(cut-y0)/(y1-y0);
            left=Math.min(left,cross);right=Math.max(right,cross);
          }
        }
      }
      if(left>right)continue;
      const lo=Math.max(0,Math.min(nx-1,Math.floor((left-guard)/4)));
      const hi=Math.max(0,Math.min(nx-1,Math.floor((right+guard)/4)));
      mask.fill(1,y*nx+lo,y*nx+hi+1);
    }
  }
  return mask;
}

// The shader selects high resolution inside the measured tiles. Include eight
// source texels beyond them in the initial transfer for filtering at tile edges.
export function splitLightmapBlocks(mask,width,height,rows){
  if(rows?.length!==32)throw Error("Missing fitted opening lightmap coverage");
  const nx=Math.ceil(width/4),ny=Math.ceil(height/4),front=new Uint8Array(mask.length);
  for(let y=0;y<32;y++)for(let x=0;x<32;x++){
    if(!((rows[y]>>>x)&1))continue;
    const x0=Math.max(0,Math.floor(x*width/128)-2),x1=Math.min(nx,Math.ceil((x+1)*width/128)+2);
    const y0=Math.max(0,Math.floor(y*height/128)-2),y1=Math.min(ny,Math.ceil((y+1)*height/128)+2);
    for(let j=y0;j<y1;j++)front.fill(1,j*nx+x0,j*nx+x1);
  }
  const rest=new Uint8Array(mask.length);
  for(let i=0;i<mask.length;i++){
    front[i]&=mask[i];
    rest[i]=mask[i]-front[i];
  }
  return {front,rest};
}

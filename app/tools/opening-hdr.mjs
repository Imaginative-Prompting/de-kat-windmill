// Box-filter the original environment in linear radiance, then encode the result as RGBE.
import { readFileSync, writeFileSync } from "node:fs";
import { FloatType } from "three";
import { HDRLoader } from "three/examples/jsm/loaders/HDRLoader.js";
const [input,output,maxWidth="256"]=process.argv.slice(2);
const raw=readFileSync(input);
const hdr=new HDRLoader().setDataType(FloatType).parse(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength));
const width=Math.min(Number(maxWidth),hdr.width), step=hdr.width/width, height=hdr.height/step;
if (!Number.isInteger(step)||!Number.isInteger(height)||width<8||width>32767) throw new Error("Unsupported HDR dimensions");
const chunks=[Buffer.from(`#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`)];
for(let y=0;y<height;y++) {
  const planes=Array.from({length:4},()=>Buffer.alloc(width));
  for(let x=0;x<width;x++) {
    const sum=[0,0,0];
    for(let j=0;j<step;j++) for(let i=0;i<step;i++) {
      const pos=4*((y*step+j)*hdr.width+x*step+i);
      for(let c=0;c<3;c++)sum[c]+=hdr.data[pos+c];
    }
    const mean=sum.map(v=>v/(step*step)), max=Math.max(...mean);
    if(max>1e-32) {
      const e=Math.floor(Math.log2(max))+1;
      for(let c=0;c<3;c++)planes[c][x]=Math.min(255,Math.round(mean[c]*255/2**e));
      planes[3][x]=128+e;
    }
  }
  chunks.push(Buffer.from([2,2,width>>8,width&255]));
  for(const plane of planes)for(let x=0;x<width;x+=128){
    const literal=plane.subarray(x,x+128);
    chunks.push(Buffer.from([literal.length]),literal);
  }
}
writeFileSync(output,Buffer.concat(chunks));

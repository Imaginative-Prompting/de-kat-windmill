// Run lengths count native 4×4 GPU blocks. The opening loader expands this
// layout to a compressed texture without transcoding or modifying a kept block.
function blockRuns(full,mask,blockBytes){
  if(full.length!==mask.length*blockBytes)throw Error("Native block mask size mismatch");
  const runs=[];
  for(let i=0;i<mask.length;){
    if(!mask[i]){i++;continue;}
    const first=i;
    while(i<mask.length && mask[i])i++;
    runs.push([first,i-first]);
  }
  const header=Buffer.alloc(4+runs.length*8);
  header.writeUInt32LE(runs.length);
  const chunks=[header];
  let stored=0;
  for(const [i,[first,count]] of runs.entries()){
    header.writeUInt32LE(first,4+i*8);
    header.writeUInt32LE(count,8+i*8);
    chunks.push(full.subarray(first*blockBytes,(first+count)*blockBytes));
    stored+=count;
  }
  return {data:Buffer.concat(chunks),stored};
}
module.exports={blockRuns};

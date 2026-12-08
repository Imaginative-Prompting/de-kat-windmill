export function chooseAtlas(rows){
  if(!rows.length || !rows[0].inputs || rows.some(r=>r.inputs!==rows[0].inputs))throw Error("Atlas candidates use different geometry or materials");
  const worst=r=>Math.max(...[r.worstBlock,r.worstRegion].flatMap(w=>[w.meanAbsL.value/2,w.de2000p95.value/3]));
  // Keep the best observed failure in the diagnostic plan so the final gate
  // can still publish timings and stills for routes that miss.
  return [...rows].sort((a,b)=>Number(b.passed)-Number(a.passed) ||
    (!a.passed && worst(a)-worst(b)) || a.packetBr-b.packetBr)[0];
}

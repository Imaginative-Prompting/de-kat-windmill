import "../ui/style.css";

const element=id=>document.getElementById(id);
const packet=window.__millPacket;
const nextFrame=()=>new Promise(done=>requestAnimationFrame(done));

async function start() {
  if(!packet) { await import("../main.ts");return; }
  const canvas=document.createElement("canvas");
  canvas.className="opening-view";
  canvas.setAttribute("aria-label","Look around the mill");
  element("stage").append(canvas);
  let opening;
  try {
    const [module,bytes]=await Promise.all([import("./scene.mjs"),packet.bytes]);
    packet.bytes=null;
    opening=await module.openPacket(canvas,bytes,{model:packet.model,track:packet.track,packetURL:packet.tracks[packet.track].url,
      rpm:new URLSearchParams(location.search).has("rpm")?Number(new URLSearchParams(location.search).get("rpm")):undefined});
  } catch(error) {
    canvas.remove();
    console.warn("Using the full loader for this opening",error);
    await import("../main.ts");return;
  }
  // The packet holds a complete scene. All geometry, native textures and the lit
  // water reflection have been submitted before the loading screen lifts.
  const inventory=opening.inventory;
  if(!inventory.materials || !inventory.textures || !inventory.lightmap || !inventory.probes) {
    opening.stop();canvas.remove();await import("../main.ts");return;
  }
  const earlyControls=new AbortController(), {signal}=earlyControls;
  const ids=Object.keys(packet.tracks), route=opening.tour.track;
  let lang="en";
  try { if(localStorage.getItem("dekat.lang")==="nl")lang="nl"; } catch { /* private browsing */ }
  const labels=id=>packet.tracks[id].labels[lang];
  const go=id=>{const url=new URL(location.href);url.searchParams.set("track",id);location.assign(url);};
  for(const [button,delta] of [["prev",-1],["next",1]])element(button).addEventListener("click",event=>{
    event.stopImmediatePropagation();go(ids[(ids.indexOf(route.id)+delta+ids.length)%ids.length]);
  },{signal,capture:true});
  const list=element("list"), listBody=element("list-body");
  for(const id of ids) {
    const button=document.createElement("button");button.className="trk";button.dataset.id=id;button.textContent=labels(id).title;
    listBody.append(button);
  }
  listBody.addEventListener("click",event=>{
    const id=event.target.closest("button[data-id]")?.dataset.id;
    if(Object.hasOwn(packet.tracks,id)){event.stopImmediatePropagation();go(id);}
  },{signal,capture:true});
  element("track-btn").addEventListener("click",e=>{e.stopImmediatePropagation();list.hidden=!list.hidden;},{signal,capture:true});
  // The rail works from the first picture: the view moves as far as the packet allows, the knob stays where the visitor
  // put it, and the app goes the rest of the way once it is here (after-reveal.mjs).
  const rail=element("rail"),line=rail.querySelector(".line");
  const show=u=>{element("rail-knob").style.left=element("rail-fill").style.width=`${u*100}%`;rail.setAttribute("aria-valuenow",String(Math.round(u*100)));};
  rail.classList.toggle("loop",route.kind==="loop");
  show(opening.progress);
  const drag=e=>{const box=line.getBoundingClientRect();opening.railTo((e.clientX-box.left)/box.width);show(opening.asked);};
  const early=(type,act)=>rail.addEventListener(type,e=>{e.stopImmediatePropagation();act(e);},{signal,capture:true});
  // Indoors the view can't move yet: say so, so a knob that moves alone doesn't read as broken.
  const hint=element("hint");let hinted=0;
  const say=()=>{
    if(opening.railMoves)return;
    hint.textContent=lang==="nl"?"Het beeld gaat daarheen zodra de hele molen geladen is":"The view moves there once the whole mill has loaded";
    hint.classList.add("show");clearTimeout(hinted);hinted=setTimeout(()=>hint.classList.remove("show"),3500);
  };
  early("pointerdown",e=>{rail.setPointerCapture(e.pointerId);rail.classList.add("dragging");drag(e);say();});
  early("pointermove",e=>{if(rail.hasPointerCapture(e.pointerId))drag(e);});
  for(const type of ["pointerup","pointercancel"])early(type,()=>rail.classList.remove("dragging"));
  list.querySelector("[data-close]")?.addEventListener("click",()=>{list.hidden=true;},{signal});
  element("track-sec").textContent=labels(route.id).section;
  element("track-name").textContent=labels(route.id).title;
  element("rpm").textContent=opening.rig.drive.rpm.toFixed(1);
  const state={scene:opening,canvas,active:true,inventory,track:route.id,firstAt:performance.now(),complete:true};
  window.__millOpening=state;
  document.body.classList.add("opening");
  element("loading").classList.add("done");
  // Canonical streaming starts after the first complete frame has been presented.
  await nextFrame();await nextFrame();
  await Promise.all(element("loading").getAnimations().map(a=>a.finished.catch(()=>{})));
  const { streamCanonical }=await import("./after-reveal.mjs");
  await streamCanonical(opening,state,earlyControls,list,nextFrame);
}
start().catch(error=>{
  console.error("Opening failed",error);
  element("load-line").textContent="The mill could not start.";
  element("load-retry").hidden=false;
  element("load-retry").onclick=()=>location.reload();
  element("loading").classList.remove("done");
});

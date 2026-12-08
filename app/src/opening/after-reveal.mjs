import { refinement } from "./refine.mjs";
import { START_HEADING_DEG } from "../config.ts";

export async function streamCanonical(opening, state, earlyControls, list, nextFrame) {
  const canvas=state.canvas;
  opening.completeRoom()?.catch(error=>{if(error.name!=="AbortError")console.warn("Room lightmap refinement",error);});
  let attached=Promise.resolve();
  window.addEventListener("mill-streaming",event=>{
    event.detail.lendNormals(opening.normals);
    attached=(async()=>{
      const shown=opening.rig.drive;
      await event.detail.takeOver({angle:shown.sailAngle,rpm:shown.rpm,headingDeg:START_HEADING_DEG,atMs:Date.now()})
        .catch(error=>console.warn("Taking the mill over",error));
      opening.attachCanonical(event.detail,refinement);
    })();
  },{once:true});
  window.addEventListener("mill-refined",async event=>{
    earlyControls.abort();list.hidden=true;
    const W=event.detail;
    for(const axis of ["s","yaw","pitch","fov"]) W.tour[axis].set(opening.tour[axis].value);
    W.tour.idle=0;
    // The rail is the app's from here. A point asked for on it during the opening stays shown until the camera is there,
    // which is after the dissolve (the packet has nothing that far), unless the visitor takes the rail again.
    state.handedOver=true;state.asked=opening.asked;
    const at=W.tour.s.value;
    document.getElementById("rail").addEventListener("pointerdown",()=>{state.asked=null;},{once:true});
    await attached;
    opening.followCanonical(W);
    await nextFrame();await nextFrame();
    // A cap still swinging into the wind would be seen twice through the dissolve: let it arrive first.
    for(const until=performance.now()+8000;!opening.settled && performance.now()<until;)await nextFrame();
    // The far shore (and, for a visitor's own sky, the weather) changes here: the packet has no city. Give it time to
    // read as the view clearing, not as a glitch.
    canvas.style.transitionDuration="2s";
    canvas.classList.add("refined");
    await Promise.all(canvas.getAnimations().map(a=>a.finished.catch(()=>{})));
    state.refinedMaps=opening.refinedMaps;opening.stop();canvas.remove();state.active=false;state.finishedAt=performance.now();
    state.scene=null;state.canvas=null;document.body.classList.remove("opening");
    if(state.asked!==null && Math.abs(W.tour.s.value-at)<.05){
      W.tour.railTo(state.asked);setTimeout(()=>{W.tour.railRelease();state.asked=null;},900);
    } else state.asked=null;
  },{once:true});
  await import("../main.ts");
}

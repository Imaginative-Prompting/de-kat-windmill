// Which visits start on their track's opening packet. The keys below are the switches checks and developers use that ask
// for a different picture from the app's own start: those take the full loader, which obeys them. EVERY OTHER KEY IS
// IGNORED, so a visitor's own choices (track, sky, time, wind) and whatever a share or an advert adds to a link (fbclid,
// utm_*) keep the fast opening. The packet shows the filmed morning; the full app dissolves to a chosen sky.
export const FULL_LOADER_KEYS=["bake","city","dev","dpr","explode","feed","heading","hold","materials","mirrorRule","model","outdoorGain","shafts","tex","uv2merge","visible","water"];
export function takesOpening(search,fullKeys=FULL_LOADER_KEYS){
  const q=new URLSearchParams(search);
  return !fullKeys.some(k=>q.has(k)) && q.get("sky")!=="hdri";
}
export function openingHTML(htmlSource,model,tracks){
  const data=JSON.stringify({model,tracks}).replaceAll("<","\\u003c");
  const inline=`<script type="application/json" id="opening-routes">${data}</script><script data-mill-openings>{
 const catalog=JSON.parse(document.getElementById("opening-routes").textContent), q=new URLSearchParams(location.search);
 ${takesOpening.toString().replace("fullKeys=FULL_LOADER_KEYS","fullKeys")}
 if(matchMedia("(pointer: coarse)").matches && takesOpening(location.search,${JSON.stringify(FULL_LOADER_KEYS)})){
   const first=Object.keys(catalog.tracks)[0], requested=q.get("track");
   const track=Object.hasOwn(catalog.tracks,requested)?requested:first;
   const bytes=fetch(catalog.tracks[track].url).then(r=>{if(!r.ok)throw Error("Opening unavailable");return r.arrayBuffer()});
   bytes.catch(()=>{});
   window.__millPacket={model:catalog.model,tracks:catalog.tracks,track,bytes};
 }
}</script>`;
  const html=htmlSource.replace(/<script type="application\/json" id="opening-routes">[\s\S]*?<\/script>/,"").replace(/<script data-mill-openings>[\s\S]*?<\/script>/,"");
  if(!html.includes("<head>"))throw new Error("Missing release HTML head");
  return html.replace("<head>","<head>"+inline);
}

import { execFileSync } from "node:child_process";
import { closeSync, mkdirSync, openSync, unlinkSync, writeFileSync, writeSync } from "node:fs";
import { join } from "node:path";
import { recordRefinement } from "./stream-browser.mjs";

export async function streamingProof(browser,server,device,tracks,output){
  mkdirSync(output,{recursive:true});
  const rows=[];
  for(const {id} of tracks){
    const context=await browser.newContext({viewport:device.viewport,deviceScaleFactor:3,isMobile:true,hasTouch:true});
    const page=await context.newPage(), file=join(output,id+".recording"),fd=openSync(file,"w");
    try{
      await page.exposeFunction("__saveVideoChunk",b64=>writeSync(fd,Buffer.from(b64,"base64")));
      await page.goto(server.baseUrl+"?track="+encodeURIComponent(id)+"&sound=off&sim=off&rpm=0",{waitUntil:"commit"});
      await page.waitForFunction(()=>window.__millOpening?.active,null,{timeout:30000,polling:"raf"});
      const result=await page.evaluate(recordRefinement,device.viewport);
      const video=id+".mp4";
      // MediaRecorder timestamps real presentations. Hold the previous presented
      // frame across stalls in the portable constant-rate copy. The luma gate
      // measures the unencoded originals, including the first frame after a stall.
      execFileSync("ffmpeg",["-hide_banner","-loglevel","error","-y","-i",file,"-an","-vf","fps=30",
        "-c:v","libx264","-threads","2","-preset","veryfast","-crf","17","-pix_fmt","yuv420p",join(output,video)]);
      const fps=execFileSync("ffprobe",["-v","error","-select_streams","v:0","-show_entries","stream=avg_frame_rate",
        "-of","default=nw=1:nk=1",join(output,video)],{encoding:"utf8"}).trim();
      if(fps!=="30/1")throw Error("Refinement video is not 30 fps: "+fps);
      unlinkSync(file);
      rows.push({id,...result,video});
      writeFileSync(join(output,"stream.json"),JSON.stringify({rows},null,2)+"\n");
      console.log(id,"worst block luma",(result.maxBlockLumaFraction*100).toFixed(3)+"%",result.frames,"samples");
    }finally{closeSync(fd);await context.close();}
  }
  return rows.every(r=>r.passed);
}

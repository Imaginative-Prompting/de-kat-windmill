// The standalone opening has no UI overlay. Time the first painted frame on the release gate's cold link.
export async function measurePacket(webkit, server, device) {
  let browser;
  try {
    browser = await webkit.launch();
    const {viewport,deviceScaleFactor,isMobile,hasTouch}=device;
    const page=await browser.newPage({viewport,deviceScaleFactor,isMobile,hasTouch});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    server.setLedger([]);
    await page.addInitScript(()=>{
      function watch() {
        if (window.__windmillOpening?.frames>0) requestAnimationFrame(()=>{window.__packetPaint=performance.now();});
        else requestAnimationFrame(watch);
      }
      requestAnimationFrame(watch);
    });
    await page.goto(server.baseUrl,{waitUntil:"commit"});
    await page.waitForFunction(()=>window.__packetPaint || document.body?.dataset.failure,null,{timeout:90000});
    const result=await page.evaluate(()=>{
      if(document.body.dataset.failure)throw new Error(document.body.dataset.failure);
      const scene=window.__windmillOpening;
      return {ms:window.__packetPaint,epoch:performance.timeOrigin+window.__packetPaint,track:scene.track,yaw:scene.yaw};
    });
    const wire=server.wireAt(result.epoch,true);
    const x=viewport.width/2,y=viewport.height/2;
    await page.mouse.move(x,y);await page.mouse.down();
    await page.mouse.move(x+60,y,{steps:4});await page.mouse.up();
    const looked=await page.waitForFunction(yaw=>Math.abs(window.__windmillOpening.yaw-yaw)>.01,result.yaw,{timeout:1000}).then(()=>true,()=>false);
    return {track:result.track,ms:result.ms,...wire,looked,errors};
  } finally {try { await browser?.close(); } finally { await server.close(); }}
}

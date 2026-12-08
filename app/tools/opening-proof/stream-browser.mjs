// Runs in the quiet WebKit proof context. The lossless measurement precedes video
// encoding. Integrate the six-pixel Gaussian over each 32-pixel display block.
export async function recordRefinement({width,height}) {
  const w=width*3,h=height*3, block=32, radius=24, nx=Math.ceil(w/block),ny=Math.ceil(h/block);
  const early=window.__millOpening;
  if(!early?.active)throw Error("Missed the first complete scene");
  const make=(x,y)=>{const c=document.createElement("canvas");c.width=x;c.height=y;return c;};
  const native=early.canvas, image=make(native.width,native.height), ctx=image.getContext("2d",{alpha:false});
  const earlyCopy=make(image.width,image.height), lateCopy=make(image.width,image.height);
  const g=make(nx,h).getContext("webgl2",{antialias:false,depth:false,alpha:false});
  if(!g)throw Error("WebGL2 required for linear-light measurements");
  g.disable(g.DITHER);
  g.pixelStorei(g.UNPACK_COLORSPACE_CONVERSION_WEBGL,g.NONE);
  const vertex=`#version 300 es
  void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(2.*p-1.,0,1);}`;
  const prefix=`#version 300 es
  precision highp float; uniform sampler2D src; uniform float fullWeight[80],lastWeight[80]; out vec4 o;
  vec4 packY(float y){float v=floor(clamp(y,0.,1.)*65535.+.5);return vec4(floor(v/256.),mod(v,256.),0.,255.)/255.;}
  `;
  function program(body){
    const p=g.createProgram();
    for(const [type,code] of [[g.VERTEX_SHADER,vertex],[g.FRAGMENT_SHADER,prefix+body]]){
      const s=g.createShader(type);g.shaderSource(s,code);g.compileShader(s);
      if(!g.getShaderParameter(s,g.COMPILE_STATUS))throw Error(g.getShaderInfoLog(s));
      g.attachShader(p,s);
    }
    g.linkProgram(p);if(!g.getProgramParameter(p,g.LINK_STATUS))throw Error(g.getProgramInfoLog(p));
    return p;
  }
  const horizontal=program(`void main(){
    int b=int(gl_FragCoord.x), y=int(gl_FragCoord.y), n=min(32,${w}-32*b);float s=0.;
    for(int i=0;i<80;i++){int x=clamp(32*b+i-24,0,${w}-1);vec3 c=texture(src,(vec2(x,y)+.5)/vec2(${w}.,${h}.)).rgb;
      vec3 linear=mix(c/12.92,pow((c+.055)/1.055,vec3(2.4)),step(vec3(.04045),c));
      s+=dot(linear,vec3(.2126729,.7151522,.072175))*(n==32?fullWeight[i]:lastWeight[i]);}
    o=packY(s);}`);
  const vertical=program(`void main(){int x=int(gl_FragCoord.x),b=int(gl_FragCoord.y),n=min(32,${h}-32*b);float s=0.;
    for(int i=0;i<80;i++){int y=clamp(32*b+i-24,0,${h}-1);vec2 v=texelFetch(src,ivec2(x,y),0).rg;
      s+=(256.*v.r+v.g)*255./65535.*(n==32?fullWeight[i]:lastWeight[i]);}o=packY(s);}`);
  function weights(count){
    const gaussian=Array.from({length:2*radius+1},(_,i)=>Math.exp(-.5*((i-radius)/6)**2));
    const sum=gaussian.reduce((a,b)=>a+b,0);
    return Float32Array.from({length:block+2*radius},(_,i)=>{
      let weight=0;for(let j=0;j<count;j++)weight+=gaussian[i-j]??0;
      return weight/(sum*count);
    });
  }
  for(const [p,n] of [[horizontal,w],[vertical,h]]){
    g.useProgram(p);g.uniform1fv(g.getUniformLocation(p,"fullWeight[0]"),weights(32));
    g.uniform1fv(g.getUniformLocation(p,"lastWeight[0]"),weights(n%32||32));
  }
  function texture(w,h,filter){
    const t=g.createTexture();g.bindTexture(g.TEXTURE_2D,t);
    g.texImage2D(g.TEXTURE_2D,0,g.RGBA,w,h,0,g.RGBA,g.UNSIGNED_BYTE,null);
    for(const key of [g.TEXTURE_MIN_FILTER,g.TEXTURE_MAG_FILTER])g.texParameteri(g.TEXTURE_2D,key,filter);
    for(const key of [g.TEXTURE_WRAP_S,g.TEXTURE_WRAP_T])g.texParameteri(g.TEXTURE_2D,key,g.CLAMP_TO_EDGE);
    return t;
  }
  const input=texture(image.width,image.height,g.LINEAR), intermediate=texture(nx,h,g.NEAREST);
  const fbo=g.createFramebuffer();g.bindFramebuffer(g.FRAMEBUFFER,fbo);
  g.framebufferTexture2D(g.FRAMEBUFFER,g.COLOR_ATTACHMENT0,g.TEXTURE_2D,intermediate,0);
  if(g.checkFramebufferStatus(g.FRAMEBUFFER)!==g.FRAMEBUFFER_COMPLETE)throw Error("Incomplete luma buffer");
  const buf=new Uint8Array(nx*ny*4),previous=new Uint16Array(nx*ny);
  let count=0,worst=0,worstBlock=null,previousTime,largestInterval=0;
  function measure(ms){
    g.bindFramebuffer(g.FRAMEBUFFER,fbo);g.viewport(0,0,nx,h);g.useProgram(horizontal);
    g.bindTexture(g.TEXTURE_2D,input);g.texSubImage2D(g.TEXTURE_2D,0,0,0,g.RGBA,g.UNSIGNED_BYTE,image);
    g.drawArrays(g.TRIANGLES,0,3);
    g.bindFramebuffer(g.FRAMEBUFFER,null);g.viewport(0,0,nx,ny);g.useProgram(vertical);
    g.bindTexture(g.TEXTURE_2D,intermediate);g.drawArrays(g.TRIANGLES,0,3);
    g.readPixels(0,0,nx,ny,g.RGBA,g.UNSIGNED_BYTE,buf);
    for(let i=0;i<previous.length;i++){
      const v=buf[4*i]*256+buf[4*i+1], delta=Math.abs(previous[i]-v)/65535;
      if(count && delta>worst){worst=delta;worstBlock={x:i%nx*32,y:Math.floor(i/nx)*32,ms,frame:count};}
      previous[i]=v;
    }
    if(count)largestInterval=Math.max(largestInterval,ms-previousTime);
    previousTime=ms;count++;
  }
  let earlyDraw=false,lateDraw=false,late;
  const hooks=[];
  function copyFrame(view,target,mark){
    const renderer=view.renderer,original=renderer.render,ctx=target.getContext("2d",{alpha:false});
    renderer.render=function(scene,cam){
      const value=original.call(this,scene,cam);
      if(scene===view.scene && cam===view.camera && !this.getRenderTarget()){ctx.drawImage(this.domElement,0,0);mark();}
      return value;
    };
    hooks.push(()=>renderer.render=original);
  }
  copyFrame(early.scene.view,earlyCopy,()=>earlyDraw=true);early.scene.sample({});
  const stream=image.captureStream(30);
  const mime=["video/mp4;codecs=avc1.42E01E","video/mp4","video/webm;codecs=vp8"].find(m=>MediaRecorder.isTypeSupported(m));
  if(!mime || stream.getAudioTracks().length)throw Error("A silent 30 fps recorder is required");
  const video=new MediaRecorder(stream,{mimeType:mime,videoBitsPerSecond:12000000});
  let pending=Promise.resolve();
  video.ondataavailable=e=>{if(e.data.size)pending=pending.then(async()=>{
    const base64=await new Promise((ok,no)=>{const reader=new FileReader();reader.onload=()=>ok(reader.result.split(",")[1]);reader.onerror=no;reader.readAsDataURL(e.data);});
    await window.__saveVideoChunk(base64);
  });};
  const stopped=new Promise(resolve=>{video.onstop=resolve;});
  video.start(2000);
  const start=performance.now();let lastBin=-1,settled=0;
  try{
    while(settled<3){
      const now=await new Promise(requestAnimationFrame),ms=now-start;
      if(ms>240000)throw Error("Refinement recording did not settle");
      if(window.__windmill && !late){
        late=window.__windmill;
        late.pose({sailDeg:0,capYawDeg:-101});late.wind.time.value=0;
        late.tour.idleSeconds=1e9;late.tour.idle=0;late.highlighter.clear();late.highlighter.set=()=>{};late.highlighter.pulse=()=>{};
        copyFrame(late.view,lateCopy,()=>lateDraw=true);
      }
      const bin=Math.floor(ms*30/1000);
      if(bin===lastBin || !earlyDraw)continue;
      lastBin=bin;ctx.globalAlpha=1;
      if(lateDraw)ctx.drawImage(lateCopy,0,0);
      const opacity=early.active?Number(getComputedStyle(early.canvas).opacity):0;
      if(opacity>0){ctx.globalAlpha=opacity;ctx.drawImage(earlyCopy,0,0);ctx.globalAlpha=1;}
      measure(ms);
      if(!early.active && lateDraw && late.loading.allReady())settled++;
    }
  }finally{
    video.stop();await stopped;await pending;for(const t of stream.getTracks())t.stop();for(const f of hooks)f();
    g.getExtension("WEBGL_lose_context")?.loseContext();
  }
  return {mime,width:w,height:h,frames:count,elapsedMs:previousTime,largestSampleIntervalMs:largestInterval,
    maxBlockLumaFraction:worst,worstBlock,refinedMaps:early.refinedMaps,passed:count>2 && !!lateDraw && worst<=.02};
}

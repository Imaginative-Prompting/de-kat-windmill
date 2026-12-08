// From the hand-over the opening view's moving parts follow the full app's. What they differ by at the start comes out
// gently, and a jump on the app's side (the picture froze while it built, or the simulation's message came late) is not
// shown as one: the sails go on from where they were drawn and catch up. Only drawn frames count, never the clock.
import { Quaternion } from "three";

const identity=new Quaternion();
/** The turn (rad) from one pose of a shaft to the next, about its own +Y (model/rig.ts turns every shaft so). */
function turn(from,to){
  const m=from.clone().invert().multiply(to);
  return 2*Math.atan2(m.w<0?-m.y:m.y,Math.abs(m.w));
}

/** pairs: [{id, part, src}] as drawn now; rate: the sails' speed (rad/s) as drawn. Returns step(seconds since the last
 * frame), which says whether the two now agree. */
export function follower(pairs,rate){
  const bindings=pairs.map(({id,part,src})=>({id,part,src,
    dq:src.quaternion.clone().invert().multiply(part.quaternion),dp:part.position.clone().sub(src.position),
    last:src.quaternion.clone()}));
  const sails=bindings.find(b=>b.id==="windshaft"),speed=Math.abs(rate),way=Math.sign(rate)||1;
  // The cap may stand far round from where the opening showed it (the live wind): it swings there on its own, eased and
  // at about 20 degrees a second, as a cap being winded, not in the three quarters of a second the rest takes.
  const cap=bindings.find(b=>b.id==="cap"),geared=bindings.filter(b=>b!==cap);
  const capSpan=cap?Math.min(6,Math.max(.75,2*Math.acos(Math.min(1,Math.abs(cap.dq.w)))/.35)):.75;
  let blend=0,span=.75,capBlend=0;
  // The difference comes out at under a third of the sails' own speed: they are slowed or hurried, never turned back.
  const restart=()=>{
    blend=0;
    span=sails && speed>.05 ? Math.min(4.5,Math.max(.75,2*Math.acos(Math.min(1,Math.abs(sails.dq.w)))/(.3*speed))) : .75;
  };
  restart();
  return elapsed=>{
    let jumped=false;
    if(sails && speed>.05){
      const turned=way*turn(sails.last,sails.src.quaternion),due=speed*Math.min(elapsed,.1);
      if(turned<-.002 || turned>2*due+.03){
        const share=turned>0?due/turned:0; // a frame's worth of the jump is shown, the rest is made up; backwards, none
        for(const b of geared){
          const moved=b.last.clone().invert().multiply(b.src.quaternion);
          b.dq=b.src.quaternion.clone().invert().multiply(b.part.quaternion).multiply(identity.identity().slerp(moved,share));
          b.dp=b.part.position.clone().sub(b.src.position);
        }
        restart();jumped=true;
      }
    }
    const frame=Math.min(elapsed,1/30);
    if(!jumped)blend=Math.min(1,blend+frame/span);
    capBlend=Math.min(1,capBlend+frame/capSpan);
    for(const b of bindings){
      const mix=b===cap?capBlend*capBlend*(3-2*capBlend):blend;
      b.part.quaternion.copy(b.src.quaternion);
      b.part.position.copy(b.src.position);
      if(mix<1){
        b.part.quaternion.multiply(identity.identity().slerp(b.dq,1-mix));
        b.part.position.addScaledVector(b.dp,1-mix);
      }
      b.last.copy(b.src.quaternion);
    }
    return blend===1 && capBlend===1;
  };
}

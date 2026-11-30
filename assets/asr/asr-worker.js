/* Cyber-SHIP Gaze Lab: speech-to-text worker.
   Runs entirely in the browser: Silero VAD finds speech, Whisper (int8 ONNX, from sherpa-onnx)
   transcribes each stretch. Nothing leaves the computer.
   in:  {type:"run", id, pcm:Float32Array (16 kHz mono), t0:number (seconds of pcm[0] on the recording clock), model}
   out: {type:"progress", id, phase, f, msg} | {type:"line", id, seg} | {type:"done", id, segs, model} | {type:"error", id, message} */
importScripts("../ort/ort.wasm.min.js");
ort.env.wasm.wasmPaths = new URL("../ort/", self.location.href).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
ort.env.wasm.simd = true;

const BASE = new URL("./", self.location.href).href;
const CACHE = "cybership-asr-v1";

/* ---------- log-mel features (match kaldi-native-fbank WhisperFbank) ---------- */
function hz2mel(f){const fsp=200/3,minLog=1000,ml=minLog/fsp,ls=Math.log(6.4)/27;return f>=minLog?ml+Math.log(f/minLog)/ls:f/fsp;}
function mel2hz(m){const fsp=200/3,minLog=1000,ml=minLog/fsp,ls=Math.log(6.4)/27;return m>=ml?minLog*Math.exp(ls*(m-ml)):fsp*m;}
let T_=null;
function tables(){if(T_)return T_;const N=400,nb=201,win=new Float32Array(N),cs=new Float32Array(nb*N),sn=new Float32Array(nb*N),mel=new Float32Array(80*nb);
  for(let i=0;i<N;i++)win[i]=0.5-0.5*Math.cos(2*Math.PI*i/N);
  for(let k=0;k<nb;k++)for(let n=0;n<N;n++){const a=2*Math.PI*k*n/N;cs[k*N+n]=Math.cos(a);sn[k*N+n]=Math.sin(a);}
  const pts=[];for(let i=0;i<82;i++)pts.push(mel2hz(hz2mel(0)+(hz2mel(8000)-hz2mel(0))*i/81));
  for(let m=0;m<80;m++){const l=pts[m],c=pts[m+1],r=pts[m+2],en=2/(r-l);for(let k=0;k<nb;k++){const f=k*40,lo=(f-l)/(c-l),hi=(r-f)/(r-c);mel[m*nb+k]=Math.max(0,Math.min(lo,hi))*en;}}
  T_={win,cs,sn,mel};return T_;}
function logMel(x,padFrames){
  const N=400,H=160,nb=201,{win,cs,sn,mel}=tables(),L=x.length;
  const at=i=>i<0?x[Math.min(L-1,-i-1)]:i>=L?x[Math.max(0,2*L-i-1)]:x[i];
  const T=Math.max(1,Math.floor((L+H/2)/H)),fr=new Float32Array(N),pw=new Float32Array(nb),raw=new Float32Array(80*T);let mx=-Infinity;
  for(let t=0;t<T;t++){const o=t*H-120;for(let n=0;n<N;n++)fr[n]=at(o+n)*win[n];
    for(let k=0;k<nb;k++){let re=0,im=0;const b=k*N;for(let n=0;n<N;n++){re+=fr[n]*cs[b+n];im-=fr[n]*sn[b+n];}pw[k]=re*re+im*im;}
    for(let m=0;m<80;m++){let s=0;const b=m*nb;for(let k=0;k<nb;k++)s+=mel[b+k]*pw[k];const v=Math.log10(Math.max(s,1e-10));raw[m*T+t]=v;if(v>mx)mx=v;}}
  // pad zeros at the end so the model can find the end of text; cap at 3000 frames
  let TT=T+padFrames,keep=T;if(TT>3000){keep=Math.min(T,2950);TT=3000;}
  const out=new Float32Array(80*TT);
  for(let m=0;m<80;m++)for(let t=0;t<keep;t++)out[m*TT+t]=(Math.max(raw[m*T+t],mx-8)+4)/4;
  return {data:out,T:TT};
}

/* ---------- model loading (parts cached by the browser) ---------- */
async function getBuf(url){
  let c=null;try{c=await caches.open(CACHE);const hit=await c.match(url);if(hit)return await hit.arrayBuffer();}catch(e){c=null;}
  const r=await fetch(url);if(!r.ok)throw new Error("Could not load "+url.split("/").slice(-2).join("/")+" ("+r.status+")");
  if(c){try{await c.put(url,r.clone());}catch(e){}}
  return await r.arrayBuffer();
}
async function getModelFile(dir,spec,report){
  const out=new Uint8Array(spec.bytes);let o=0;
  for(const p of spec.parts){const b=new Uint8Array(await getBuf(dir+p));out.set(b,o);o+=b.length;report(b.length);}
  return out;
}
let M=null;
async function load(name,id){
  if(M&&M.name===name)return M;
  const dir=BASE+name+"/";const man=await (await fetch(dir+"model.json")).json();
  const total=man.files.encoder.bytes+man.files.decoder.bytes;let got=0;
  const rep=n=>{got+=n;post({type:"progress",id,phase:"load",f:got/total,msg:`Loading the speech model (${Math.round(got/1e6)} of ${Math.round(total/1e6)} MB, once only)`});};
  const opt={executionProviders:["wasm"],graphOptimizationLevel:"all"};
  const vad=await ort.InferenceSession.create(new Uint8Array(await getBuf(BASE+"silero_vad.onnx")),opt);
  const enc=await ort.InferenceSession.create(await getModelFile(dir,man.files.encoder,rep),opt);
  const dec=await ort.InferenceSession.create(await getModelFile(dir,man.files.decoder,rep),opt);
  const tok=new TextDecoder().decode(await getBuf(dir+man.files.tokens)).split("\n").reduce((m,l)=>{const s=l.trim().split(" ");if(s.length===2)m[+s[1]]=s[0];return m;},{});
  M={name,vad,enc,dec,tok,layers:+(man.layers||0)};return M;
}

/* ---------- voice activity ---------- */
async function findSpeech(x,id){
  // Silero VAD with hysteresis (start above 0.45, end below 0.30), then merge close stretches
  const W=512,sr=16000,on=0.45,off=0.30,minSil=0.4*sr,minSp=0.25*sr,maxSp=14*sr,padA=0.2*sr,padB=0.25*sr;
  let h=new ort.Tensor("float32",new Float32Array(128),[2,1,64]),c=new ort.Tensor("float32",new Float32Array(128),[2,1,64]);
  const raw=[];let start=-1,lastSp=-1;const n=Math.floor(x.length/W);
  for(let i=0;i<n;i++){
    const r=await M.vad.run({x:new ort.Tensor("float32",x.subarray(i*W,(i+1)*W),[1,W]),h,c});h=r.new_h;c=r.new_c;
    const p=r.prob.data[0],pos=i*W;
    if(start<0){if(p>=on){start=pos;lastSp=pos+W;}}
    else{if(p>=off)lastSp=pos+W;
      if(pos+W-lastSp>=minSil||pos+W-start>=maxSp){if(lastSp-start>=minSp)raw.push([start,lastSp]);start=-1;}}
    if(i%200===0)post({type:"progress",id,phase:"vad",f:i/n,msg:"Finding speech"});
  }
  if(start>=0&&lastSp-start>=minSp)raw.push([start,lastSp]);
  const segs=[];for(const s of raw){const l=segs[segs.length-1];if(l&&s[0]-l[1]<0.8*sr&&s[1]-l[0]<=maxSp)l[1]=s[1];else segs.push([s[0],s[1]]);}
  return segs.map(([a,b])=>[Math.max(0,a-padA),Math.min(x.length,b+padB)]);
}

/* ---------- Whisper greedy decoding (English-only model) ---------- */
const SOT=50257,EOT=50256,NO_TS=50362,NO_SPEECH=50361,TRANSLATE=50357,BLANK=220;
function b64bytes(s){const b=atob(s);const u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u;}
async function transcribe(seg){
  const f=logMel(seg,1500);
  const e=await M.enc.run({mel:new ort.Tensor("float32",f.data,[1,80,f.T])});
  const ck=e.n_layer_cross_k,cv=e.n_layer_cross_v,[L,,,D]=ck.dims;
  let sk=new ort.Tensor("float32",new Float32Array(L*448*D),[L,1,448,D]),sv=new ort.Tensor("float32",new Float32Array(L*448*D),[L,1,448,D]);
  let tokens=[SOT,NO_TS],offset=0;const out=[];
  for(let step=0;step<200;step++){
    const r=await M.dec.run({tokens:new ort.Tensor("int64",BigInt64Array.from(tokens.map(BigInt)),[1,tokens.length]),in_n_layer_self_k_cache:sk,in_n_layer_self_v_cache:sv,n_layer_cross_k:ck,n_layer_cross_v:cv,offset:new ort.Tensor("int64",BigInt64Array.from([BigInt(offset)]),[1])});
    sk=r.out_n_layer_self_k_cache;sv=r.out_n_layer_self_v_cache;offset+=tokens.length;
    const V=r.logits.dims[2],lg=r.logits.data,b=(r.logits.dims[1]-1)*V;
    let best=-1,bv=-Infinity;for(let k=0;k<V;k++){if(k===NO_TS||k===SOT||k===NO_SPEECH||k===TRANSLATE||k>=50257&&k!==EOT)continue;if(step===0&&(k===EOT||k===BLANK))continue;const v=lg[b+k];if(v>bv){bv=v;best=k;}}
    if(best===EOT||best<0)break;
    out.push(best);tokens=[best];
    if(out.length>=6&&out.slice(-3).join()===out.slice(-6,-3).join())break; // stop on a repeating loop
  }
  const parts=out.map(t=>M.tok[t]).filter(Boolean).map(b64bytes);const len=parts.reduce((a,p)=>a+p.length,0),u=new Uint8Array(len);let o=0;parts.forEach(p=>{u.set(p,o);o+=p.length;});
  return new TextDecoder().decode(u).trim();
}

/* ---------- clean-up: drop filler hallucinations, fix common bridge mishearings ---------- */
const FILLERS=new Set(["you","thank you","thanks","oh","hello everyone","bye","so","uh","um","hmm","the","to the","and","[static]","[inaudible]","[music]","[silence]","[blank_audio]"]);
const HALLU=/^(we'll see you (in the )?next (video|time)|thanks? (you )?for watching|please subscribe|subtitles by)/i;
const FIXES=[[/\b(ryder|rider|rutter)\b/gi,"rudder"],[/\bhard to (pour|pore|ball|bore|pull)\b/gi,"hard to port"],[/\bstaring (pumps?|gear)\b/gi,"steering $1"],[/\bstirring (pumps?|gear)\b/gi,"steering $1"],[/\btag ?boats?\b/gi,"tugboats"],[/\bjackals?\b/gi,"shackles"],[/\bports and\b/gi,"port and"],[/\brachel turn\b/gi,"rate of turn"]];
function clean(t){let s=t.replace(/[\[(][^\])]*[\])]/g," ").replace(/\s+/g," ").trim();if(HALLU.test(s))s="";const raw=s;for(const [a,b] of FIXES)s=s.replace(a,b);if(raw[0]&&raw[0]===raw[0].toUpperCase())s=s.charAt(0).toUpperCase()+s.slice(1);return {text:s,raw};}

const post=m=>self.postMessage(m);
self.onmessage=async ev=>{const m=ev.data;if(m.type!=="run")return;const id=m.id;
  try{
    await load(m.model||"small.en",id);
    const x=m.pcm,segs=await findSpeech(x,id),res=[];
    for(let i=0;i<segs.length;i++){
      post({type:"progress",id,phase:"asr",f:i/segs.length,msg:`Transcribing ${i+1} of ${segs.length}`});
      const [a,b]=segs[i],d=(b-a)/16000,txt=await transcribe(x.subarray(a,b));
      const {text,raw}=clean(txt);if(!text||(FILLERS.has(text.toLowerCase().replace(/[ .!?,]+$/,""))&&d<2.5))continue;
      const seg={t0:+(m.t0+a/16000).toFixed(2),t1:+(m.t0+b/16000).toFixed(2),text};if(raw!==text)seg.raw=raw;
      res.push(seg);post({type:"line",id,seg});
    }
    post({type:"done",id,segs:res,model:"Whisper "+M.name+" (int8) + Silero VAD, in browser"});
  }catch(err){post({type:"error",id,message:String(err&&err.message||err)});}
};

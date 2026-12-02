// The detector's web page (served at /), laid out for a projector: the camera frame with
// its boxes fills most of the screen, and a side panel shows the prompt, whether it is in
// view, the prompt buttons and where the time per frame goes. The board sends the camera
// JPEG untouched (/frame.jpg, with that frame's detections in the X-Meta header) and the
// browser draws the boxes; nothing is re-encoded on the board. Preview it without a board:
// python -m tinyseek.deploy.page_preview (README, section 7).
#pragma once

namespace det {

static const char kIndexHtml[] = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>tinyseek detector</title>
<style>
:root{--bg:#0b0d10;--panel:#161a20;--line:#2a313b;--fg:#eef1f4;--dim:#9aa4b1;--hit:#3ddc84;--low:#8b95a3;--err:#ff7b72;
--c-dec:#6ea8fe;--c-pre:#c792ea;--c-inf:#ffb454}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--fg);font:16px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:20px;padding:20px}
#view{position:relative;min-width:0;min-height:0;background:#000;border-radius:12px;overflow:hidden;display:flex}
canvas{width:100%;height:100%;object-fit:contain;display:block}
#nosig{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:var(--dim);font-size:22px;background:rgba(0,0,0,.55)}
#nosig[hidden]{display:none}
#side{display:flex;flex-direction:column;gap:14px;min-width:0;min-height:0;overflow-y:auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.lbl{color:var(--dim);font-size:13px;letter-spacing:.06em;text-transform:uppercase}
#brand{display:flex;justify-content:space-between;align-items:center;color:var(--dim);font-size:14px}
#dot{width:10px;height:10px;border-radius:50%;background:var(--low);display:inline-block;margin-right:6px}
#dot.on{background:var(--hit)}
#prompt{font-size:44px;font-weight:650;line-height:1.1;overflow-wrap:anywhere}
#verdict{font-size:30px;font-weight:650;color:var(--dim)}
#verdict.hit{color:var(--hit)}
#score{color:var(--dim);font-variant-numeric:tabular-nums}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
button{font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:10px 16px;cursor:pointer}
button:hover{border-color:var(--dim)}
button:focus-visible,input:focus-visible{outline:2px solid var(--c-dec);outline-offset:2px}
.big{font-size:20px;font-weight:600;flex:1 1 auto}
.big.on{background:var(--hit);border-color:var(--hit);color:#06130b}
.small{font-size:14px;padding:6px 10px;color:var(--dim)}
.small.on{color:var(--fg);border-color:var(--fg)}
input[type=text]{flex:1;min-width:120px;font:inherit;padding:10px 12px;border-radius:10px;border:1px solid var(--line);background:var(--bg);color:var(--fg)}
#msg{min-height:1.4em;color:var(--dim);font-size:14px}
#msg.err{color:var(--err)}
#fps{font-size:30px;font-weight:650;font-variant-numeric:tabular-nums}
#bar{display:flex;height:14px;border-radius:7px;overflow:hidden;background:var(--line);margin:8px 0}
#bar i{display:block;height:100%}
.key{display:flex;justify-content:space-between;font-size:14px;color:var(--dim);font-variant-numeric:tabular-nums}
.key b{font-weight:500;color:var(--fg)}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
details{color:var(--dim);font-size:13px}
summary{cursor:pointer}
pre{margin:8px 0 0;font:12px/1.45 ui-monospace,Consolas,monospace;white-space:pre-wrap;word-break:break-word}
label{color:var(--dim);font-size:14px}
@media (max-width:900px){html,body{height:auto}body{grid-template-columns:1fr;padding:12px}#view{aspect-ratio:4/3}#prompt{font-size:34px}}
</style></head><body>
<div id="view"><canvas id="cv" width="800" height="600"></canvas><div id="nosig">waiting for the camera</div></div>
<div id="side">
<div id="brand"><span><span id="dot"></span>tinyseek on ESP32-S3</span><span id="state"></span></div>
<div class="card"><div class="lbl">Looking for</div><div id="prompt">?</div>
<div id="verdict">waiting</div><div id="score">&nbsp;</div></div>
<div class="card"><div class="lbl">Detectors on the card</div>
<div class="row" id="main" style="margin-top:8px"></div><div class="row" id="more" style="margin-top:8px"></div>
<form class="row" id="form" style="margin-top:10px"><input type="text" id="name" placeholder="type a prompt" autocomplete="off" aria-label="Prompt">
<button type="submit">Detect</button></form><div id="msg"></div></div>
<div class="card"><div class="lbl">Speed</div><div><span id="fps">0.00</span> <span class="lbl">frames per second</span></div>
<div id="bar" role="img" aria-label="Time per frame by stage"><i id="b-dec" style="background:var(--c-dec)"></i><i id="b-pre" style="background:var(--c-pre)"></i><i id="b-inf" style="background:var(--c-inf)"></i></div>
<div class="key"><span><span class="sw" style="background:var(--c-dec)"></span>read the image</span><b id="t-dec">-</b></div>
<div class="key"><span><span class="sw" style="background:var(--c-pre)"></span>resize</span><b id="t-pre">-</b></div>
<div class="key"><span><span class="sw" style="background:var(--c-inf)"></span>neural network</span><b id="t-inf">-</b></div>
<div class="key"><span>whole frame</span><b id="t-lat">-</b></div></div>
<label><input type="checkbox" id="all"> show low-score boxes</label>
<details><summary>Board details</summary><pre id="info"></pre></details>
</div><script>
const $=id=>document.getElementById(id),cv=$('cv'),cx=cv.getContext('2d');
let have=-1,last=null,img=null,lastAt=0,active='';
function css(n){return getComputedStyle(document.documentElement).getPropertyValue(n).trim()}
function draw(){
  if(!img||!last)return;
  if(cv.width!==img.width||cv.height!==img.height){cv.width=img.width;cv.height=img.height}
  cx.drawImage(img,0,0);
  const all=$('all').checked,lw=Math.max(3,cv.width/200),fs=Math.round(cv.width/32);
  cx.font='600 '+fs+'px system-ui,sans-serif';cx.textBaseline='top';
  for(const d of last.dets.slice().sort((a,b)=>a.s-b.s)){
    const hit=d.s>=last.thr;if(!hit&&!all)continue;
    const col=hit?css('--hit'):css('--low');
    cx.strokeStyle=col;cx.lineWidth=hit?lw:lw/2;cx.strokeRect(d.x,d.y,d.w,d.h);
    const text=(hit?(last.prompt||'')+' ':'')+d.s.toFixed(2),tw=cx.measureText(text).width+fs*.5;
    const tx=Math.max(0,Math.min(cv.width-tw,d.x-lw/2)),ty=d.y-fs*1.25<0?d.y+lw:d.y-fs*1.25;
    cx.fillStyle=col;cx.fillRect(tx,ty,tw,fs*1.25);
    cx.fillStyle='#06130b';cx.fillText(text,tx+fs*.25,ty+fs*.14);
  }
}
function ms(v){return v>=1000?(v/1000).toFixed(2)+' s':Math.round(v)+' ms'}
function show(m){
  const best=m.dets.reduce((a,d)=>Math.max(a,d.s),0),n=m.dets.filter(d=>d.s>=m.thr).length;
  const v=$('verdict');v.className=m.hit?'hit':'';
  v.textContent=m.ok?(m.hit?(n>1?n+' in view':'In view'):'Not in view'):'Frame error';
  $('score').textContent=m.ok?(m.dets.length?'best score '+best.toFixed(2):'no candidates')+' · reports at '+m.thr.toFixed(2):(m.error||'');
  $('fps').textContent=m.fps.toFixed(2);
  const t=m.t,sum=(t.dec+t.pre+t.inf)||1;
  $('b-dec').style.width=(t.dec/sum*100)+'%';$('b-pre').style.width=(t.pre/sum*100)+'%';$('b-inf').style.width=(t.inf/sum*100)+'%';
  $('t-dec').textContent=ms(t.dec);$('t-pre').textContent=ms(t.pre);$('t-inf').textContent=ms(t.inf);$('t-lat').textContent=ms(t.lat);
}
async function tick(){
  try{
    const r=await fetch('/frame.jpg?have='+have,{cache:'no-store'});
    if(r.status===200){
      const m=JSON.parse(r.headers.get('X-Meta')),b=await r.blob(),u=URL.createObjectURL(b),i=new Image();
      i.onload=()=>{img=i;last=m;have=m.n;lastAt=Date.now();draw();show(m);URL.revokeObjectURL(u)};
      i.onerror=()=>URL.revokeObjectURL(u);i.src=u;
    }
    $('dot').className='on';
  }catch(e){$('dot').className=''}
  const stale=!lastAt||Date.now()-lastAt>5000;
  $('nosig').hidden=!stale;if(stale&&lastAt)$('nosig').textContent='no new frame from the board';
  setTimeout(tick,150);
}
function chips(list){
  const main=$('main'),more=$('more');main.textContent='';more.textContent='';
  for(const p of list){
    const b=document.createElement('button'),big=!/_\d+$/.test(p);
    b.className=(big?'big':'small')+(p===active?' on':'');b.textContent=p;b.onclick=()=>ask(p);
    (big?main:more).appendChild(b);
  }
}
async function status(){
  try{
    const s=await (await fetch('/status.json',{cache:'no-store'})).json();
    active=s.prompt||'';$('prompt').textContent=active||'(no model)';
    $('state').textContent=s.state==='running'?(s.message||''):s.state+(s.message?': '+s.message:'');
    chips(s.available||[]);
    $('info').textContent=JSON.stringify({settings:s.settings,model:s.model,mem:s.mem,wifi:s.wifi},null,1);
  }catch(e){}
  setTimeout(status,2000);
}
async function ask(name){
  const msg=$('msg');msg.className='';msg.textContent='switching to '+name+' …';
  try{
    const r=await (await fetch('/prompt?name='+encodeURIComponent(name),{cache:'no-store'})).json();
    msg.className=r.ok?'':'err';
    msg.textContent=r.message+(r.ok?'':'  On the card: '+((r.available||[]).join(', ')||'none'));
    if(r.ok){active=r.prompt||name.trim().toLowerCase();$('prompt').textContent=active;$('name').value=''}
    if(r.available)chips(r.available);
    const shown=msg.textContent;
    if(r.ok)setTimeout(()=>{if(msg.textContent===shown)msg.textContent=''},3000);
  }catch(e){msg.className='err';msg.textContent='no answer from the board'}
}
$('form').onsubmit=e=>{e.preventDefault();const v=$('name').value;if(v.trim())ask(v)};
$('all').onchange=draw;
document.addEventListener('keydown',e=>{
  if(e.key!=='f'||e.target.tagName==='INPUT')return;
  if(document.fullscreenElement)document.exitFullscreen();else if(document.documentElement.requestFullscreen)document.documentElement.requestFullscreen().catch(()=>{});
});
tick();status();
</script></body></html>
)HTML";

}  // namespace det

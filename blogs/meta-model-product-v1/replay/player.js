(() => {
'use strict';
const $=id=>document.getElementById('replay-'+id);
const els=Object.fromEntries(['dataset','head','count','prev','play','next','seek','position','step','delta','edits','diagrams','after','after-caption','diff-block','diff','json-after','chart','chart-summary','error'].map(k=>[k,$(k)]));
let data, cursor=1, timer=null;
const fmt=x=>x.toFixed(6);
const sign=x=>(x>0?'+':x<0?'−':'')+fmt(Math.abs(x));
const makeOption=(value,title)=>new Option(title,value);
const current=()=>data[Number(els.dataset.value)];
const frames=()=>current().heads[Number(els.head.value)];
const label=(f,start=false)=>(start?'起点':'第 '+f.round+' 轮')+' · '+fmt(f.score);
function image(which,f) {
 const a=els[which].querySelector('a'), img=a.querySelector('img');
 const s='replay/graphs/'+f.image+'.svg';
 if(img.getAttribute('src')!==s) img.src=s;
 a.href=s;
 img.alt=current().name+' H'+els.head.value+' · '+(f.round?'第 '+f.round+' 轮':'起点')+'架构图';
}
function sorted(o) {
 if(Array.isArray(o)) return o.map(sorted);
 if(o && typeof o==='object') return Object.fromEntries(Object.keys(o).sort().map(k=>[k,sorted(o[k])]));
 return o;
}
function chart(task, head, frame) {
 const root=els.chart;
 const ns='http://www.w3.org/2000/svg';
 const svg=document.createElementNS(ns,'svg');
 const tag=(k,a,t)=>{const n=document.createElementNS(ns,k);Object.entries(a).forEach(([k,v])=>n.setAttribute(k,v));if(t!==undefined)n.textContent=t;return n;};
 const put=(k,a,t)=>svg.appendChild(tag(k,a,t));
 const W=930,H=290,l=65,r=895,top=20,bottom=236;
 const rows=task.trace, scores=rows.flat(2), paid=scores.length;
 const min=Math.min(...scores,...task.heads.map(h=>h[0].score));
 const max=Math.max(...scores,...task.heads.map(h=>h[0].score));
 const span=max-min||.001, lo=min-.07*span, hi=max+.05*span;
 const X=n=>l+(r-l)*n/4096;
 const Y=n=>bottom-(bottom-top)*(n-lo)/(hi-lo);
 const styles={axis:'#9db5a9',grid:'#dae7df',strong:'#174b3b',muted:'#63796f',inactive:'#73928c',point:'#20786c',bound:'#a85e05'};
 svg.setAttribute('viewBox','0 0 '+W+' '+H);svg.setAttribute('role','img');
 svg.setAttribute('aria-label',task.name+' 验证 MSE。已评测 '+paid+'，预算4096。实测最低 '+fmt(Math.min(...scores))+'。');
 put('rect',{x:X(paid),y:top,width:r-X(paid),height:bottom-top,fill:'#f4f7f5'});
 for(let i=0;i<=4;i++){
  const value=lo+i*(hi-lo)/4,y=Y(value);
  put('line',{x1:l,x2:r,y1:y,y2:y,stroke:styles.grid});
  put('text',{x:l-8,y:y+5,'text-anchor':'end',fill:styles.muted,'font-size':13},value.toFixed(3));
 }
 for(const count of [0,1024,2048,3072,4096]){
  const x=X(count);put('line',{x1:x,x2:x,y1:top,y2:bottom,stroke:styles.grid});
  put('text',{x,y:bottom+19,'text-anchor':'middle',fill:styles.muted,'font-size':13},String(count));
 }
 put('line',{x1:l,x2:r,y1:bottom,y2:bottom,stroke:styles.axis});put('line',{x1:l,x2:l,y1:top,y2:bottom,stroke:styles.axis});
 put('text',{x:(l+r)/2,y:279,'text-anchor':'middle',fill:styles.muted,'font-size':15},'全题候选评测数（每轮 4 路 × 8 次）');
 put('text',{x:l,y:14,fill:styles.muted,'font-size':13},'DEV MSE ↓');
 if(paid<3650)put('text',{x:(X(paid)+r)/2,y:(bottom+top)/2,'text-anchor':'middle',fill:styles.muted,'font-size':14},'未评测');
 const low=Math.min(...scores);
 put('line',{x1:l,x2:X(paid),y1:Y(low),y2:Y(low),stroke:styles.bound,'stroke-dasharray':'5 5','stroke-width':1.5});
 const marks=[[],[]];
 rows.forEach((round,i)=>round.forEach((leaf,h)=>leaf.forEach((v,j)=>{const x=X(i*32+h*8+j+1),y=Y(v);marks[h===head?1:0].push('M'+x.toFixed(2)+' '+y.toFixed(2)+'h.1');})));
 marks.forEach((p,i)=>put('path',{d:p.join(' '),fill:'none',stroke:i?styles.point:styles.inactive,'stroke-width':i?4:3,'stroke-linecap':'round',opacity:i?.56:.24}));
 const selected=task.heads[head];
 let d='M'+X(0)+' '+Y(selected[0].score);
 selected.slice(1).forEach(f=>{d+='H'+X(f.round*32)+'V'+Y(f.score);});d+='H'+X(paid);
 put('path',{d,fill:'none',stroke:styles.strong,'stroke-width':2.2});
 const x=X(frame.round*32),y=Y(frame.score);
 put('line',{x1:x,x2:x,y1:top,y2:bottom,stroke:styles.strong,'stroke-dasharray':'3 4',opacity:.6});
 const c=put('circle',{cx:x,cy:y,r:5.5,fill:styles.strong,stroke:'white','stroke-width':2});
 c.append(tag('title',{},'第 '+frame.round+' 轮 · '+fmt(frame.score)));
 root.replaceChildren(svg);
 els['chart-summary'].textContent=paid.toLocaleString('zh-CN')+' / 4,096 次实测 · 选中路线 '+(paid/4)+' 次 · 全题新候选已测最低 '+fmt(low);
}


function show() {
 const list=frames(), a=cursor?list[cursor-1]:null, b=list[cursor], n=list.length-1;
 els.count.textContent=current().rounds+' 轮已核对 · 本路 '+n+' 次结构替换';
 els.seek.min=n?'1':'0'; els.seek.max=String(n); els.seek.value=String(cursor);
 els.seek.setAttribute('aria-valuetext',cursor?('第 '+cursor+' 次结构替换，共 '+n+' 次'):'起点');
 els.position.value=cursor+' / '+n;
 els.prev.disabled=cursor<=1; els.next.disabled=cursor===n; els.play.disabled=n===0;
 els.step.textContent=cursor?('第 '+cursor+' 次替换 · 原第 '+b.round+' 轮'):'起点';
 els.delta.textContent=a?('DEV MSE：'+fmt(a.score)+' → '+fmt(b.score)+'（'+sign(b.score-a.score)+'）'):('起点 DEV MSE：'+fmt(b.score));
 els.edits.hidden=!a || !b.changes.length;
 els.edits.textContent=a?(b.changes.join('、')):'';
 els['diff-block'].hidden=!a;
 els.diagrams.classList.toggle('replay-one',true);
 if(a) {
  const parts=b.diff.map(s=>{const line=document.createElement('span');line.className=s.startsWith('+')?'diff-add':s.startsWith('-')?'diff-del':s.startsWith('@@')?'diff-range':'';line.textContent=s+'\n';return line;});
  els.diff.replaceChildren(...parts);
 }
 els['after-caption'].textContent='当前架构：'+label(b,!b.round);
 image('after',b);
 chart(current(),Number(els.head.value),b);
 els['json-after'].textContent=JSON.stringify(sorted(b.model),null,2);
 if(cursor<n) { const prefetch=new Image(); prefetch.src='replay/graphs/'+list[cursor+1].image+'.svg'; }
}
function pause(){
 if(timer!==null) clearInterval(timer);
 timer=null;els.play.textContent='播放';els.play.setAttribute('aria-pressed','false');
}
function set(v){cursor=Math.max(frames().length>1?1:0,Math.min(frames().length-1,v));show();}
function replay(){
 if(timer!==null){pause();return;}
 if(cursor===frames().length-1) set(1);
 els.play.textContent='暂停';els.play.setAttribute('aria-pressed','true');
 timer=setInterval(()=>{set(cursor+1);if(cursor>=frames().length-1)pause();},3300);
}
function selectHeads() {
 const old=els.head.value||'0';
 els.head.replaceChildren(...current().heads.map((v,i)=>makeOption(i,'H'+i+' · '+(v.length-1)+' 次替换')));
 els.head.value=old;set(1);
}
function wire(d){
 data=d;
 els.dataset.replaceChildren(...data.map((x,i)=>makeOption(i,x.name)));
 selectHeads();
 els.dataset.addEventListener('change',()=>{pause();selectHeads();});
 els.head.addEventListener('change',()=>{pause();set(1);});
 els.prev.addEventListener('click',()=>{pause();set(cursor-1);});
 els.next.addEventListener('click',()=>{pause();set(cursor+1);});
 els.play.addEventListener('click',replay);
 els.seek.addEventListener('input',()=>{pause();set(Number(els.seek.value));});
 document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();});
}
fetch('replay/data.json').then(r=>{if(!r.ok)throw Error('replay');return r.json();}).then(wire).catch(()=>{els.error.hidden=false;els.play.disabled=els.next.disabled=els.prev.disabled=els.seek.disabled=true;});
})();

'use strict';
const $=s=>document.getElementById(s), F=v=>v==null?'—':Number(v).toFixed(6);
const NS='http://www.w3.org/2000/svg';
function node(k,attrs={},text){const n=document.createElementNS(NS,k);for(const [a,b] of Object.entries(attrs))n.setAttribute(a,b);if(text!=null)n.textContent=text;return n;}
const ops={joint_attention:'联合注意力',cross_attention:'交叉注意力',self_attention:'自注意力',temporal_conv:'时间卷积',swiglu:'SwiGLU',concat_project:'拼接投影',sum:'求和',block:'块',resample_readout:'改动作读出',resample_node:'改算子',remove_depth:'删除节点',split_readout:'拆分读出',identity:'不改结构'};
const E=k=>ops[k]||k||'登记起点';
function graph(settings) {
 const m=settings.model,members=new Map(),groups=[],edges=[];
 const key=s=>s.split('.')[0], ref=r=>members.get(key(r));
 function add(id,label,sub,refs,hint){const level=refs.length?Math.max(...refs.map(x=>(ref(x)?.level??0)))+1:0;
 const q={id,label,sub,level,hint};members.set(id,q);(groups[level]??=[]).push(q);
 for(const x of [...new Set(refs)])if(ref(x))edges.push([ref(x),q,x]);}
 add('H0','历史状态','H0',[],1);add('R0','参考动作','R0',[],1);
 for(const n of m.nodes){const rr=Object.entries(n).flatMap(([k,v])=>k==='id'||k==='op'?[]:Array.isArray(v)?v:[v]).filter(r=>typeof r==='string'&&ref(r));add(n.id,E(n.op),n.id,rr,0);}
 const depth=groups.length; for(const [i,d] of m.readout.entries()){const id='out'+i;const q={id,label:'动作组 '+(i+1),sub:d.count+' 维 · '+d.pool,level:depth,hint:2};members.set(id,q);(groups[depth]??=[]).push(q);for(const x of d.sources)if(ref(x))edges.push([ref(x),q,x]);}
 const w=158,h=54,stepX=184,sp=82,margin=17;
 const H=sp*Math.max(...groups.map(g=>g.length))+24,W=stepX*groups.length-10;
 const svg=node('svg',{viewBox:'0 0 '+W+' '+H,role:'img','aria-label':'SuperMimic 当前架构图'});
 const def=node('defs'),a=node('marker',{id:'arr',viewBox:'0 0 10 10',refX:8,refY:5,markerWidth:6,markerHeight:6,orient:'auto'});
 a.append(node('path',{d:'M 0 0 L 10 5 L 0 10 z',fill:'#67827b'}));def.append(a);svg.append(def);
 groups.forEach((g,i)=>g.forEach((q,j)=>{q.x=margin+i*stepX;q.y=(H-g.length*sp)/2+j*sp+8;}));
 for(const [p,q,r] of edges){const x=p.x+w,y=p.y+h/2,t=q.y+h/2;const mid=x+(q.x-x)/2;
 const edge=node('path',{d:'M'+x+','+y+' C'+mid+','+y+' '+mid+','+t+' '+q.x+','+t,fill:'none',stroke:r.endsWith('.R')?'#ac784b':'#67827b','stroke-width':1.5,'marker-end':'url(#arr)'});edge.append(node('title',{},r+' → '+q.id));svg.append(edge);}
 for(const q of members.values()){svg.append(node('rect',{x:q.x,y:q.y,width:w,height:h,rx:6,fill:q.hint===1?'#e5efe8':q.hint===2?'#fff0da':'#edf2fc',stroke:'#a3b6ae'}));
 svg.append(node('text',{x:q.x+w/2,y:q.y+22,'text-anchor':'middle','font-size':15,fill:'#172b25'},q.label));svg.append(node('text',{x:q.x+w/2,y:q.y+41,'text-anchor':'middle','font-size':12,fill:'#4c6259'},q.sub));}
 $('graph').replaceChildren(svg);
}
function chart(d){
 const p=d.short_records;const lo=Math.min(d.reference,...p.map(v=>v[1]))-.002,hi=d.short_best+.003;const X=i=>64+i*723/d.short.n,Y=v=>198-(v-lo)*165/(hi-lo);
 const s=node('svg',{viewBox:'0 0 810 248',role:'img','aria-label':'4096 个实测新候选的累积最好回报'});
 const add=(k,a,t)=>s.append(node(k,a,t));
 for(let i=0;i<5;i++){let v=lo+(hi-lo)*i/4,x=X(i*1024),y=Y(v);add('line',{x1:64,x2:787,y1:y,y2:y,stroke:'#deebe3'});add('text',{x:56,y:y+4,'text-anchor':'end',class:'axis'},v.toFixed(3));add('text',{x,y:219,'text-anchor':'middle',class:'axis'},i*1024);}
 add('line',{x1:64,x2:787,y1:Y(d.reference),y2:Y(d.reference),stroke:'#7b8a82','stroke-dasharray':'5 4'});let path='M'+X(p[0][0])+','+Y(p[0][1]);for(const [i,v] of p.slice(1))path+=' H'+X(i)+' V'+Y(v);path+=' H'+X(d.short.n);
 add('path',{d:path,fill:'none',stroke:'#186550','stroke-width':2.8});add('text',{x:787,y:19,'text-anchor':'end',class:'axis'},'已测最高 '+F(d.short_best));add('text',{x:420,y:243,'text-anchor':'middle',class:'axis'},'实测新候选数');$('returns').replaceChildren(s);
}
function diff(a,b,k='$'){
 if(JSON.stringify(a)===JSON.stringify(b))return [];
 if(a==null||b==null||typeof a!=='object'||typeof b!=='object'||Array.isArray(a)||Array.isArray(b))return [{path:k,before:a,after:b}];
 return [...new Set([...Object.keys(a),...Object.keys(b)])].flatMap(x=>diff(a[x],b[x],k+'.'+x));
}
const make=(k,t)=>Object.assign(document.createElement(k),{textContent:t});
let D,head,i=0,timer=null;
function display(f,prev,title){
 $('current').textContent=title;
 $('model').textContent=JSON.stringify(f.model,null,2);
 $('diff').textContent=prev?JSON.stringify(diff(prev.model,f.model),null,2):'这是本谱系的登记起点。';
 graph(f.model);
}
function show(){
 $('seek').max=head.steps;$('seek').value=i;$('step').value=i+' / '+head.steps;
 $('prev').disabled=i===0;$('next').disabled=i===head.steps;$('play').disabled=head.steps===0;
 const f=head.frames[i];
 display(f,head.frames[i-1],(i?'第 '+i+' 步':'登记起点')+' · '+f.id+' · '+E(f.edit)+(f.short==null?'':' · 短训回报 '+F(f.short)));
}
function pause(){if(timer)clearInterval(timer);timer=null;$('play').textContent='播放';}
function choose(id){pause();head=D.heads.find(x=>x.head===id)||D.heads[0];$('head').value=head.head;i=0;show();
 $('parent').textContent='父结构 '+head.head+' · '+(head.parent_score==null?'本快照还没有核实的对照成绩':'DEV256 回报 '+F(head.parent_score))+'。点候选名称可单独查看结构和相对父结构的改动。';
 $('runs').replaceChildren(...head.variants.flatMap(v=>v.runs.map(r=>{
 let tr=make('tr'),td=make('td'),b=make('button',v.id); b.onclick=()=>{pause();display(v,head.frames.at(-1),'长训候选 '+v.id+' · '+E(v.edit)+' · DEV256 '+F(r.score));};td.append(b);tr.append(td,make('td',E(v.edit)),make('td',r.lr.toPrecision(5)),make('td',r.score==null?'尚无已核分数':F(r.score)));return tr;
 })));
}
fetch('data.json').then(x=>{if(!x.ok)throw Error('data');return x.json();}).then(d=>{
 D=d;const time=new Date(d.snapshot).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false});
 $('totals').textContent='短训 '+d.short.n.toLocaleString()+' / 4,096 次 · 32 个长训 head · '+d.long_scored+' / 128 个长训子设置已出分';
 $('totals').title='长训快照：'+time+'（北京时间）';
 for(const x of d.heads){$('head').append(new Option(x.head+' · '+x.steps+' 步',x.head));const row=make('tr'),td=make('td'),b=make('button',x.head);b.onclick=()=>{choose(x.head);$('ancestry').scrollIntoView();};td.append(b);row.append(td,make('td',x.steps),make('td',x.frames[0].id),make('td',x.variants.flatMap(v=>v.runs).filter(r=>r.score!=null).length+' / 4'));$('all').append(row);}
 $('head').onchange=()=>choose($('head').value);$('prev').onclick=()=>{pause();i=Math.max(0,i-1);show();};$('next').onclick=()=>{pause();i=Math.min(head.steps,i+1);show();};$('seek').oninput=e=>{pause();i=Number(e.target.value);show();};
 $('play').onclick=()=>{if(timer){pause();return;}if(i===head.steps)i=0;show();$('play').textContent='暂停';timer=setInterval(()=>{i++;show();if(i===head.steps)pause();},2700);};
 choose(d.heads[0].head);chart(d);
}).catch(()=>{$('error').hidden=false;$('totals').textContent='实测快照加载失败';});
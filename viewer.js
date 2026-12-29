'use strict';
let yawMode=false, magnify=false;
const $ = id => document.getElementById(id);
const ray = document.documentElement.dataset.study === 'ray';
const count = ray ? 13 : 64, start = ray ? 2 : 30000;
const width = ray ? 432 : 64, height = ray ? 240 : 64;
const last = Number($('seek').max);
const labels = ray ? {
  recent:'Last observed',visual:'Visual match',pose:'Nearest pose',single:'Single view',ray:'RGB ray fusion',
  latent_full:'Full ray pool',latent_merge:'Merged rays',freeze:'Frozen view',direct:'Direct projection'
} : {base:'Pretrained',lora:'LoRA',shift:'1 px shift',copy:'Frozen frame',reversed:'Reverse actions'};
const choices = Object.keys(labels).filter(k=>!['freeze','direct'].includes(k));
const canvases = ['ref','first','second'].map(id=>$(id));
for (const c of canvases) { c.width=width; c.height=height; }
const scene=$('scene'),route=$('route'),a=$('a'),b=$('b'),seek=$('seek');
for(let i=0;i<count;i++){
  const name=ray ? study.scenes[i].replaceAll('_',' ').replace(/\b[a-z]/g,s=>s.toUpperCase()) : 'City '+(i+start);
  scene.add(new Option(name,i+start));
}
scene.value=ray?'5':'30000';
for(const el of [a,b])for(const k of choices)el.add(new Option(labels[k],k));
a.value=ray?'latent_full':'shift'; b.value=ray?'latent_merge':'lora';
let frameSet,series,version=0,timer,axisMax,axisMin;
const metric = (v,d=2)=>Number(v).toFixed(d);
const scale = (x,lo,hi)=>lo+x*(hi-lo)/last;
const htmlRow = arr=>arr.map(s=>'<td>'+s+'</td>').join('');
function showMetrics(){
  const format=ray?['Strategy','PSNR ↑','SSIM ↑','LPIPS ↓','Final PSNR ↑','Direction match ↑']:['Method','Pixel MAE ↓','Frame Δ MAE ↓','PSNR ↑','Final MAE ↓'];
  let content='<thead><tr>'+format.map(f=>'<th>'+f+'</th>').join('')+'</tr></thead><tbody>';
  const rows=ray ? study[route.value].summary : Object.entries(study.summary[route.value]).map(([method,values])=>({method,...values}));
  for(const r of rows){
    const k=r.method,cls=(yawMode?k==='latent_merge':[a.value,b.value].includes(k))?'active':(!choices.includes(k)?'control':'');
    const numbers=ray?[metric(r.psnr),metric(r.ssim,4),metric(r.lpips,4),metric(r.end_psnr),metric(r.correct_sign*100,1)+'%'] :
      [metric(r.mae,5),metric(r.delta_mae,5),metric(r.psnr),metric(r.last_mae,5)];
    content+='<tr class="'+cls+'">'+htmlRow([labels[k],...numbers])+'</tr>';
  }
  $('metrics').innerHTML=content+'</tbody>';
  const title=route.selectedOptions[0].textContent;
  $('scope').textContent=ray?title+' · 13 scenes × 2 noise seeds. Direction is estimated from first-to-last frame registration. Frozen view and direct projection bypass the model.':
    title+' · 64 scenes × 3 inference seeds, training seed 20261221. Frame Δ MAE measures error in the change between consecutive frames.';
  $('csv').href=ray?(route.value==='original'?'results':'results_reversed')+'/all_metrics.csv':'results/per_scene.csv';
  $('reel').href=ray?(route.value==='original'?'results':'results_reversed')+'/compare_'+$('seed').value+'.mp4':'results/comparison.mp4';
}
function imageFor(url){
  return new Promise((resolve,reject)=>{
    const im=new Image();
    im.onload=()=>resolve(im);im.onerror=()=>reject(new Error(url));im.src='assets/'+url;
  });
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='▶  Play';$('play').setAttribute('aria-label','Play frames');}
function status(msg){$('status').hidden=!msg;$('status').textContent=msg;}
async function refresh(){
  stop();
  const ticket=++version;
  $('play').disabled=seek.disabled=true;
  const id=scene.value, key=route.value+'-'+(ray?$('seed').value+'-':'')+id+'-';
  const methods=yawMode?['latent_merge','latent_merge']:[a.value,b.value];
  drawMemory();
  const clipData=ray?study[route.value].clips:study.clips;
  const sources=yawMode?['original','reversed']:[route.value,route.value];
  const urls=methods.map((m,i)=>[sources[i],$('seed').value,id,m].join('-'));
  const curves=urls.map((url,i)=>study[sources[i]].clips[url]);
  frameSet=null;
  canvases.forEach(c=>c.getContext('2d').clearRect(0,0,width,height));
  status('Loading frames…');showMetrics();
  try{
    let next;
    if(ray)next=await Promise.all([id+'-truth.webp',...urls.map(url=>url+'.webp')].map(imageFor));
    else{
      const sprite=await imageFor(route.value+'-'+id+'.png');
      next=[sprite,sprite,sprite];
    }
    if(ticket!==version)return;
    frameSet=next;series=curves;
    axisMin=ray?Math.floor(Math.min(...series.flat()))-1:0;
    axisMax=ray?Math.ceil(Math.max(...series.flat()))+1:Math.max(.01,Math.ceil(Math.max(...series.flat())*100)/100);
    status('');$('play').disabled=seek.disabled=false;paint();
  }catch(err){
    if(ticket===version){status('Unable to load frames. Choose a different scene or refresh.');console.error(err);}
  }
}
function paint(){
  if(!frameSet)return;
  const f=+seek.value, id=+scene.value, dir=id%2?-1:1;
  const names=['truth',a.value,b.value];
  canvases.forEach((c,i)=>{
    const sx=ray?0:f*width,sy=ray?f*height:study.models.indexOf(names[i])*height;
    c.getContext('2d').drawImage(frameSet[i],sx,sy,width,height,0,0,width,height);
  });
  $('time').textContent='Frame '+String(ray?f+1:f).padStart(2,'0')+' / '+(ray?17:last);
  const pos=dir*(ray?4+f:route.value==='return'&&f>6?12-f:f);
  $('movement').textContent=(ray?'Reference yaw  ':f===0?'Last observation  ':'Camera offset  ')+(pos>0?'+':'')+pos+(ray?'°':' steps');
  plot(f);
}
function plot(f){
  const x=j=>scale(j,60,601),y=v=>155-136*(v-axisMin)/(axisMax-axisMin);
  const colors=['var(--inkA)','var(--inkB)'];
  let svg='<g font-family="system-ui,sans-serif" font-size="14" fill="var(--muted)">';
  for(let i=0;i<=4;i++){
    const val=axisMin+(axisMax-axisMin)*i/4;
    svg+='<path stroke="var(--line)" d="M60 '+y(val)+'H601"/><text x="51" y="'+(y(val)+5)+'" text-anchor="end">'+metric(val,ray?1:3)+'</text>';
    svg+='<text x="'+x(i*last/4)+'" y="180" text-anchor="middle">'+(1+i*last/4)+'</text>';
  }
  svg+='<path stroke="#819090" stroke-dasharray="4 3" d="M'+x(f)+' 10V155"/>';
  series.forEach((arr,i)=>{
    svg+='<polyline stroke="'+colors[i]+'" stroke-width="3" stroke-linejoin="round" fill="none" points="'+arr.map((v,j)=>x(j)+','+y(v)).join(' ')+'"/>';
    svg+='<circle r="5" fill="'+colors[i]+'" stroke="white" stroke-width="1.5" cx="'+x(f)+'" cy="'+y(arr[f])+'"/>';
  });
  $('chart').innerHTML=svg+'</g>';
  $('legend').innerHTML=[a.value,b.value].map((k,i)=>'<span style="--ink:'+colors[i]+'">'+(yawMode?['Original','Reversed'][i]:labels[k])+' &nbsp;'+metric(series[i][f],ray?2:5)+'</span>').join('');
}
function shift(i){scene.selectedIndex=(scene.selectedIndex+i+count)%count;refresh();}
$('back').onclick=()=>shift(-1);
$('forward').onclick=()=>shift(1);
for(const el of [a,b]){
  el.onchange=()=>{
    if(a.value===b.value){
      const other=el===a?b:a;
      other.value=other.dataset.previous===el.value?el.dataset.previous:choices.find(k=>k!==el.value);
    }
    a.dataset.previous=a.value;b.dataset.previous=b.value;refresh();
  };
  el.dataset.previous=el.value;
}
function play(){
  if(timer)return stop();
  if(!frameSet)return;
  $('play').textContent='Ⅱ  Pause';$('play').setAttribute('aria-label','Pause frames');
  timer=setInterval(()=>{seek.value=(+seek.value+1)%(last+1);paint();},ray?150:+$('speed').value);
}
$('play').onclick=play;
if(!ray)$('speed').onchange=()=>{if(timer){stop();play();}};
else $('seed').onchange=refresh;
scene.onchange=route.onchange=refresh;
seek.oninput=()=>{stop();paint();};
$('chart').onclick=e=>{
  const rect=$('chart').getBoundingClientRect();stop();
  seek.value=Math.round(((e.clientX-rect.left)*620/rect.width-60)/541*last);paint();
};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
function graph(node, steps, series, palette, precision, log=false, mark=false) {
  const transform=v=>log?Math.log10(v):v;
  const nums=series.flat().map(transform);
  const lo=Math.min(...nums),hi=Math.max(...nums);
  const x=i=>61+392*(steps[i]-steps[0])/(steps.at(-1)-steps[0]);
  const y=v=>167-135*(transform(v)-lo)/(hi-lo||1);
  let html='<svg class="spark" viewBox="0 0 494 212" font-size="12" role="img" aria-label="'+node.id+' by '+(ray?'record count':'training step')+'">';
  for(let i=0;i<=4;i++){
    const pos=167-i*135/4, tick=lo+(hi-lo)*i/4;
    html+='<path d="M61 '+pos+' H453" stroke="var(--line)"/><text x="53" y="'+(pos+4)+'" text-anchor="end" fill="var(--muted)">'+(log?10**tick:tick).toFixed(precision)+'</text>';
  }
  steps.forEach((step,i)=>{
    if(steps.length>6 && step%300 && i!==0)return;
    html+='<text x="'+x(i)+'" y="193" text-anchor="middle" fill="var(--muted)">'+step+'</text>';
  });
  series.forEach((vs,n)=>{
    const color=palette[n];
    html+='<polyline fill="none" stroke="'+color+'" stroke-width="2.4" stroke-linejoin="round" points="'+vs.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';
    vs.forEach((v,i)=>{
      if(mark && vs.indexOf(Math.min(...vs))===i)html+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="7" stroke="'+color+'" fill="none"/>';
      html+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(vs.length>6?2:4)+'" fill="'+color+'"><title>'+steps[i]+' · '+v.toFixed(5)+'</title></circle>';
    });
  });
  node.innerHTML=html+'</svg>';
}
let picked=-1;
function drawMemory(){
  const d=rays[+scene.value%2], pool=d[$('pool').value];
  const colors=['#ec9867','#50cfb3','#c7a9ff','#f0cb50','#6fabfc'];
  const ctx=$('source').getContext('2d');
  ctx.clearRect(0,0,540,300);
  pool.map.forEach((id,i)=>{
    ctx.fillStyle=picked===-1||picked===id?colors[id]:'#304341';
    ctx.fillRect(i%54*10,Math.floor(i/54)*10,9,9);
  });
  $('history').replaceChildren();
  d.angles.forEach((angle,i)=>{
    const b=document.createElement('button');
    b.style.setProperty('--ink',colors[i]);
    b.setAttribute('aria-pressed',picked===i);
    const n=pool.map.filter(k=>k===i).length;
    b.innerHTML='<div class="strip" style="background-image:url(assets/history-'+scene.value+'.webp);background-position:center '+i*25+'%"></div><span>'+angle+'° · '+n+'</span>';
    b.onclick=()=>{picked=picked===i?-1:i;drawMemory();};
    $('history').append(b);
  });
  $('retained').textContent=pool.count.toLocaleString('en-US')+' records → 1,620 cells';
  $('usage').textContent=picked<0?'Labels show camera yaw and the number of cells read from each historical view.':
   'View '+(picked+1)+' supplies '+pool.map.filter(k=>k===picked).length+' cells at '+d.angles[picked]+'°.';
}
$('pool').onchange=drawMemory;
$('allViews').onclick=()=>{picked=-1;drawMemory();};
$('yawMode').onclick=()=>{
  yawMode=!yawMode;
  $('yawMode').setAttribute('aria-pressed',yawMode);
  $('yawMode').textContent=yawMode?'Compare methods':'Compare yaw signs';
  for(const el of [a,b,$('convention')])el.hidden=yawMode;
  for(const id of ['before','after','explain'])$(id).hidden=!yawMode;
  if(yawMode)route.value='reversed';
  refresh();
};
// The budget sweep uses reversed yaw only, independently of the sign diagnostic above.
const budgetScene=$('budgetScene'), budgetSeed=$('budgetSeed'), budgetTime=$('budgetTime');
let budgetIndex=0, pairedImages=null, playback=0;
for (const option of scene.options) budgetScene.add(new Option(option.text,option.value));
budgetScene.value=scene.value;
const budgetCanvases=['Reference', ...budgets.map(([n])=>n.toLocaleString('en-US')+' records')].map((label,i)=>{
  const fig=document.createElement('figure');
  const c=document.createElement('canvas');
  c.width=width; c.height=height; c.setAttribute('aria-label',label);
  const cap=document.createElement('figcaption');
  cap.textContent=label;
  if(i){
    const output=document.createElement('output');
    output.id='clip'+i;
    cap.append(output);
  }
  fig.append(cap,c);
  $('budgetFrames').append(fig);
  return c;
});
function plotBudget(){
  const key=+$('measure').value;
  const clips=budgetClips[budgetScene.value+'-'+budgetSeed.value];
  const digits=key===1?2:4;
  const series=[budgets.map(r=>r[key]),clips.map(r=>r[key-1])];
  const unit=key===1?' dB':'';
  $('budgetMetric').textContent=['','PSNR (dB)','SSIM','LPIPS'][key]+' by record count';
  series[1].forEach((v,i)=>$('clip'+(i+1)).textContent=v.toFixed(digits)+unit);
  graph($('budgetPlot'),budgets.map(r=>r[0]),series,['#00796b','#bf641d'],digits);
  const delta=series[0][2]-series[0][4];
  $('difference').textContent='70% fewer records · '+['','PSNR','SSIM','LPIPS'][key]+' '+(delta>0?'+':'')+delta.toFixed(key===1?3:4)+unit+' vs. full pool (mean)';
  if($('focusBudget').getAttribute('aria-pressed')==='true'){
    const points=$('budgetPlot').querySelectorAll('circle');
    for(const i of [2,4]){points[i].setAttribute('r',7);points[i].setAttribute('stroke','#111');}
  }
  const columns=['Records','PSNR ↑','SSIM ↑','LPIPS ↓'];
  const cell=(tag,v,i)=>'<'+tag+(i===key?' class="selected"':'')+'>'+v+'</'+tag+'>';
  $('budgetTable').innerHTML='<thead><tr>'+columns.map((v,i)=>cell('th',v,i)).join('')+
    '</tr></thead><tbody>'+budgets.map(r=>'<tr>'+r.map((v,i)=>cell('td',i?v.toFixed(i===1?2:4):v.toLocaleString('en-US'),i)).join('')+'</tr>').join('')+'</tbody>';
}
function paintBudget(){
  if(!pairedImages)return;
  const f=+budgetTime.value;
  budgetCanvases.forEach((c,i)=>c.getContext('2d').drawImage(pairedImages[i],0,f*height,width,height,0,0,width,height));
  $('budgetFrame').textContent=String(f+1).padStart(2,'0')+' / 17';
}
function pauseBudget(){
  clearInterval(playback);
  playback=0;
  $('budgetPlay').textContent='▶ Play';
}
async function loadBudget(){
  const current=++budgetIndex;
  pauseBudget();
  pairedImages=null;
  $('budgetPlay').disabled=budgetTime.disabled=true;
  $('budgetState').hidden=false;
  $('budgetState').textContent='Loading paired clips…';
  budgetCanvases.forEach(c=>c.getContext('2d').clearRect(0,0,width,height));
  plotBudget();
  const idx=budgetScene.value, prefix='reversed-'+budgetSeed.value+'-'+idx+'-';
  const names=budgets.map(([n])=>prefix+({3290:'latent_merge',8100:'latent_full'}[n]||'budget'+n)+'.webp');
  try{
    const images=await Promise.all([idx+'-truth.webp',...names].map(imageFor));
    if(current!==budgetIndex)return;
    pairedImages=images;
    paintBudget();
    $('budgetState').hidden=true;
    $('budgetPlay').disabled=budgetTime.disabled=false;
  }catch(error){
    if(current===budgetIndex)$('budgetState').textContent='A clip failed to load. Select another panorama or reload.';
  }
}
$('budgetPlay').onclick=()=>{
  if(playback)return pauseBudget();
  stop();
  $('budgetPlay').textContent='Ⅱ Pause';
  playback=setInterval(()=>{budgetTime.value=(+budgetTime.value+1)%17;paintBudget();},150);
};
budgetTime.oninput=paintBudget;
budgetScene.onchange=budgetSeed.onchange=loadBudget;
$('measure').onchange=plotBudget;
$('focusBudget').onclick=()=>{
  const button=$('focusBudget');
  button.setAttribute('aria-pressed',button.getAttribute('aria-pressed')!=='true');
  plotBudget();
};
$('play').addEventListener('click',pauseBudget);
document.addEventListener('visibilitychange',()=>{if(document.hidden)pauseBudget();});
const lazyBudget=new IntersectionObserver(entries=>{
  if(entries.some(e=>e.isIntersecting) && !budgetIndex) loadBudget();
  if(entries.every(e=>!e.isIntersecting))pauseBudget();
},{rootMargin:'500px'});
lazyBudget.observe($('budgets'));
refresh();

'use strict';
const $ = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const outlines = {
  upload:'M12 16V3m-5 5 5-5 5 5M4 14v5q0 2 2 2h12q2 0 2-2v-5',
  download:'M12 3v13m-5-5 5 5 5-5M4 16v3q0 2 2 2h12q2 0 2-2v-3',
  settings:'M3 6h4m4 0h10M3 12h11m4 0h3M3 18h3m4 0h11M7 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0M14 12a2 2 0 1 0 4 0 2 2 0 1 0-4 0M6 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
  tiles:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  film:'M3 4h18v16H3zM7 4v16M17 4v16M3 9h4m-4 6h4m10-6h4m-4 6h4M7 12h10',
  x:'m6 6 12 12M6 18 18 6',
  expand:'M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6',
  prev:'M6 5v14M18 5 8 12l10 7z',next:'M18 5v14M6 5l10 7-10 7z',
  play:'M6 4v16l13-8z',pause:'M6 5h4v14H6zm8 0h4v14h-4z',
  scan:'M3 8V5a2 2 0 0 1 2-2h3m8 0h3a2 2 0 0 1 2 2v3m0 8v3a2 2 0 0 1-2 2h-3m-8 0H5a2 2 0 0 1-2-2v-3M4 12h16',
  clock:'M12 7v5l4 2M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0',
  folder:'M3 5h7l2 3h9v12H3zM3 11h18',image:'M3 4h18v16H3zM4 18l6-6 4 4 3-3 4 4M16 9a1 1 0 1 0 2 0 1 1 0 1 0-2 0',
  help:'M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0M9 9a3 3 0 1 1 5 2.2c-1.4.8-2 1.2-2 2.8m0 3h.01',
  data:'M5 3h10l4 4v14H5zM14 3v5h5M9 12h6m-6 4h6'
};
function icon(name) {
  const fill = ['play','pause'].includes(name) ? 'currentColor' : 'none';
  return `<svg aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" fill="${fill}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${outlines[name]}"/></svg>`;
}
all('[data-i]').forEach(el => el.outerHTML = icon(el.dataset.i));
const classes = {positive:'正性',negative:'负性',surprise:'惊讶'};
const regions = [
  ['left_eye','左眉眼','#198cc2','#68d4ff'],['right_eye','右眉眼','#d08627','#ffc664'],
  ['nose','鼻部','#009a7d','#64ebc2'],['mouth','口部','#c65488','#ff9bbf']
];
const legends = {regions:'四区轮廓和权重随画面更新。',strain:'光学应变从蓝到红递增，每帧独立着色。',alignment:'红色为起始帧，青色为当前帧，灰色为重合区域。'};
const stages = {read:'帧读取',align:'人脸对齐',motion:'运动估计',normalize:'标准化',forward:'网络前向',output:'类别输出与选峰',total:'合计'};
const percent = v => v == null ? '—' : `${(100*v).toFixed(1)}%`;
const state = {clip:null,event:0,first:1,idx:0,busy:false,model:'E3',seed:2026,
  playID:0,mode:'regions',result:null,summary:null,frames:new Map(),scan:null,follow:true,
  seq:0,paint:0,playing:false,shown:-1,ready:false};
const eventInfo = () => state.clip?.events[state.event];
const frameNo = i => state.clip.video ? state.first+i : state.clip.numbers[i];
const frameIndex = n => state.clip.video ? n-state.first : state.clip.numbers.indexOf(n);
const clipURL = () => `/api/clips/${state.clip.id}`;
const selection = () => ({event:state.event,first:state.first,model:state.model,seed:state.seed,
  onset:$('onset').valueAsNumber,offset:$('offset').valueAsNumber});
function bounds() {
  if (!state.clip) return null;
  const {onset,offset}=selection();
  const a=frameIndex(onset),b=frameIndex(offset);
  if (!Number.isInteger(a)||!Number.isInteger(b)||a<0||a>=b||b>=state.clip.count) return null;
  return [a,b];
}
function modal(id) { pause(); $(id).showModal(); }
function message(text='') { $('error').textContent=text; $('error').hidden=!text; }
function handleError(e) { message(e.message || '请检查文件或重试。'); }
function status(text,step='') { $('status').textContent=text; $('status').dataset.step=step; }
function idleStatus() {
  if (state.busy || state.scan) return;
  if (state.summary) status(state.playing?'同步回放':'分析完成','ready');
  else if (!state.clip) status('等待导入');
  else if (isOriginal()) status(state.clip.compressed?'范围已换算':'已匹配起止范围','ready');
  else status('请确认起止范围');
}
function isOriginal() {
  const ev=eventInfo();
  return ev?.matched && ev.first===state.first && ev.onset===$('onset').valueAsNumber && ev.offset===$('offset').valueAsNumber;
}
async function api(path,method='GET',body=null,kind='json',signal) {
  const headers={'X-MER':'1'};
  if (body && !(body instanceof FormData)) {
    headers['Content-Type']='application/json';body=JSON.stringify(body);
  }
  const response=await fetch(path,{method,headers,body,signal,cache:'no-store'});
  if (!response.ok) {
    let info;try { info=await response.json(); } catch { info={}; }
    throw new Error(info.error || (response.status===413?'文件过大，请截取更短的片段。':'请求失败，请检查本机服务。'));
  }
  if (response.status===204) return;
  if (kind==='stream') return response.body.getReader();
  return kind==='image' ? response.blob() : response.json();
}
function controls(busy=false, label='') {
  state.busy=busy;
  const locked=busy || !!state.scan;
  for (const id of ['remove','events','settingsBtn','samplesBtn','importBtn','drop']) $(id).disabled=locked||!state.ready;
  for (const id of ['prev','next','seek','onset','offset','markStart','markEnd','speed']) $(id).disabled=locked||!state.clip;
  $('run').disabled=$('play').disabled=busy||!state.clip;
  $('run').lastElementChild.textContent=state.scan?'停止分析':'开始分析';
  $('run').classList.toggle('stop',!!state.scan);
  $('speed').title='回放速度；首次分析按处理进度显示';
  $('jump').disabled=locked || state.summary?.apex==null;
  if (busy) status(label,'busy'); else idleStatus();
}
function renderMetrics() {
  const r=state.result,summary=state.summary;
  $('prediction').textContent=r ? classes[r.prediction] : state.clip?'—':'尚未分析';
  $('confidence').textContent=r ? percent(r.probabilities[r.prediction]) : '';
  $('probs').innerHTML=Object.entries(classes).map(([key,name])=>{
    const value=r?.probabilities[key];
    return `<div class="${r?.prediction===key?'winner':''}"><span>${name}</span><meter aria-label="${name}概率" min="0" max="1" value="${value??0}"></meter><b>${percent(value)}</b></div>`;
  }).join('');
  $('parts').innerHTML=regions.map(([key,name,color])=>{
    const value=r?.region_weights?.[key];
    return `<div style="--meter:${color}"><span>${name}</span><strong>${percent(value)}</strong><meter aria-label="${name}权重" min="0" max="1" value="${value??0}"></meter></div>`;
  }).join('');
  $('weights').hidden=state.model==='E0';
  $('export').disabled=$('timeBtn').disabled=!summary;
  $('saveImage').disabled=!r;
  document.querySelector('[data-zoom="output"]').disabled=!r;
  $('modelInfo').textContent=state.model==='E3'?'E3 · 区域融合':'E0 · 全脸基线';
  for (const b of all('[data-mode]')) {
    b.disabled=!state.clip || (b.dataset.mode==='regions' && state.model==='E0');
    b.setAttribute('aria-pressed',String(state.mode===b.dataset.mode));
  }
  drawTrace();
}
function renderDecision() {
  const r=state.summary,ev=eventInfo();
  $('trend').hidden=!state.clip;
  $('decision').hidden=false;
  $('timeBtn').lastElementChild.textContent=r ? `全段 ${r.milliseconds.total.toFixed(0)} ms` : '耗时';
  $('times').innerHTML=r ? Object.entries(stages).map(([key,name])=>`<dt>${name}</dt><dd>${r.milliseconds[key].toFixed(3)} ms</dd>`).join('') : '';
  const source=ev?.dataset ? `${ev.dataset}  /  ${ev.subject}　`:'';
  $('detail').textContent=r?`${source}${r.held_out?'留出 '+r.held_out:'全源库模型'}　种子 ${r.seed}　${r.onset} → ${r.offset}　有效帧对 ${r.valid_frames}/${r.frames.length-1}` : `${source}训练种子 ${state.seed}`;
  $('clipVerdict').textContent=r ? (r.prediction?`${classes[r.prediction]} ${percent(r.probabilities[r.prediction])}`:'无有效运动') : state.scan?'分析中':'等待分析';
  $('peakLink').hidden=$('peakPin').hidden=$('jump').disabled=r?.apex==null;
  if (r?.apex!=null) {
    $('peakLink').textContent=`估计峰值 · ${r.apex} 帧`;
    $('peakPin').style.left=`${100*frameIndex(r.apex)/(state.clip.count-1)}%`;
  }
  timeline();renderMetrics();
}
function blank(text='等待分析',detail='选择起止范围后，点击开始分析或播放') {
  state.result=null;$('output').hidden=$('resultBadge').hidden=true;$('waiting').hidden=false;
  $('waiting').querySelector('strong').textContent=text;
  $('waiting').querySelector('span').textContent=detail;
  $('legend').textContent=legends[state.mode];
  renderMetrics();
}
function invalidate() {
  state.seq++;state.paint++;state.frames.clear();state.summary=null;state.justFinished=false;
  $('traceHint').hidden=true;
  message();blank();renderDecision();idleStatus();
}
function timeline() {
  const c=state.clip;if(!c) return;
  const range=bounds();
  for(const id of ['startPin','endPin','rangeFill']) $(id).hidden=!range;
  if (range) {
    const [a,b]=range,pos=i=>`${100*i/(c.count-1)}%`;
    $('startPin').style.left=$('rangeFill').style.left=pos(a);$('endPin').style.left=pos(b);
    $('rangeFill').style.width=pos(b-a);
    $('spanText').textContent=`${frameNo(a)} – ${frameNo(b)} 帧`;
  } else $('spanText').textContent='请确认范围';
  $('hint').textContent=state.scan?'首次分析按处理进度同步显示。':state.summary?'播放或点击曲线，逐帧对照结果。':isOriginal()?(c.compressed?'已按帧率换算范围，请核对画面。':'已选中标注范围，播放即分析。'):'点击起始帧或结束帧标记范围。';
  idleStatus();
}
function drawTrace() {
  const el=$('trace'),range=bounds();
  if (!state.clip || !el.clientWidth) return;
  const w=el.clientWidth,h=el.clientHeight,scale=window.devicePixelRatio||1;
  el.width=Math.round(w*scale);el.height=Math.round(h*scale);
  const ctx=el.getContext('2d');ctx.scale(scale,scale);
  ctx.strokeStyle='#dbe5eb';ctx.lineWidth=1;
  for (const y of [8,h-7]) {ctx.beginPath();ctx.moveTo(4,y);ctx.lineTo(w-4,y);ctx.stroke();}
  if (!range || !state.frames.size) return;
  const [a,b]=range;
  const rows=state.summary?.frames || Array.from(state.frames.values(),v=>v.data);
  const value=r=>r.smoothed??r.strength;
  const max=rows.reduce((m,r)=>Math.max(m,value(r)||0),1e-7);
  const X=i=>5+(w-10)*(i-a)/(b-a),Y=v=>h-7-(h-15)*v/max;
  ctx.strokeStyle='#13877b';ctx.lineWidth=2;ctx.lineJoin='round';ctx.beginPath();
  let connected=false;
  rows.forEach((r,i)=>{
    if (value(r)==null) {connected=false;return;}
    const x=X(i+a),y=Y(value(r));
    if (connected) ctx.lineTo(x,y);else ctx.moveTo(x,y);
    connected=true;
  });ctx.stroke();
  function marker(idx,color,solid) {
    if (idx<a || idx>b || !rows[idx-a]) return;
    const x=X(idx),val=value(rows[idx-a]);
    ctx.beginPath();ctx.moveTo(x,3);ctx.lineTo(x,h-4);ctx.lineWidth=1;ctx.strokeStyle=color;ctx.stroke();
    if(val==null) return;
    ctx.beginPath();ctx.arc(x,Y(val),3.4,0,2*Math.PI);ctx.fillStyle=solid?color:'#fff';ctx.fill();ctx.lineWidth=2;ctx.stroke();
  }
  marker(state.shown,'#007568',false);
  if (state.summary?.apex!=null) marker(frameIndex(state.summary.apex),'#8851c6',true);
}
function traceIndex(event) {
  const box=$('trace').getBoundingClientRect(),[a,b]=bounds();
  return Math.min(b,Math.max(a,a+Math.round((event.clientX-box.left-5)/(box.width-10)*(b-a))));
}
$('trace').onpointermove=e=>{
  if (!state.summary) return;
  const i=traceIndex(e),hint=$('traceHint');
  hint.textContent=`第 ${frameNo(i)} 帧`;hint.hidden=false;
  hint.style.left=`${Math.max(0,Math.min(e.offsetX+5,$('trace').clientWidth-hint.offsetWidth))}px`;
};
$('trace').onpointerleave=()=>{$('traceHint').hidden=true;};
$('trace').onclick=e=>{if (state.summary) {pause();state.justFinished=false;seek(traceIndex(e));}};
window.addEventListener('resize',drawTrace);
function showPosition(idx,image) {
  state.shown=idx;
  const n=frameNo(idx),canvas=$('raw');
  if(canvas.width!==image.naturalWidth || canvas.height!==image.naturalHeight) {
    canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;
  }
  canvas.getContext('2d').drawImage(image,0,0);
  canvas.hidden=$('rawBadge').hidden=false;$('drop').hidden=true;
  $('rawBadge').textContent=`帧 ${n}`;
  $('position').textContent=`帧号 ${n}　${idx+1} / ${state.clip.count}`;
  $('seek').setAttribute('aria-valuetext',`帧号 ${n}，片段内第 ${idx+1} 帧`);
  $('seek').value=idx;
  document.querySelector('[data-zoom="input"]').disabled=false;
}
async function decode(url) {
  const img=new Image();img.src=url;await img.decode();return img;
}
function drawView(canvas,img,packet,mode) {
  if(canvas.width!==img.naturalWidth || canvas.height!==img.naturalHeight) {
    canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;
  }
  const ctx=canvas.getContext('2d');ctx.drawImage(img,0,0);
  if (mode==='regions') drawRegions(ctx,packet.images.paths,packet.data.region_weights);
}
async function showPair(packet) {
  const {index:idx,data:r,images}=packet,mode=state.mode,ticket=++state.paint;
  const useRaw=mode==='regions'||r.status!=='ok';
  const [left,right]=await Promise.all([decode(images.raw),useRaw?null:decode(images[mode])]);
  if (ticket!==state.paint) return;
  // Commit both canvases, frame labels and scores in one paint after both images decode.
  showPosition(idx,left);
  const valid=r.status==='ok',peak=state.summary?.apex===r.frame;
  state.result=valid?r:null;
  if(valid) drawView($('output'),right||left,packet,mode);
  else drawView($('output'),left,packet,'raw');
  $('output').hidden=$('resultBadge').hidden=false;$('waiting').hidden=true;
  const notes={reference:'起始参照',unchanged:'与起始帧相同',untracked:'人脸未对齐'};
  $('resultBadge').dataset.kind=peak?'peak':'frame';
  $('resultBadge').textContent=`${peak?'估计峰值':notes[r.status]||'当前帧'} · ${r.frame}`;
  $('legend').textContent=valid?legends[mode]:r.status==='untracked'?'本帧未检测到可对齐的人脸。':'本帧作为参照或与参照相同，不参与分类。';
  renderMetrics();
}
let previewController=null;
async function preview(idx) {
  const ticket=++state.paint;
  previewController?.abort();previewController=new AbortController();
  let url;
  try {
    const blob=await api(`${clipURL()}/frame/${idx}`,'GET',null,'image',previewController.signal);
    url=URL.createObjectURL(blob);const img=await decode(url);
    if(ticket!==state.paint) return;
    showPosition(idx,img);
    if (state.summary) blank('区间外','请选择已分析范围内的画面。');
    else blank();
  } catch(e) {
    if (ticket===state.paint && e.name!=='AbortError') {pause();handleError(e);}
  } finally {if(url) URL.revokeObjectURL(url);}
}
function seek(index) {
  if (!state.clip || state.busy || state.scan) return;
  const idx=Math.max(0,Math.min(state.clip.count-1,index));
  state.idx=idx;$('seek').value=idx;
  const packet=state.frames.get(idx);
  if (!packet) return preview(idx);
  previewController?.abort();
  return showPair(packet).catch(handleError);
}
function playingButton(running) {
  $('play').innerHTML=icon(running?'pause':'play');$('play').setAttribute('aria-label',running?'暂停':'播放');
}
function pause() {
  state.playing=false;cancelAnimationFrame(state.tick);playingButton(false);
  if (state.scan) {state.follow=false;status('已暂停');}
  else idleStatus();
}
function resumeScan() {
  state.follow=true;playingButton(true);
  state.resume?.();state.resume=null;
}
function play() {
  if (!state.clip || state.busy) return;
  if (state.scan) {if(state.follow) pause();else resumeScan();return;}
  if (state.playing) {pause();return;}
  if (!state.summary) {analyze();return;}
  const [a,b]=bounds();
  if (state.idx<a || state.idx>=b || state.justFinished) seek(a);
  state.justFinished=false;state.playing=true;playingButton(true);idleStatus();
  const base=state.idx,start=performance.now(),rate=(state.clip.fps||25)*Number($('speed').value);
  const run=++state.playID;
  async function step(t) {
    if (!state.playing || state.playID!==run) return;
    const i=Math.min(b,base+Math.floor(Math.max(t-start,0)*rate/1000));
    if (i!==state.idx) await seek(i);
    if (!state.playing || state.playID!==run) return;
    if (i>=b) pause(); else state.tick=requestAnimationFrame(step);
  }
  state.tick=requestAnimationFrame(step);
}
function release() {
  if (state.clip) fetch(clipURL(),{method:'DELETE',headers:{'X-MER':'1'},keepalive:true}).catch(()=>{});
}
function clearClip() {
  pause();release();state.seq++;state.clip=null;state.idx=0;state.shown=-1;state.first=1;
  previewController?.abort();$('raw').width=1;
  $('sampleTag').hidden=$('remove').hidden=$('raw').hidden=$('rawBadge').hidden=$('events').hidden=true;
  $('drop').hidden=false;document.querySelector('[data-zoom="input"]').disabled=true;
  $('filename').textContent='未导入片段';$('filename').title='';$('origin').textContent=$('format').textContent='';
  $('onset').value=$('offset').value='';$('position').textContent='未选择片段';$('seek').value=0;
  $('hint').textContent='选择一段包含面部动作的视频或帧序列。';
  invalidate();controls();
}
function selectEvent(i) {
  pause();state.event=i;
  const ev=eventInfo();state.first=ev.first;
  $('origin').textContent=ev.dataset?`${ev.dataset}  /  ${ev.subject}`:'自选片段';
  $('onset').value=ev.onset;$('offset').value=ev.offset;
  invalidate();timeline();seek(frameIndex(ev.onset));
}
async function openClip(body,sample=false) {
  if (state.scan || state.busy || !state.ready) return;
  pause();message();controls(true,'正在导入');
  try {
    const c=await api(sample?'/api/sample':'/api/upload','POST',body);
    clearClip(); state.clip=c;
    $('sampleTag').hidden=!sample;$('filename').textContent=$('filename').title=c.name;
    $('format').textContent=`${c.width} × ${c.height}　${c.count} 帧`+(c.fps?`　${+c.fps.toFixed(2)} fps`:'');
    $('remove').hidden=false;$('events').hidden=c.events.length<2;
    $('events').replaceChildren(...c.events.map((e,i)=>new Option(`${e.title} · ${e.onset} → ${e.offset}`,i)));
    $('seek').max=c.count-1;controls();selectEvent(0);
  } catch(e) {handleError(e);controls();}
}
const isPicture = name=>/\.(jpe?g|png|tiff?|bmp)$/i.test(name);
async function upload(files,folder=false) {
  if (folder) files=files.filter(f=>isPicture(f.name));
  if (!files.length) return message('请选择包含编号图片的片段目录。');
  if (new Set(files.map(f=>f.webkitRelativePath?.split('/').slice(0,-1).join('/'))).size>1) return message('请选择单个片段的目录。');
  if (files.length>2000 || files.reduce((s,f)=>s+f.size,0)>=256*1024**2) return message('请选择小于 256 MB 的片段，编号图片最多 2,000 张。');
  const body=new FormData();files.forEach(f=>body.append('files',f,f.name));
  await openClip(body);
}
async function dragFiles(list) {
  const entry=list.items[0]?.webkitGetAsEntry?.();
  if (!entry?.isDirectory) return upload(Array.from(list.files));
  if (list.items.length!==1) throw Error('一次只能导入一个帧目录。');
  const reader=entry.createReader(),items=[];
  while (true) {
    const page=await new Promise((resolve,reject)=>reader.readEntries(resolve,reject));
    if (!page.length) break;
    items.push(...page.filter(x=>x.isFile && isPicture(x.name)));
    if (items.length>2000) throw Error('编号图片最多 2,000 张。');
  }
  const files=await Promise.all(items.map(x=>new Promise((resolve,reject)=>x.file(resolve,reject))));
  await upload(files,true);
}
function drawRegions(ctx,lines,weights) {
  const {width:w,height:h}=ctx.canvas;
  const scale=Math.min(w/640,h/420);
  ctx.lineJoin='round';
  lines.forEach((pts,i)=>{
    const [key,,,color]=regions[i],v=weights[key];
    ctx.beginPath();pts.forEach(([x,y],j)=>j?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();
    ctx.fillStyle=ctx.strokeStyle=color;ctx.globalAlpha=.05+.35*v;ctx.fill();ctx.globalAlpha=1;
    ctx.lineWidth=Math.max(.8,scale*(1.6+2.7*v));ctx.stroke();
  });
  ctx.font=`600 ${Math.max(8,16*scale)}px "Microsoft YaHei UI", "Noto Sans CJK SC", sans-serif`;
  ctx.textBaseline='middle';ctx.textAlign='center';
  const pad=scale*13,tw=Math.max(119*scale,ctx.measureText('左眉眼 100.0%').width+16*scale),th=31*scale;
  const labels=lines.map((pts,i)=>{
    const right=i===0||i===3;
    const [x,y]=pts[right?0:pts.length/2];
    return {right,x,y,lx:right?w-pad-tw:pad,ly:Math.max(pad+th/2,Math.min(h-pad-th/2,y+scale*(i<2?-29:28)))};
  });
  for (const [top,bottom] of [[0,3],[1,2]]) {
    const a=labels[top],b=labels[bottom];
    if (b.ly-a.ly<th+pad) {
      b.ly=Math.min(h-pad-th/2,a.ly+th+pad);a.ly=b.ly-th-pad;
    }
  }
  labels.forEach(({right,x,y,lx,ly},i)=>{
    const [key,name,,color]=regions[i];
    ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(right?lx:lx+tw,ly);
    ctx.strokeStyle=color;ctx.lineWidth=Math.max(1,scale*1.3);ctx.stroke();
    ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,scale*3,0,Math.PI*2);ctx.fill();
    ctx.fillStyle='rgba(8,25,38,0.9)';ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(lx,ly-th/2,tw,th,scale*5); else ctx.rect(lx,ly-th/2,tw,th);
    ctx.fill();ctx.fillStyle=color;ctx.fillText(`${name} ${percent(weights[key])}`,lx+tw/2,ly+scale);
  });
}
function display(mode) {
  if (!state.clip || (mode==='regions' && state.model==='E0')) return;
  state.mode=mode;renderMetrics();
  const packet=state.frames.get(state.shown);
  if(packet) showPair(packet).catch(handleError);
  else $('legend').textContent=legends[mode];
}
async function* packets(reader) {
  const decoder=new TextDecoder();let buffer='';
  try {
    while(true) {
      const {done,value}=await reader.read();
      buffer+=decoder.decode(value,{stream:!done});
      const lines=buffer.split('\n');buffer=lines.pop();
      for (const line of lines) if(line.trim()) yield JSON.parse(line);
      if(done) break;
    }
    if(buffer.trim()) yield JSON.parse(buffer);
  } finally {reader.releaseLock();}
}
function stopScan() {
  if (!state.scan) return;
  state.scan.abort();state.resume?.();state.resume=null;state.scan=null;
  pause();invalidate();controls();seek(state.shown>=0?state.shown:0);
}
async function analyze() {
  if (!state.clip || state.busy) return;
  if (state.scan) {stopScan();return;}
  pause();invalidate();
  const range=bounds(),request=selection();
  if (!range) return message('请检查帧号是否存在，起始帧应早于结束帧。');
  const [a,b]=range,total=b-a+1;
  if (total>state.maxScan) return message(`当前选中 ${total} 帧，请将分析范围缩小至 ${state.maxScan} 帧以内。`);
  previewController?.abort();
  const controller=new AbortController();state.scan=controller;state.justFinished=false;
  resumeScan();controls();renderDecision();status('正在读取起始帧','busy');
  blank('正在分析','正在对齐起始帧…');
  try {
    const reader=await api(clipURL()+'/scan','POST',request,'stream',controller.signal);
    for await(const packet of packets(reader)) {
      if(state.scan!==controller) return;
      if (!state.follow) await new Promise(res=>{state.resume=res;});
      if(state.scan!==controller) return;
      if(packet.type==='error') throw Error(packet.message);
      if(packet.type==='frame') {
        if (packet.index!==a+state.frames.size || packet.data.frame!==frameNo(packet.index)) throw Error('帧序号不匹配，请重新分析。');
        state.frames.set(packet.index,packet);state.idx=packet.index;
        await showPair(packet);
        if(state.scan!==controller) return;
        if(state.follow) status(`逐帧分析 ${state.frames.size}/${total}`,'busy');
      } else if(packet.type==='complete') {
        if (state.frames.size!==total) throw Error('片段处理不完整，请重新分析。');
        state.summary=packet.result;
      }
    }
    if (state.scan!==controller) return;
    if (!state.summary) throw Error('分析意外中断，请重新开始。');
    state.scan=null;pause();controls();renderDecision();state.justFinished=true;
    if (state.summary.apex!=null) await seek(frameIndex(state.summary.apex));
    else message('所选范围内没有可用的运动帧对，请重新选择起止范围。');
  } catch(e) {
    if (state.scan===controller) {stopScan();handleError(e);}
  }
}
async function saveImage() {
  if (!state.result || !state.summary || state.busy) return;
  const current=state.result.frame,mode=state.mode,seq=state.seq,r=state.result;
  const button=$('saveImage');button.disabled=true;
  try {
    const images=await api(clipURL()+'/view','POST',{...selection(),current});
    const img=await decode(images[mode==='regions'?'raw':mode]);
    if(state.seq!==seq) return;
    const canvas=document.createElement('canvas');drawView(canvas,img,{data:r,images},mode);
    canvas.toBlob(blob=>{if(state.seq===seq) download(blob,`_frame${current}_${mode}.png`);},'image/png');
  } catch(e) { $('exportDialog').close();handleError(e); }
  finally {button.disabled=!state.result;}
}
function goPeak() {
  if (!state.summary || state.summary.apex==null) return;
  pause();state.justFinished=true;seek(frameIndex(state.summary.apex));
}
function download(blob,suffix) {
  const r=state.summary;
  if (!r || !blob) return message('无法导出，请重新分析。');
  const a=document.createElement('a');
  const filename=state.clip.name.replace(/\.[a-z\d]{2,5}$/i,'').replace(/[\\\/:*?"<>|\x00-\x1f]/g,'_');
  a.href=URL.createObjectURL(blob);a.download=`${filename}_${r.onset}_${r.offset}_${r.model}_${r.seed}${suffix}`;
  document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),8000);
  $('exportDialog').close();
}
function applySettings(e) {
  e.preventDefault();
  const model=$('model').value,seed=Number($('seed').value),first=$('first').valueAsNumber;
  $('settingsDialog').close();
  if (state.busy || (model===state.model && seed===state.seed && first===state.first)) return;
  if (state.model!==model) state.mode=model==='E3'?'regions':'strain';
  if (state.clip?.video && first!==state.first) {
    for (const f of ['onset','offset']) if ($(f).value) $(f).value=Number($(f).value)+first-state.first;
    state.shown=-1;
  }
  Object.assign(state,{model,seed,first});invalidate();timeline();seek(state.idx);
}
function mark(field) {
  if (state.shown<0 || state.busy) return;
  pause();state.idx=state.shown;$(field).value=frameNo(state.shown);invalidate();timeline();seek(state.idx);
}
for (const d of all('dialog')) {
  const b=document.createElement('button');b.className='close icon';b.setAttribute('aria-label','关闭');
  b.innerHTML=icon('x');b.onclick=()=>d.close();d.appendChild(b);
  d.addEventListener('click',e=>{
    if (e.target!==d) return;
    const r=d.getBoundingClientRect();
    if (e.clientX<r.left || e.clientX>r.right || e.clientY<r.top || e.clientY>r.bottom) d.close();
  });
}
$('samplesBtn').onclick=()=>modal('samplesDialog');
$('importBtn').onclick=$('drop').onclick=()=>modal('importDialog');
$('remove').onclick=clearClip;
$('events').onchange=e=>selectEvent(Number(e.target.value));
$('settingsBtn').onclick=()=>{
  $('model').value=state.model;$('seed').value=state.seed;$('first').value=state.first;
  $('firstHint').hidden=$('firstLabel').hidden=!state.clip?.video;modal('settingsDialog');
};
$('settingsForm').onsubmit=applySettings;
$('export').onclick=()=>{
  $('dimensions').textContent=`PNG · ${state.clip.width} × ${state.clip.height} 像素`;modal('exportDialog');
};
$('saveImage').onclick=saveImage;
$('saveData').onclick=()=>download(new Blob([JSON.stringify({...state.summary,current_frame:frameNo(state.shown)},null,2)+'\n'],{type:'application/json'}),'.json');
$('timeBtn').onclick=()=>modal('timesDialog');
$('help').onclick=()=>modal('helpDialog');
for (const [btn,input] of [['videoBtn','videoFile'],['folderBtn','folderFile'],['imagesBtn','imageFiles']]) {
  $(btn).onclick=()=>{$('importDialog').close();$(input).click();};
  $(input).onchange=e=>{
    const files=Array.from(e.target.files);e.target.value='';
    if (files.length) upload(files,input==='folderFile').catch(handleError);
  };
}
for (const b of all('[data-mode]')) b.onclick=()=>display(b.dataset.mode);
for (const b of all('[data-zoom]')) b.onclick=()=>{
  $('zoomImage').src=b.dataset.zoom==='input'?$('raw').toDataURL('image/png'):$('output').toDataURL('image/png');modal('zoom');
};
$('zoom').onclose=()=>$('zoomImage').removeAttribute('src');
$('markStart').onclick=()=>mark('onset');$('markEnd').onclick=()=>mark('offset');
for (const id of ['onset','offset']) $(id).oninput=()=>{pause();invalidate();timeline();};
$('jump').onclick=$('peakLink').onclick=goPeak;$('run').onclick=analyze;
$('play').onclick=$('raw').onclick=play;
$('prev').onclick=()=>{pause();state.justFinished=false;seek(state.idx-1);};
$('next').onclick=()=>{pause();state.justFinished=false;seek(state.idx+1);};
$('seek').onpointerdown=pause;$('seek').oninput=e=>{pause();state.justFinished=false;seek(Number(e.target.value));};
$('speed').onchange=()=>{if (state.playing) {pause();play();}};
window.addEventListener('keydown',e=>{
  if (document.querySelector('dialog[open]') || state.busy || !state.ready) return;
  if (state.scan) {if (e.key==='Escape') stopScan();else if (e.key===' ') {e.preventDefault();play();}return;}
  if (e.ctrlKey && e.key==='Enter') {e.preventDefault();analyze();return;}
  if (e.ctrlKey && e.key.toLowerCase()==='o') {e.preventDefault();modal('importDialog');return;}
  if (e.ctrlKey && e.key.toLowerCase()==='s' && state.result) {e.preventDefault();saveImage();return;}
  if (e.target.matches('input:not([type=range]),select,textarea')||e.altKey||e.ctrlKey) return;
  if (e.key===' ' && state.clip && !e.repeat) {
    e.preventDefault();play();
  } else if (['ArrowLeft','ArrowRight'].includes(e.key)) {
    e.preventDefault();pause();state.justFinished=false;seek(state.idx+(e.key==='ArrowLeft'?-1:1));
  }
});
window.addEventListener('dragover',e=>{
  e.preventDefault();if (!state.scan && !state.busy && state.ready && !document.querySelector('dialog[open]')) $('drag').hidden=false;
});
window.addEventListener('dragleave',e=>{if (!e.relatedTarget) $('drag').hidden=true;});
window.addEventListener('drop',e=>{
  e.preventDefault();$('drag').hidden=true;
  if (!state.scan && !state.busy && state.ready && !document.querySelector('dialog[open]')) dragFiles(e.dataTransfer).catch(handleError);
});
window.addEventListener('pagehide',e=>{if (!e.persisted) release();});
async function init() {
  controls(true,'正在连接');renderDecision();
  try {
    const config=await api('/api/config');
    state.maxScan=config.max_scan;
    for (const n of config.seeds) $('seed').appendChild(new Option(String(n),String(n)));
    for (const s of config.samples) {
      const b=document.createElement('button');b.innerHTML=`${icon('film')}<span></span>`;
      const note=document.createElement('small');
      note.textContent=`${s.dataset} / ${s.subject} / ${s.clip}　${s.onset} → ${s.offset}`;
      b.lastChild.textContent=s.name;b.lastChild.appendChild(note);
      b.onclick=()=>{$('samplesDialog').close();openClip({id:s.id},true);};$('samples').appendChild(b);
    }
    $('samplesBtn').hidden=!config.samples.length;state.ready=true;controls();
  } catch(e) {status('连接失败');handleError(e);}
}
init();

// Overlay only. The results of looking ahead are computed after the game.
const traces71=data.predictions||[], byTime71=new Map(traces71.map(p=>[p.t,p]));
const truth71=new Map(F.filter(f=>!f.round).map(f=>[f.t,f.cars[1-team70].p]));
const resets71=E.filter(e=>e.kind==='reset'&&!e.round).map(e=>e.t);
const modes71=data.study.modes, horizons71=data.study.horizons;
const svg71=document.createElementNS('http://www.w3.org/2000/svg','g');
svg71.setAttribute('pointer-events','none');svg71.id='forecast71';$('pitch').append(svg71);
const box71=document.createElement('section');box71.id='preview71';
box71.style.cssText='background:#eef3fa;color:#173451;padding:12px;border-radius:9px;margin:10px 0 0;font-size:13px;line-height:1.7';
box71.innerHTML='<div class="split" style="flex-wrap:wrap;gap:6px"><b>对手轨迹 · 常规赛</b>'+
 '<select id="span71" aria-label="预测时间">'+horizons71.map(t=>'<option value="'+t+'" '+(t===1000?'selected':'')+'>'+(t/1000).toFixed(1)+' 秒后</option>').join('')+
 '</select><label><input type="checkbox" id="show71" checked>行为预测</label><label><input type="checkbox" id="cv71" checked>匀速</label>'+
 '<label><input type="checkbox" id="real71" checked>赛后真值</label></div>'+
 '<div id="report71"></div><div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:6px" id="jumps71"></div>';
document.querySelector('.board').insertBefore(box71,message70);
for (const k of ['span71','show71','real71','cv71']) $(k).onchange=()=>draw(idx);
for (const [label,test] of [['首次退车',p=>p.mode==='return'],['首次横移',p=>p.mode==='cross'],['首次推送',p=>p.mode==='push']]){
 const p=traces71.find(test);if(!p)continue;
 const go=document.createElement('button');go.textContent=label;
 go.onclick=()=>seek(F.findIndex(f=>!f.round&&f.t===p.t));$('jumps71').append(go);
}
const pauses71=E.filter(e=>e.kind==='watch'&&!e.round&&e.team===team70);
if(pauses71.length){
 const go=document.createElement('button');go.id='hold71';
 go.textContent='下次停车观察 · '+pauses71.length;
 go.onclick=()=>seek((pauses71.find(e=>e.frame>idx)||pauses71[0]).frame);
 $('jumps71').append(go);
}
function stroke71(points,color,dash){
 const poly=document.createElementNS(svg71.namespaceURI,'polyline');
 poly.setAttribute('points',points.map(([x,y])=>[1500+x,1000-y].join(',')).join(' '));
 poly.setAttribute('fill','none');poly.setAttribute('stroke-width','11');poly.setAttribute('stroke',color);
 if(dash)poly.setAttribute('stroke-dasharray','22 15');
 svg71.append(poly);
 const [x,y]=points[points.length-1],c=document.createElementNS(svg71.namespaceURI,'circle');
 for(const [k,v] of Object.entries({cx:1500+x,cy:1000-y,r:dash?21:29,stroke:color,fill:'none','stroke-width':9}))c.setAttribute(k,v);
 svg71.append(c);
}
function draw71(f){
 svg71.replaceChildren();
 const p=byTime71.get(f.t-f.t%200), report=$('report71');
 if(!p||f.round||f.end||resets71.some(r=>p.t<r&&r<=f.t)){
  report.textContent=f.round?'金球加赛沿用 V7.0。':traces71.length?'当前没有有效预测。':'对照策略沿用原控制器，没有 V7.1 预测记录。';return;
 }
 const h=Number($('span71').value),j=horizons71.indexOf(h);
 const truth=resets71.some(r=>p.t<r&&r<=p.t+h)?null:truth71.get(p.t+h);
 const err=a=>truth&&$('real71').checked?' '+Math.round(Math.hypot(a[0]-truth[0],a[1]-truth[1]))+' mm':'';
 const text=(color,s)=>{let el=document.createElement('b');el.style.color=color;el.textContent=s;report.append(el)};
 report.textContent=(p.t/1000).toFixed(1)+' s 采样 · '+modes71[p.mode]+' · 速度一致性 '+Math.round(100*p.confidence)+'%　';
 if($('show71').checked){stroke71([p.xy,...p.forecasts.slice(0,j+1)],'#7731b9',false);text('#6726a1','紫线预测'+err(p.forecasts[j])+'　')}
 if($('cv71').checked){stroke71([p.xy,p.baseline[j]],'#df7808',true);text('#974a00','橙线匀速'+err(p.baseline[j])+'　')}
 if($('real71').checked){
  if(truth){stroke71([truth],'#007962',true);text('#006250','绿圈为赛后真值')}
  else report.append('超出本回合或跨越复位，忽略误差');
 }
}

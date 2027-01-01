// Included only in V6.2 comparison replays, inside the existing replay scope.
const study=data.study, seq=study.pushes;
const side62=study.side, target62=side62?'白':'红';
const lane62=document.createElementNS('http://www.w3.org/2000/svg','g');
lane62.setAttribute('pointer-events','none');
$('pitch').append(lane62);
const choice62=document.createElement('label');
choice62.innerHTML='<input type="checkbox" id="pred62" checked>推送预测';
document.querySelector('.switches').append(choice62);
$('pred62').onchange=()=>draw(idx);
const section62=document.createElement('section');
section62.className='card';
section62.style.cssText='padding:16px 18px;margin-top:14px';
section62.innerHTML='<div class="split"><h2>'+target62+'车 · 逐推核对</h2><span class="sub">常规赛 '+seq.length+' 次推送</span></div>'+
 '<p class="sub" style="margin:6px 0 12px">点击起推跳到第一帧，点击结果查看核验时的棋局。绿色圈为预期入门的己棋，橙色虚圈为可能误带的异色棋。关联分包含连锁推动，不能累加为正式成绩。</p>'+
 '<div style="overflow:auto"><table id="table62" style="width:100%;white-space:nowrap;font-size:13px"><thead><tr><th>次序</th><th>起推</th><th>主目标</th><th>预计入门</th><th>实际关联入门</th><th>预计分</th><th>关联分</th><th>结果</th></tr></thead><tbody></tbody></table></div>';
document.querySelector('main').insertBefore(section62,document.querySelector('footer'));
const list62=section62.querySelector('tbody');
const message62=document.createElement('div');
message62.className='sub';
message62.style.cssText='border-radius:8px;padding:7px 10px;margin:7px 0 0;background:#eef6f3;color:#18524e';
document.querySelector('.board').append(message62);
function names62(ids){return ids.length?ids.map(k=>R[k][1]+(k+1)).join('、'):'无'}
function jump62(ms,a){
 const k=F.findIndex(f=>f.round===0&&f.t>=ms);
 if(k<0)return;
 selected=a.targets[0];$('rate').value=1;$('filter').value='drive';events();seek(k);
}
seq.forEach((a,i)=>{
 const f=a.forecast,tr=document.createElement('tr');
 const vals=[i+1,(a.start_ms/1000).toFixed(2)+' s',names62(a.targets),f?names62(f.own):'—',names62(a.helped),f?f.projected.toFixed(1):'—',a.gain,a.exit];
 for(let j=0;j<vals.length;j++){
   const cell=document.createElement('td');cell.style.cssText='padding:6px 9px;text-align:left;border-bottom:1px solid #e5eeec';
   if(j===1||j===7){
     const b=document.createElement('button');b.textContent=vals[j];b.style.cssText='color:#11695f;font-size:12px;padding:4px 9px';
     b.onclick=()=>{jump62(j===1?a.start_ms:a.check_ms,a);document.querySelector('.board').scrollIntoView({block:'nearest'})};
     cell.append(b);
   }else cell.textContent=vals[j];
   tr.append(cell);
 }
 list62.append(tr);
});
for(const [i,k] of study.roles.entries()){
 policy[k]=study.labels[i];C[i?'white':'red']=k;
}
$('summary').textContent=data.case.width+' mm 布棋 · 红队 '+study.labels[0]+' / 白队 '+study.labels[1]+' · 种子 '+C.seed;
function paint62(f){
 const j=f.round?-1:seq.findLastIndex(a=>f.t>=a.start_ms&&f.t<=a.check_ms+10);
 const a=seq[j], forecast=a?.forecast;
 Array.from(list62.children).forEach((row,k)=>row.style.background=k===j?'#def1e9':'');
 lane62.replaceChildren();
 message62.textContent=j<0?target62+'车 · 下方逐推表可直接定位常规赛的每次起推与结果。':
   target62+'车第 '+(j+1)+' 推 · '+(forecast?'预计带动 '+forecast.driven.length+' 枚，己棋入门 '+forecast.own.length+' 枚，误带 '+forecast.wrong.length+' 枚。':'该次由基础路线控制器执行，无联合预测。');
 if(!forecast||!$('pred62').checked)return;
 for(const [items,color] of [[forecast.own,'#00775b'],[forecast.wrong,'#ca6812']]){
  for(const id of items){
   const [x,y]=f.pieces[id],e=document.createElementNS('http://www.w3.org/2000/svg','circle');
   for(const [k,v] of Object.entries({cx:1500+x,cy:1000-y,r:46,stroke:color,fill:'none','stroke-width':6}))e.setAttribute(k,v);
   if(items===forecast.wrong)e.setAttribute('stroke-dasharray','17 12');
   lane62.append(e);
  }
 }
}

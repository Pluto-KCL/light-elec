// Added to a self-contained V7.0 replay in the same scope as the V6 renderer.
const guard70={allow:'接受前瞻',points:'保留单推，减少眼前分数损失',time:'保留单推，时间代价较小',reach:'保留单推，抵达后继的机会小',moved:'保留单推，下一目标可能被撞走',risk:'保留单推，降低风险',detour:'保留单推，减少绕行',reachable:'保留可达路线'};
const study70=data.study, team70=study70.side, actions70=study70.pushes;
for (const [i,k] of study70.roles.entries()){
 policy[k]=study70.labels[i];C[i?'white':'red']=k;
}
document.title='光电象棋 · '+study70.case+' · '+study70.labels[team70];
$('summary').textContent=data.case.width+' mm 布棋 · 红队 '+study70.labels[0]+' / 白队 '+study70.labels[1]+' · 种子 '+C.seed;
const layer70=document.createElementNS('http://www.w3.org/2000/svg','g');
layer70.setAttribute('pointer-events','none');$('pitch').append(layer70);
const toggle70=document.createElement('label');
toggle70.innerHTML='<input type="checkbox" id="ev70" checked>预测标记';
document.querySelector('.switches').append(toggle70);
$('ev70').onchange=()=>draw(idx);
const panel70=document.createElement('section');
panel70.className='card';
panel70.style.cssText='padding:16px 18px;margin-top:14px';
panel70.innerHTML='<div class="split"><h2>'+(team70?'白':'红')+'车 · 推送决策</h2><span class="sub">常规赛 '+actions70.length+' 推</span></div>'+
 '<p class="sub" style="margin:6px 0 12px">点击起推时间或结束原因切换画面。展开层数反映搜索工作量，预览只执行首项。绿色圈标几何候选，橙色虚圈标可能误带的异色棋。关联分含链式传力，不可相加当作终场分。</p>'+
 '<div style="overflow:auto"><table id="table70" style="width:100%;white-space:nowrap;font-size:13px"><thead><tr>'+
 ['序号','起推','主目标','几何分','期望分','关联分','入门概率','展开 / 上限','预览目标','改选核对','实际入门','结束原因'].map(x=>'<th style="text-align:left;padding:6px">'+x+'</th>').join('')+
 '</tr></thead><tbody></tbody></table></div>';
document.querySelector('main').insertBefore(panel70,document.querySelector('footer'));
const list70=panel70.querySelector('tbody'), message70=document.createElement('div');
message70.style.cssText='font-size:13px;line-height:1.7;border-radius:8px;padding:9px 12px;margin:8px 0 0;background:#ebf4f2;color:#11524d';
document.querySelector('.board').append(message70);
function label70(k){return R[k][1]+(k+1)}
function action70(t,a){
 const k=F.findIndex(f=>f.round===0&&f.t>=t);
 if(k<0)return;
 selected=a.targets[0];$('rate').value=1;$('filter').value='drive';events();seek(k);
 document.querySelector('.board').scrollIntoView({block:'nearest'});
}
actions70.forEach((a,i)=>{
 const f=a.forecast,ev=f?.sequence,tr=document.createElement('tr');
 const vals=[i+1,(a.start_ms/1000).toFixed(2)+' s',a.targets.map(label70).join('、'),
    f?f.projected.toFixed(2):'—',ev?f.expected.toFixed(2):'—',a.gain,
    ev?(100*f.p_hit).toFixed(1)+'%':'—',ev?f.depth+' / '+f.cap:'—',
    ev?ev.map(q=>label70(q.uid)).join(' → '):'—',guard70[f?.guard]||'—',a.helped.map(label70).join('、')||'无',a.exit];
 vals.forEach((v,j)=>{
  const cell=tr.insertCell();cell.style.cssText='padding:6px;text-align:left;border-bottom:1px solid #ddece8';
  if(j===1||j===11){
   const btn=document.createElement('button');btn.textContent=v;btn.style.cssText='color:#006b59;font-size:12px;padding:5px 8px';
   btn.onclick=()=>action70(j===1?a.start_ms:a.check_ms,a);cell.append(btn);
  }else cell.textContent=v;
 });
 list70.append(tr);
});
function highlight70(f){
 const j=f.round?-1:actions70.findLastIndex(a=>f.t>=a.start_ms&&f.t<=a.check_ms+10);
 const a=actions70[j],fc=a?.forecast;
 [...list70.children].forEach((r,k)=>r.style.background=k===j?'#d9efe4':'');
 layer70.replaceChildren();
 message70.textContent=f.round?'金球决胜 · 只规划一次推送，目标为先入门。':
  j<0?'点击下方任一次推送，可核对决策时的期望分、搜索深度和实际结果。':
  '第 '+(j+1)+' 推 · '+(fc?.sequence?
   '期望 '+fc.expected.toFixed(2)+' 分 · 入门概率 '+(100*fc.p_hit).toFixed(1)+'% · 搜索 '+fc.depth+' 层 / '+fc.expanded+' 节点'+
   (guard70[fc.guard]?' · '+guard70[fc.guard]:fc.changed?' · 前瞻调整首选':'')+(fc.refresh?' · 开局复选':'')+(fc.pocket?' · 补充准备点':'')+
   '。预览 '+fc.sequence.map(x=>label70(x.uid)).join(' → '):
   fc?'V6.2 几何估值 '+fc.projected.toFixed(2)+' 分':'净空路径或分堆，无期望预测。');
 if(!fc||!$('ev70').checked)return;
 for(const [items,color] of [[fc.own,'#008474'],[fc.wrong,'#cc701a']]){
  for(const id of items){
   const [x,y]=f.pieces[id],e=document.createElementNS('http://www.w3.org/2000/svg','circle');
   for(const [k,v] of Object.entries({cx:1500+x,cy:1000-y,r:46,stroke:color,fill:'none','stroke-width':6}))e.setAttribute(k,v);
   if(items===fc.wrong)e.setAttribute('stroke-dasharray','17 12');
   layer70.append(e);
  }
 }
}

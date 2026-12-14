import { useEffect, useRef, useState } from 'react';
import type { PointerEvent } from 'react';
import { SIZE, project } from '../studio/network';
import type { MatrixView } from '../studio/network';
import type { Focus } from './Diagram';
import type { View, Metric } from './session';
const n2=(n:number)=>n.toFixed(2);
const seq=(n:number)=>Array.from({length:n},(_,i)=>i);
const col=(m:MatrixView,c:number)=>seq(m.rows).map(r=>m.values[r*m.cols+c]);
const row=(m:MatrixView,r:number)=>m.values.slice(r*m.cols,(r+1)*m.cols);
export function Pixels({pixels,grid=false}:{pixels:number[];grid?:boolean}){
  const d=pixels.map((v,n)=>v>0?'M'+n%SIZE+' '+Math.floor(n/SIZE)+'h1v1h-1z':'').join('');
  return <svg className="an-pixels" viewBox={'0 0 '+SIZE+' '+SIZE} aria-hidden="true"><rect width={SIZE} height={SIZE} fill="#fcfaf4"/>{grid&&<path d={seq(SIZE+1).map(n=>'M'+n+' 0v'+SIZE+'M0 '+n+'h'+SIZE).join('')} fill="none" stroke="#c9c7bd" strokeWidth=".04"/>}<path d={d} fill="#263343"/></svg>;
}
export function Drawing({image,onImage}:{image:number[];onImage:(pixels:number[])=>void}){
  const canvas=useRef<HTMLCanvasElement>(null),last=useRef<{x:number;y:number}|null>(null),sent=useRef<number[]|null>(null),lastTime=useRef(0);
  const [erase,setErase]=useState(false),[brush,setBrush]=useState(12);
  useEffect(()=>{
    if(last.current||sent.current?.every((v,n)=>v===image[n]))return;
    const c=canvas.current?.getContext('2d');if(!c)return;
    c.fillStyle='#fff';c.fillRect(0,0,240,240);c.fillStyle='#263343';
    image.forEach((v,n)=>{if(v)c.fillRect(n%SIZE*10,Math.floor(n/SIZE)*10,10,10);});
    sent.current=image.slice();
  },[image]);
  function publish(force=false){
    const now=performance.now();if(!force&&now-lastTime.current<45)return;lastTime.current=now;
    const ctx=canvas.current?.getContext('2d');if(!ctx)return;
    const rgba=ctx.getImageData(0,0,240,240).data,pixels=seq(SIZE*SIZE).map(n=>{
      let ink=0;const x=n%SIZE*10,y=Math.floor(n/SIZE)*10;
      for(let dy=0;dy<10;dy++)for(let dx=0;dx<10;dx++)if(rgba[((y+dy)*240+x+dx)*4]<128)ink++;
      return Number(ink>=18);
    });
    sent.current=pixels;onImage(pixels);
  }
  function draw(e:PointerEvent<HTMLCanvasElement>,start=false){
    if(!start&&!last.current)return;
    const r=e.currentTarget.getBoundingClientRect(),p={x:(e.clientX-r.left)*240/r.width,y:(e.clientY-r.top)*240/r.height};
    if(start){e.currentTarget.setPointerCapture(e.pointerId);last.current=p;}
    const c=e.currentTarget.getContext('2d');if(!c||!last.current)return;
    c.strokeStyle=c.fillStyle=erase?'#fff':'#263343';c.lineWidth=erase?brush*2:brush;c.lineCap='round';c.lineJoin='round';
    c.beginPath();c.moveTo(last.current.x,last.current.y);c.lineTo(p.x,p.y);c.stroke();
    c.beginPath();c.arc(p.x,p.y,c.lineWidth/2,0,Math.PI*2);c.fill();last.current=p;publish();
  }
  function stop(){if(last.current){last.current=null;publish(true);}}
  return <div className="an-drawing"><canvas ref={canvas} width="240" height="240" onPointerDown={e=>draw(e,true)} onPointerMove={e=>draw(e)} onPointerUp={stop} onPointerCancel={stop} onLostPointerCapture={stop} aria-label="משטח ציור חופשי"/><div className="an-row"><button aria-pressed={!erase} onClick={()=>setErase(false)}>עט</button><button aria-pressed={erase} onClick={()=>setErase(true)}>מחק</button><button onClick={()=>{const c=canvas.current?.getContext('2d');if(c){c.fillStyle='#fff';c.fillRect(0,0,240,240);publish(true);}}}>נקה</button></div><label className="an-brush">עובי העט <input type="range" min="5" max="24" value={brush} onChange={e=>setBrush(Number(e.target.value))}/></label></div>;
}
export function History({points}:{points:Metric[]}){
  if(!points.length)return <p className="an-muted">אחרי סיבוב אחד נראה כאן האם הרשת מצליחה גם בציורים שלא למדה מהם.</p>;
  const max=Math.max(.01,...points.flatMap(p=>[p.trainLoss,p.testLoss])),x=(i:number)=>25+i/Math.max(1,points.length-1)*246,y=(v:number)=>90-v/max*70;
  return <div className="an-history"><svg viewBox="0 0 280 105" role="img" aria-label="גרף מדד הטעות באימון ובבדיקה"><path d="M25 12V90H272" stroke="#b6b0a4" fill="none"/><text x="22" y="12" fontSize="9" textAnchor="end" fill="#776f62">{max.toFixed(1)}</text><text x="22" y="93" fontSize="9" textAnchor="end" fill="#776f62">0</text>{(['trainLoss','testLoss'] as const).map((key,k)=><g key={key}><path d={points.map((p,n)=>(n?'L':'M')+x(n)+' '+y(p[key])).join(' ')} stroke={k?'#b54b37':'#3155a2'} strokeWidth="2" fill="none"/>{points.length===1&&<circle cx={x(0)} cy={y(points[0][key])} r="3" fill={k?'#b54b37':'#3155a2'}/>}</g>)}<text x="270" y="102" fontSize="9" textAnchor="end" fill="#776f62">{points.at(-1)?.epoch}</text></svg><div className="an-key"><span><i/>טעות באימון</span><span><i className="negative"/>טעות בבדיקה</span></div></div>;
}
function GridNumbers({values,side,signed=false}:{values:number[];side:number;signed?:boolean}){
  const max=Math.max(.001,...values.map(Math.abs));
  return <span className="an-number-grid" dir="ltr" style={{gridTemplateColumns:'repeat('+side+',1fr)'}}>{values.map((v,n)=><span key={n} style={{background:v<0&&signed?'rgba(181,75,55,'+(.07+.35*Math.abs(v)/max)+')':'rgba(49,85,162,'+(.04+.28*Math.abs(v)/max)+')'}}>{n2(v)}</span>)}</span>;
}
export function FocusPanel({view:v,focus,onFocus}:{view:View;focus:Focus;onFocus:(f:Focus)=>void}){
  const i=v.inspection,arch=v.arch;
  if(focus.kind==='all')return <div className="an-explain"><h3>עקבו אחר המספרים</h3>{arch==='dense'?<><p>כל קו הוא משקל שהרשת לומדת. לחצו על אחד מתאי החישוב כדי לראות רק את החיבורים שלו. לחיצה חוזרת מחזירה את כל הרשת.</p>{v.mode==='projection'&&<div className="an-projection"><Pixels pixels={project(v.image).normalized} grid/><div><b>מה קרה לציור?</b><p>מרכזנו והגדלנו אותו. לכל שורה ועמודה ספרנו כמה פיקסלים צבועים יש בה, וחילקנו ב־24. הוספנו גם את מידות הציור לפני ההגדלה. כך נוצרו 50 מספרים.</p></div></div>}</>:arch==='cnn'?<p>כל אחד משמונת המסננים מופעל על כל התמונה. לחצו על מסנן או על משבצת במפת התגובה. תראו בדיוק איזה חלון בתמונה יצר את הערך הזה.</p>:<p>שני מנגנוני הקשב מקבלים את אותם 16 חלקי תמונה. לחצו על חלק כדי לראות כמה מידע כל ראש אוסף מכל אחד מהחלקים האחרים. שנו את הציור בלי לאמן: הקשרים כבר ישתנו.</p>}<p className="an-muted">אפשר גם להשתמש בכפתורי הבחירה מתחת לתרשים.</p></div>;
  if(arch==='dense'){
    const inputs=i.layers[0].values,w=i.weights[0];
    if(focus.kind==='input'){
      const idx=focus.index,val=inputs[idx],weights=row(w,idx);
      return <div className="an-explain"><h3>מספר קלט {idx+1}: {n2(val)}</h3><p>{v.mode==='projection'?(idx<24?'כמות הדיו בשורה '+(idx+1):idx<48?'כמות הדיו בעמודה '+(idx-23):idx===48?'רוחב הציור לפני ההגדלה':'גובה הציור לפני ההגדלה'):'ערך פיקסל: 0 הוא לבן ו־1 הוא שחור'}. אותו מספר מוכפל ב־24 משקלים שונים, אחד לכל תא חישוב.</p><div className="an-terms" dir="ltr">{weights.slice(0,5).map((a,n)=><span key={n}>{n2(val)} × {n2(a)} = {n2(val*a)}</span>)}</div><p className="an-muted">מוצגות חמש מהמכפלות. כל 24 החיבורים מופיעים בתרשים.</p></div>;
    }
    const j=focus.index,weights=col(w,j),bias=i.biases[0].values[j],sum=inputs.reduce((s,x,n)=>s+x*weights[n],0),terms=seq(inputs.length).sort((a,b)=>Math.abs(inputs[b]*weights[b])-Math.abs(inputs[a]*weights[a])).slice(0,5);
    return <div className="an-explain"><h3>בתוך נוירון {j+1}</h3><p>מכפילים כל מספר במשקלו ומחברים את כל המכפלות. אלו חמש מהמכפלות הגדולות ביותר בערכן המוחלט:</p><div className="an-terms" dir="ltr">{terms.map(n=><span key={n}>{n2(inputs[n])} × {n2(weights[n])} = {n2(inputs[n]*weights[n])}</span>)}</div><p dir="rtl">סכום כל המכפלות: {n2(sum)}. מוסיפים מספר קבוע שנלמד: {n2(bias)}.</p><div className="an-equation" dir="ltr">{n2(sum)} + ({n2(bias)}) = {n2(sum+bias)} → {n2(Math.max(0,sum+bias))}</div><p>התוצאה השלילית הופכת לאפס; חיובית נשארת כפי שהיא. התהליך נקרא ReLU. המספר שיוצא מהנוירון מועבר לשכבת התשובות.</p></div>;
  }
  if(arch==='cnn'){
    if(focus.kind==='hidden'){
      const j=focus.index,values=i.layers[1].values,w=col(i.weights[1],j),bias=i.biases[1].values[j],sum=values.reduce((s,x,n)=>s+x*w[n],0);
      return <div className="an-explain"><h3>נוירון {j+1} מחבר את מה שנמצא</h3><p>כל 288 המספרים מהמפות הקטנות מוכפלים במשקלים ומחוברים. בדיוק כמו ברשת Dense.</p><div className="an-equation" dir="ltr">{n2(sum)} + ({n2(bias)}) → {n2(i.layers[2].values[j])}</div><p>המסננים מגלים דפוסים מקומיים; השכבה הזאת משלבת אותם לתשובה כוללת.</p></div>;
    }
    const channel=focus.kind==='filter'?focus.index:focus.channel??0,cell=focus.kind==='cell'?focus.index:65,k=col(i.weights[0],channel),x=cell%12*2-1,y=Math.floor(cell/12)*2-1;
    const patch=seq(9).map(n=>{const xx=x+n%3,yy=y+Math.floor(n/3);return xx>=0&&xx<SIZE&&yy>=0&&yy<SIZE?v.image[yy*SIZE+xx]:0;});
    const products=patch.map((a,n)=>a*k[n]),sum=products.reduce((a,b)=>a+b,0),bias=i.biases[0].values[channel];
    return <div className="an-explain"><h3>מסנן {channel+1} על חלון אחד</h3><p>אותם תשעה משקלים מופעלים בכל מקום. מכפילים פיקסל במשקל שבאותו מקום, ומחברים.</p><div className="an-three-math"><div><b>פיקסלים</b><GridNumbers values={patch} side={3}/></div><div><b>משקלים</b><GridNumbers values={k} side={3} signed/></div><div><b>מכפלות</b><GridNumbers values={products} side={3} signed/></div></div><div className="an-equation" dir="ltr">{n2(sum)} + ({n2(bias)}) → {n2(Math.max(0,sum+bias))}</div><p>זה הערך בתא שבמפת התגובה. במפה הקטנה מחברים כל ארבעה תאים שכנים ומחלקים בארבע.</p><div className="an-row"><button onClick={()=>onFocus({kind:'cell',index:Math.max(0,cell-1),channel})}>החלון הקודם</button><button onClick={()=>onFocus({kind:'cell',index:Math.min(143,cell+1),channel})}>החלון הבא</button></div></div>;
  }
  const q=focus.index,head=focus.channel??0,attention=row(i.attention[head],q),value=i.layers.find(m=>m.name==='V'+(head+1))!,mixed=attention.reduce((s,a,n)=>s+a*value.values[n*value.cols],0);
  const query=i.layers.find(m=>m.name==='Q'+(head+1))!,key=i.layers.find(m=>m.name==='K'+(head+1))!,strong=attention.indexOf(Math.max(...attention)),dot=row(query,q).reduce((s,a,n)=>s+a*key.values[strong*key.cols+n],0);
  return <div className="an-explain"><h3>חלק {q+1} אוסף מידע</h3><p>כל ראש מחלק 100% בין חלקי התמונה. ככל שהאחוז גדול יותר, לוקחים יותר מהמספרים שמייצגים את החלק הזה.</p><div className="an-heads">{[0,1].map(n=><button key={n} aria-pressed={head===n} onClick={()=>onFocus({kind:'token',index:q,channel:n})}>ראש {n+1}<GridNumbers values={row(i.attention[n],q).map(x=>x*100)} side={4}/><small>אחוזים מתוך 100</small></button>)}</div><p>למשל, בראש {head+1}, החלק {strong+1} מקבל {n2(attention[strong]*100)}% מהקשב. מכפילים את המספר הראשון של כל חלק באחוז שלו ומחברים. התוצאה היא {n2(mixed)}.</p><details><summary>איך הרשת קובעת את האחוזים?</summary><p>לכל חלק הרשת מחשבת שלוש רשימות מספרים. Q (שאלה), K (מפתח להתאמה), V (המידע להעברה). משווים שאלה למפתח באמצעות מכפלות וסכום.</p><div className="an-equation" dir="ltr">Q · K = {n2(dot)}; {n2(dot)} / √8 = {n2(dot/Math.sqrt(8))}</div><p>כך מחשבים ציון התאמה לכל 16 החלקים. Softmax הופך את הציונים לאחוזים שסכומם 100. המשקלים שיוצרים את Q, K ו־V נלמדים באימון; האחוזים מחושבים מחדש בכל ציור.</p></details></div>;
}
export function FocusControls({view,focus,onFocus}:{view:View;focus:Focus;onFocus:(f:Focus)=>void}){
  const choices=view.arch==='transformer'?16:view.arch==='cnn'?8:24;
  const kind=view.arch==='transformer'?'token':view.arch==='cnn'?'filter':'hidden';
  const hidden=view.arch==='dense'?view.inspection.layers[1].values:view.arch==='cnn'?view.inspection.layers[2].values:[];
  return <div className="an-focus-controls"><button className="an-all" aria-pressed={focus.kind==='all'} onClick={()=>onFocus({kind:'all',index:0})}>כל הרשת</button><span>{view.arch==='transformer'?'חלק בתמונה':view.arch==='cnn'?'מסנן':'נוירון'}</span><div className="an-focus-buttons">{seq(choices).map(n=>{
    const values=view.arch==='cnn'?col(view.inspection.weights[0],n):view.arch==='transformer'?seq(36).map(j=>view.image[(Math.floor(n/4)*6+Math.floor(j/6))*SIZE+n%4*6+j%6]):[];
    const side=view.arch==='cnn'?3:6,max=Math.max(.001,...values.map(Math.abs));
    return <button key={n} aria-label={(kind==='token'?'חלק ':kind==='filter'?'מסנן ':'נוירון ')+(n+1)} aria-pressed={focus.kind===kind&&focus.index===n} onClick={()=>onFocus({kind,index:n})}>
      {values.length>0?<svg className="an-focus-mini" viewBox={'0 0 '+side+' '+side} aria-hidden="true">{values.map((v,j)=><rect key={j} x={j%side} y={Math.floor(j/side)} width=".94" height=".94" fill={view.arch==='transformer'?(v?'#263343':'#fcfaf4'):(v<0?'#b54b37':'#3155a2')} opacity={view.arch==='transformer'?1:.08+.9*Math.abs(v)/max}/>)}</svg>:<span className="an-focus-dot" style={{background:'rgba(49,85,162,'+(.1+.8*Math.max(0,hidden[n])/(1+Math.max(0,hidden[n])))+')'}}/>}
      {n+1}
    </button>;
  })}</div></div>;
}

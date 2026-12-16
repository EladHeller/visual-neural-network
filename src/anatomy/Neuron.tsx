import { useEffect, useState } from 'react';

type N={w1:number;w2:number;b:number;steps:number};
const initial:N={w1:.4,w2:-.7,b:.1,steps:0};
const value=(n:N,x:number,y:number)=>1/(1+Math.exp(-(n.w1*x+n.w2*y+n.b)));
const fmt=(v:number)=>v.toFixed(2);
function learn(n:N,x:number,y:number,t:number):N{
  const p=value(n,x,y),g=2*(p-t)*p*(1-p);
  return {w1:n.w1-.5*g*x,w2:n.w2-.5*g*y,b:n.b-.5*g,steps:n.steps+1};
}
export default function Neuron({next}:{next:()=>void}){
  const [n,setN]=useState<N>(initial),[running,setRunning]=useState(false);
  const [x,setX]=useState(1),[y,setY]=useState(.5),[t,setT]=useState(1);
  const z=x*n.w1+y*n.w2+n.b,p=value(n,x,y),loss=(p-t)**2;
  useEffect(()=>{
    if(!running)return;
    const timer=window.setInterval(()=>setN(old=>learn(old,x,y,t)),90);
    return ()=>window.clearInterval(timer);
  },[running,x,y,t]);
  function step(){setN(old=>learn(old,x,y,t));}
  return <article className="an-page">
    <div className="an-heading"><div><p className="an-kicker">01 / אבני הבניין</p><h1>תא אחד, שני מספרים.</h1><p>נוירון הוא תא חישוב. הוא מכפיל, מחבר ומחזיר תשובה. שנו את המשקלים ותראו מה קורה.</p></div><span className="an-index" aria-hidden="true">01</span></div>
    <div className="an-neuron-layout">
      <aside className="an-rail"><h2>מה נכנס לנוירון?</h2><div className="an-neuron-inputs">
        <label>קלט ראשון <b dir="ltr">{fmt(x)}</b><input aria-label="קלט ראשון" type="range" min="0" max="1" step=".1" value={x} onChange={e=>setX(Number(e.target.value))}/></label>
        <label>קלט שני <b dir="ltr">{fmt(y)}</b><input aria-label="קלט שני" type="range" min="0" max="1" step=".1" value={y} onChange={e=>setY(Number(e.target.value))}/></label>
        <h3>איזו תשובה נרצה לקבל?</h3><div className="an-row">{[0,1].map(v=><button key={v} aria-label={'תשובה רצויה '+v} aria-pressed={t===v} onClick={()=>setT(v)}>{v}</button>)}</div>
        <p className="an-muted">שנו את הקלטים ואת התשובה הרצויה. נסו לשנות את המשקלים בעצמכם, או לתת לנוירון ללמוד.</p>
      </div></aside>
      <section className="an-stage">
        <div className="an-stage-head"><h2>החישוב עצמו</h2><div className="an-key"><span><i/>משקל חיובי</span><span><i className="negative"/>משקל שלילי</span></div></div>
        <svg className="an-neuron-svg" viewBox="0 0 600 286" role="img" aria-label="שני מספרי קלט מחוברים לנוירון עם המשקלים הנוכחיים">
          <g fill="none">{[n.w1,n.w2].map((w,j)=><line key={j} x1="105" y1={j?211:72} x2="285" y2="141" stroke={w>=0?'#3155a2':'#b54b37'} strokeWidth={1+Math.min(7,Math.abs(w)*1.5)} opacity=".8"/>)}<line x1="332" y1="141" x2="498" y2="141" stroke="#3155a2" strokeWidth="2"/></g>
          <g textAnchor="middle" fontFamily="Arial" fill="#273343"><text x="80" y="22" fontSize="15" fontWeight="bold">קלטים</text><text x="307" y="22" fontSize="15" fontWeight="bold">נוירון</text><text x="533" y="22" fontSize="15" fontWeight="bold">תשובה</text>
          {[x,y].map((v,j)=><g key={j}><circle cx="80" cy={j?211:72} r="29" fill="#e5e8f2" stroke="#3155a2" strokeWidth="1.4"/><text x="80" y={j?218:79} fontSize="22">{fmt(v)}</text><text x="179" y={j?197:80} fontSize="17" fill={(j?n.w2:n.w1)>=0?'#3155a2':'#b54b37'}>{'× '+fmt(j?n.w2:n.w1)}</text></g>)}
          <circle cx="307" cy="141" r="48" fill="#3155a2"/><text x="307" y="135" fontSize="16" fill="#fff">חיבור</text><text x="307" y="155" fontSize="16" fill="#fff">{fmt(z)}</text><text x="307" y="210" fontSize="14">מוסיפים {fmt(n.b)}</text>
          <circle cx="533" cy="141" r="35" fill="#eddfc2" stroke="#a76b19" strokeWidth="2"/><text x="533" y="148" fontSize="22">{fmt(p)}</text><text x="533" y="201" fontSize="14">רוצים {t}</text>
          <text x="422" y="119" fontSize="12">המרה ל־0 עד 1</text><text x="305" y="260" fontSize="15" fontWeight="bold">{fmt(x)} × ({fmt(n.w1)}) + {fmt(y)} × ({fmt(n.w2)}) + ({fmt(n.b)}) = {fmt(z)}</text></g>
        </svg>
        <div className="an-neuron-adjust">{([{key:'w1',name:'משקל ראשון'},{key:'w2',name:'משקל שני'},{key:'b',name:'תוספת קבועה'}] as const).map(({key,name})=><label key={key}>{name} <b dir="ltr">{fmt(n[key])}</b><input type="range" min={-Math.max(6,Math.ceil(Math.abs(n[key])))} max={Math.max(6,Math.ceil(Math.abs(n[key])))} step=".05" value={n[key]} onChange={e=>setN(old=>({...old,[key]:Number(e.target.value)}))}/></label>)}</div>
        <div className="an-training"><button className={running?'an-stop':'an-primary'} onClick={()=>setRunning(v=>!v)}>{running?'עצור אימון':'התחל אימון רציף'}</button><button disabled={running} onClick={step}>צעד אחד</button><button onClick={()=>{setRunning(false);setN(initial);}}>איפוס</button><span role="status">{n.steps} צעדים</span></div>
        <div className="an-explain"><h3>מה משתנה בזמן האימון?</h3><p>הנוירון משווה את התשובה שלו לתשובה הנכונה. הוא משנה מעט את שלושת המספרים שבתוכו בכיוון שמקטין את הטעות. שימו לב: הקלט נשאר זהה, המשקלים משתנים.</p><details><summary>איך מחשבים את השינוי?</summary><p>מדד הטעות הוא ריבוע ההפרש. השיטה שמשמשת אותנו מחשבת בכמה הטעות משתנה אם משנים מעט כל משקל (גרדיאנט), ואז משנה את המשקל בכיוון ההפוך. ההמרה למספר בין 0 ל־1 נקראת Sigmoid.</p><p dir="ltr">Loss = ({p.toFixed(3)} − {t})² = {loss.toFixed(5)}</p></details></div>
      </section>
      <aside className="an-side"><h2>הטעות כרגע</h2><div className="an-big" dir="ltr">{loss.toFixed(4)}</div><p>ככל שהמספר קטן יותר, התשובה קרובה יותר לרצוי.</p><p>נסו לשנות משקל אחד ולראות אם הטעות גדלה או קטנה. אחר כך התחילו אימון וראו איך הנוירון משנה את משקליו בעצמו.</p><button className="an-next" onClick={next}>מה קורה כשמחברים נוירונים? ←</button></aside>
    </div>
  </article>;
}

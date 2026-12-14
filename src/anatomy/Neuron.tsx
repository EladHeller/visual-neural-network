import { useEffect, useState } from 'react';

type Rule='and'|'or'|'xor';
type N={w1:number;w2:number;b:number;steps:number;cursor:number};
const examples=[[0,0],[0,1],[1,0],[1,1]];
const initial:N={w1:.4,w2:-.7,b:.1,steps:0,cursor:0};
const target=(r:Rule,x:number,y:number)=>r==='and'?x*y:r==='or'?Number(x+y>0):Number(x!==y);
const value=(n:N,x:number,y:number)=>1/(1+Math.exp(-(n.w1*x+n.w2*y+n.b)));
function learn(n:N,r:Rule){
  const [x,y]=examples[n.cursor],p=value(n,x,y),t=target(r,x,y),g=2*(p-t)*p*(1-p);
  return {w1:n.w1-.5*g*x,w2:n.w2-.5*g*y,b:n.b-.5*g,steps:n.steps+1,cursor:(n.cursor+1)%4};
}
const fmt=(v:number)=>v.toFixed(2);
const rules: {id:Rule;name:string;desc:string;term:string}[]=[
  {id:'and',name:'שני המתגים דולקים',desc:'המנורה נדלקת רק כששניהם במצב 1.',term:'AND'},
  {id:'or',name:'לפחות מתג אחד דולק',desc:'המנורה נדלקת כשאחד מהם או שניהם במצב 1.',term:'OR'},
  {id:'xor',name:'בדיוק מתג אחד דולק',desc:'המנורה נדלקת כשמתג אחד דולק והשני כבוי.',term:'XOR'},
];
function Lamp({on}:{on:boolean}){
  return <svg className="an-lamp" viewBox="0 0 32 34" aria-hidden="true">
    {on&&<path d="M16 1v4M3 6l4 4M29 6l-4 4M1 17h5M31 17h-5" stroke="#a76b19" strokeWidth="1.5"/>}
    <path d="M11 25v-3c0-3-5-5-5-11a10 10 0 0120 0c0 6-5 8-5 11v3z" fill={on?'#edc465':'#e2e0d9'} stroke="#71695e" strokeWidth="1.3"/>
    <path d="M11 28h10m-8 3h6" stroke="#71695e" strokeWidth="1.5" strokeLinecap="round"/>
  </svg>;
}
function Switch({on}:{on:boolean}){
  return <span className={'an-switch '+(on?'on':'')}><i/>{on?'1':'0'}</span>;
}
function RuleMap({n,rule}:{n:N;rule:Rule}){
  const x=(v:number)=>32+v*118,y=(v:number)=>150-v*118;
  const points:[number,number][]=[];
  if(Math.abs(n.w2)>1e-9)for(const a of [-.15,1.15]){const b=-(n.w1*a+n.b)/n.w2;if(b>=-.15&&b<=1.15)points.push([a,b]);}
  if(Math.abs(n.w1)>1e-9)for(const b of [-.15,1.15]){const a=-(n.w2*b+n.b)/n.w1;if(a>=-.15&&a<=1.15)points.push([a,b]);}
  return <div className="an-rule-map"><svg viewBox="0 0 190 185" role="img" aria-label="ארבעת מצבי המתגים וקו ההחלטה של הנוירון">
    <path d="M14 168H173M14 168V10" stroke="#a8a69b" fill="none"/>
    {examples.map(([a,b],j)=><g key={j}><circle cx={x(a)} cy={y(b)} r="12" fill={target(rule,a,b)?'#edc465':'#fcfaf4'} stroke="#71695e" strokeWidth="1.5"/><text x={x(a)} y={y(b)+4} textAnchor="middle" fontSize="11" fill="#273343">{target(rule,a,b)}</text></g>)}
    {points.length>=2&&<line x1={x(points[0][0])} y1={y(points[0][1])} x2={x(points[1][0])} y2={y(points[1][1])} stroke="#3155a2" strokeWidth="2" strokeDasharray="5 3"/>}
    <g fill="#71695e" fontSize="11" textAnchor="middle"><text x="32" y="181">0</text><text x="150" y="181">1</text><text x="7" y="154">0</text><text x="7" y="36">1</text><text x="92" y="12">מתג 2 ↑</text><text x="97" y="164">מתג 1 →</text></g>
  </svg><p className="an-muted">צהוב = מנורה צריכה להידלק. הקו הכחול הוא הגבול שהנוירון מחשב בין כן ללא (אם הוא נמצא בתחום התרשים).</p></div>;
}
export default function Neuron({next}:{next:()=>void}){
  const [rule,setRule]=useState<Rule>('and'),[n,setN]=useState<N>(initial),[probe,setProbe]=useState(3),[running,setRunning]=useState(false);
  const [manual,setManual]=useState(true),[x1,setX1]=useState(1),[x2,setX2]=useState(.5),[goal,setGoal]=useState(1);
  const x=manual?x1:examples[probe][0],y=manual?x2:examples[probe][1],t=manual?goal:target(rule,x,y),z=x*n.w1+y*n.w2+n.b,p=value(n,x,y),loss=(p-t)**2;
  useEffect(()=>{
    if(!running)return;
    const timer=window.setInterval(()=>setN(old=>{
      if(!manual)return learn(old,rule);
      const a=value(old,x1,x2),g=2*(a-goal)*a*(1-a);
      return {...old,w1:old.w1-.5*g*x1,w2:old.w2-.5*g*x2,b:old.b-.5*g,steps:old.steps+1};
    }),90);
    return ()=>window.clearInterval(timer);
  },[running,rule,manual,x1,x2,goal]);
  function step(){setN(old=>{if(!manual)return learn(old,rule);const a=value(old,x1,x2),g=2*(a-goal)*a*(1-a);return {...old,w1:old.w1-.5*g*x1,w2:old.w2-.5*g*x2,b:old.b-.5*g,steps:old.steps+1};});}
  const avg=examples.reduce((sum,[a,b])=>sum+(value(n,a,b)-target(rule,a,b))**2,0)/4;
  return <article className="an-page">
    <div className="an-heading"><div><p className="an-kicker">01 / אבני הבניין</p><h1>תא אחד, שני מספרים.</h1><p>נוירון הוא תא חישוב. הוא מכפיל, מחבר ומחזיר תשובה. שנו את המשקלים ותראו מה קורה.</p></div><span className="an-index" aria-hidden="true">01</span></div>
    <div className="an-neuron-layout">
      <aside className="an-rail"><h2>מה לומדים?</h2><button className="an-task" aria-pressed={manual} onClick={()=>{setRunning(false);setManual(true);setN(initial);}}><b>1. נסו חישוב אחד</b><small>שנו קלטים ומשקלים ונסו להגיע לתשובה רצויה.</small></button>
      <div className="an-rule-intro"><h3>2. למדו את הנוירון כלל</h3><p>דמיינו מנורה שמחוברת לשני מתגים. כל מתג שולח 0 (כבוי) או 1 (דולק). האם נוירון אחד יכול ללמוד מתי להדליק את המנורה, רק מדוגמאות?</p></div>
      {rules.map(r=><button key={r.id} className="an-task" aria-pressed={!manual&&rule===r.id} onClick={()=>{setRunning(false);setRule(r.id);setManual(false);setN(initial);}}><b>{r.name}</b><small>{r.desc}</small></button>)}
      <p className="an-muted">בכל ניסוי יש ארבע דוגמאות. הכלל לא נכנס לחישוב עצמו: הנוירון מקבל רק שני מספרים ותשובה רצויה בזמן הלמידה.</p></aside>
      <section className="an-stage">
        <div className="an-stage-head"><h2>החישוב עצמו</h2><div className="an-key"><span><i/>משקל חיובי</span><span><i className="negative"/>משקל שלילי</span></div></div>
        {!manual&&<div className="an-rule-story"><div><span className="an-muted">המשימה הנבחרת</span><h3>{rules.find(r=>r.id===rule)?.name}</h3><p>{rules.find(r=>r.id===rule)?.desc} <span className="an-muted">({rules.find(r=>r.id===rule)?.term})</span></p></div><div className="an-rule-circuit" dir="ltr"><div><Switch on={x===1}/><Switch on={y===1}/></div><span aria-hidden="true">→</span><div><Lamp on={t===1}/><small dir="rtl">מה צריך לקרות</small></div><div><Lamp on={p>=.5}/><small dir="rtl">מה הנוירון חוזה</small></div></div></div>}
        <svg className="an-neuron-svg" viewBox="0 0 600 286" role="img" aria-label="שני מספרי קלט מחוברים לנוירון עם המשקלים הנוכחיים">
          <g fill="none">{[n.w1,n.w2].map((w,j)=><line key={j} x1="105" y1={j?211:72} x2="285" y2="141" stroke={w>=0?'#3155a2':'#b54b37'} strokeWidth={1+Math.min(7,Math.abs(w)*1.5)} opacity=".8"/>)}<line x1="332" y1="141" x2="498" y2="141" stroke="#3155a2" strokeWidth="2"/></g>
          <g textAnchor="middle" fontFamily="Arial" fill="#273343"><text x="80" y="22" fontSize="15" fontWeight="bold">{manual?'קלטים':'מתגים'}</text><text x="307" y="22" fontSize="15" fontWeight="bold">נוירון</text><text x="533" y="22" fontSize="15" fontWeight="bold">{manual?'תשובה':'ציון להדלקה'}</text>
          {[x,y].map((v,j)=><g key={j}><circle cx="80" cy={j?211:72} r="29" fill="#e5e8f2" stroke="#3155a2" strokeWidth="1.4"/><text x="80" y={j?218:79} fontSize="22">{fmt(v)}</text><text x="179" y={j?197:80} fontSize="17" fill={(j?n.w2:n.w1)>=0?'#3155a2':'#b54b37'}>{'× '+fmt(j?n.w2:n.w1)}</text></g>)}
          <circle cx="307" cy="141" r="48" fill="#3155a2"/><text x="307" y="135" fontSize="16" fill="#fff">חיבור</text><text x="307" y="155" fontSize="16" fill="#fff">{fmt(z)}</text><text x="307" y="210" fontSize="14">מוסיפים {fmt(n.b)}</text>
          <circle cx="533" cy="141" r="35" fill="#eddfc2" stroke="#a76b19" strokeWidth="2"/><text x="533" y="148" fontSize="22">{fmt(p)}</text><text x="533" y="201" fontSize="14">{manual?'רוצים '+t:p>=.5?'להדליק (1)':'לכבות (0)'}</text>
          <text x="422" y="119" fontSize="12">המרה ל־0 עד 1</text><text x="305" y="260" fontSize="15" fontWeight="bold">{fmt(x)} × ({fmt(n.w1)}) + {fmt(y)} × ({fmt(n.w2)}) + ({fmt(n.b)}) = {fmt(z)}</text></g>
        </svg>
        <div className="an-neuron-adjust">{([{key:'w1',name:'משקל ראשון'},{key:'w2',name:'משקל שני'},{key:'b',name:'תוספת קבועה'}] as const).map(({key,name})=><label key={key}>{name} <b dir="ltr">{fmt(n[key])}</b><input type="range" min={-Math.max(6,Math.ceil(Math.abs(n[key])))} max={Math.max(6,Math.ceil(Math.abs(n[key])))} step=".05" value={n[key]} onChange={e=>setN(old=>({...old,[key]:Number(e.target.value)}))}/></label>)}</div>
        {manual&&<div className="an-neuron-adjust"><label>קלט 1: {fmt(x1)}<input type="range" min="0" max="1" step=".1" value={x1} onChange={e=>setX1(Number(e.target.value))}/></label><label>קלט 2: {fmt(x2)}<input type="range" min="0" max="1" step=".1" value={x2} onChange={e=>setX2(Number(e.target.value))}/></label><div>תשובה רצויה<div className="an-row">{[0,1].map(v=><button key={v} aria-pressed={goal===v} onClick={()=>setGoal(v)}>{v}</button>)}</div></div></div>}
        <div className="an-training"><button className={running?'an-stop':'an-primary'} onClick={()=>setRunning(v=>!v)}>{running?'עצור אימון':'התחל אימון רציף'}</button><button disabled={running} onClick={step}>צעד אחד</button><button onClick={()=>{setRunning(false);setN(initial);}}>איפוס</button><span role="status">{n.steps} צעדים</span></div>
        <div className="an-explain"><h3>מה משתנה בזמן האימון?</h3><p>הנוירון משווה את התשובה שלו לתשובה הנכונה. הוא משנה מעט את שלושת המספרים שבתוכו בכיוון שמקטין את הטעות. {manual?'שימו לב: הקלט נשאר זהה, המשקלים משתנים.':'בכל צעד הוא מקבל מצב אחר של שני המתגים ואת התשובה הרצויה. אותם משקלים משמשים את כל ארבע הדוגמאות.'}</p><details><summary>איך מחשבים את השינוי?</summary><p>מדד הטעות הוא ריבוע ההפרש. השיטה שמשמשת אותנו מחשבת בכמה הטעות משתנה אם משנים מעט כל משקל (גרדיאנט), ואז משנה את המשקל בכיוון ההפוך. ההמרה למספר בין 0 ל־1 נקראת Sigmoid.</p><p dir="ltr">Loss = ({p.toFixed(3)} − {t})² = {loss.toFixed(5)}</p></details></div>
      </section>
      <aside className="an-side">{manual?<><h2>הטעות כרגע</h2><div className="an-big" dir="ltr">{loss.toFixed(4)}</div><p>ככל שהמספר קטן יותר, התשובה קרובה יותר לרצוי.</p><p>כשהצלחתם להתאים תשובה אחת, נסו את משימות המנורה. שם צריך שאותם משקלים יתאימו לארבע דוגמאות שונות.</p></>:<>
        <h2>כל ארבע דוגמאות האימון</h2><p className="an-muted">לחצו על מצב מתגים כדי לבדוק אותו בתרשים. בזמן האימון הנוירון עובר על כל ארבעת המצבים בתורם.</p>
        <div className="an-rule-examples">{examples.map(([a,b],j)=>{const desired=target(rule,a,b),score=value(n,a,b),hit=Number(score>=.5)===desired;return <button key={j} aria-pressed={j===probe} onClick={()=>setProbe(j)} className="an-rule-example"><span className="an-switch-pair" dir="ltr"><Switch on={a===1}/><Switch on={b===1}/></span><span className="an-expected-lamp"><Lamp on={desired===1}/><small>{desired?'להדליק':'לכבות'}</small></span><span className={'an-rule-score '+(hit?'correct':'wrong')}><b dir="ltr">{fmt(score)}</b><small>{hit?'נכון':'טעות'}</small></span>{running&&j===n.cursor&&<span className="an-next-sample">הדוגמה הבאה</span>}</button>;})}</div>
        <div className="an-metric"><small>כמה מצבים סווגו נכון? (ציון 0.5 ומעלה = דולק)</small><b>{examples.filter(([a,b])=>Number(value(n,a,b)>=.5)===target(rule,a,b)).length} / 4</b></div><div className="an-metric"><small>טעות ממוצעת בכל הדוגמאות</small><b>{avg.toFixed(4)}</b></div>
        {rule==='xor'?<div className="an-xor-note"><h3>למה האימון לא מספיק?</h3><p>נוירון כזה יכול לחלק את המצבים לשתי קבוצות באמצעות קו ישר אחד. כאן המצבים שבהם המנורה דולקת נמצאים בשתי פינות מנוגדות. אין קו ישר שמפריד אותם משתי הפינות הכבויות. נסו לאמן או לשנות משקלים: נוירון אחד לא יכול לענות נכון על כל הארבעה יחד.</p><RuleMap n={n} rule={rule}/><p>זה בדיוק אחד הצרכים ברשת: כמה תאי חישוב יחד יכולים ליצור כלל מורכב יותר.</p></div>:<><p>נסו לאמן עד שכל ארבע הדוגמאות נכונות. אז עברו למשימה של בדיוק מתג אחד ובדקו אם אותו סוג נוירון מצליח גם שם.</p><details><summary>איך רואים את גבול ההחלטה?</summary><RuleMap n={n} rule={rule}/></details></>}
        </>}<button className="an-next" onClick={next}>מה קורה כשמחברים נוירונים? ←</button></aside>
    </div>
  </article>;
}

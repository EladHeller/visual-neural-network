import { useEffect, useRef, useState } from 'react';
import { Network } from '../studio/network';
import type { Architecture, DenseInput, Example } from '../studio/network';
import { tasks, answer, blank } from './data';
import type { Task, TaskId } from './data';
import { createSession, keyFor, snapshot, work, addSample, trainOne, evaluationOne } from './session';
import type { Session, View } from './session';
import Diagram from './Diagram';
import type { Focus } from './Diagram';
import { Drawing, Pixels, FocusPanel, FocusControls, History } from './Widgets';
import Neuron from './Neuron';
import './anatomy.css';
import { fontSources } from './fontExamples';

type Page='neuron'|Architecture;
const chapters:Record<Page,{number:string;title:string;name:string;description:string;defaultTask:TaskId}>={
  neuron:{number:'01',title:'נוירון אחד',name:'יסודות',description:'',defaultTask:'basic'},
  dense:{number:'02',title:'כל מספר יכול להשפיע.',name:'Dense',description:'תאי חישוב מחוברים זה לזה. כל חיבור מקבל משקל משלו. יחד הם לומדים לזהות דפוסים.',defaultTask:'basic'},
  cnn:{number:'03',title:'אותו מסנן, בכל מקום.',name:'CNN',description:'במקום להסתכל בכל פעם על כל התמונה, מחפשים דפוסים קטנים וחוזרים. רואים מה נמצא בכל אזור.',defaultTask:'shapes'},
  transformer:{number:'04',title:'מה קשור למה?',name:'Transformer',description:'כל חלק בתמונה יכול לאסוף מידע מכל החלקים האחרים. הקשרים משתנים בהתאם לציור.',defaultTask:'relation'},
};
const seq=(n:number)=>Array.from({length:n},(_,i)=>i);
const initialFocus:Focus={kind:'all',index:0};
function getTask(id:TaskId){return tasks.find(t=>t.id===id)!;}
function Gallery({title,examples,task,selected,onSelect}:{title:string;examples:Example[];task:Task;selected:number[];onSelect:(e:Example)=>void}){
  const [page,setPage]=useState(0),count=Math.max(1,Math.ceil(examples.length/12)),p=Math.min(page,count-1);
  return <section className="an-gallery"><div className="an-gallery-head"><h2>{title} <small>{examples.length}</small></h2><div className="an-gallery-nav"><button aria-label={'עמוד קודם: '+title} disabled={p===0} onClick={()=>setPage(p-1)}>→</button><span dir="ltr">{p+1}/{count}</span><button aria-label={'עמוד הבא: '+title} disabled={p===count-1} onClick={()=>setPage(p+1)}>←</button></div></div><div className="an-strip">{examples.slice(p*12,p*12+12).map((e,n)=><button key={n} aria-pressed={e.pixels.every((v,i)=>v===selected[i])} onClick={()=>onSelect(e)}><Pixels pixels={e.pixels}/><span>{answer(task,e.target)}</span></button>)}</div><p className="an-muted">{title==='ציורים לאימון'?'הרשת מקבלת את הציור ואת התשובה הנכונה.':'הציורים האלה לא משתתפים בלמידה. לחצו כדי לבדוק אותם.'}</p></section>;
}
function Predictions({view}:{view:View}){
  const scores=view.inspection.scores,labels=view.task.labels;
  const winners=view.task.objective==='single'?[scores.indexOf(Math.max(...scores))]:seq(scores.length).filter(n=>scores[n]>=.5);
  return <div className="an-predictions"><h3>מה הרשת חושבת?</h3><div className="an-result">{winners.length?winners.map(n=>labels[n]).join(' + '):'אף צורה'}</div>{view.expected&&<p className="an-known">תשובה נכונה: {answer(view.task,view.expected)}</p>}<div className="an-result-list">{labels.map((label,n)=><div key={label} className="an-result-row"><span>{label}</span><span className="an-bar"><i style={{width:100*scores[n]+'%'}}/></span><b dir="ltr">{(scores[n]*100).toFixed(0)}%</b></div>)}</div><p className="an-muted">האחוזים הם ציוני הרשת, לא הבטחה שהיא צודקת. {view.task.objective==='multi'?'ציון של 50% ומעלה נחשב לזיהוי.':''}</p></div>;
}
export default function Anatomy({openLegacy}:{openLegacy:()=>void}){
  const [page,setPage]=useState<Page>('neuron'),[view,setView]=useState<View|null>(null),[running,setRunning]=useState(false),[focus,setFocus]=useState<Focus>(initialFocus),[zoom,setZoom]=useState(false);
  const [count,setCount]=useState(24),[rate,setRate]=useState(.003),[mode,setMode]=useState<DenseInput>('projection'),[target,setTarget]=useState<number[]>([]),[notice,setNotice]=useState(''),[slow,setSlow]=useState(false);
  const sessions=useRef(new Map<string,Session>()),lastKeys=useRef(new Map<Architecture,string>()),active=useRef<Session|null>(null);
  function publish(s:Session){setView(snapshot(s));}
  function stop(){if(active.current){active.current.remaining=0;publish(active.current);}setRunning(false);}
  function open(arch:Architecture,task:Task,chosenMode:DenseInput,chosenCount:number){
    if(active.current)active.current.remaining=0;
    setRunning(false);setPage(arch);setFocus(initialFocus);setZoom(false);setNotice('');setMode(chosenMode);setCount(chosenCount);
    const key=keyFor(arch,task,chosenMode,chosenCount),s=sessions.current.get(key)??createSession(arch,task,chosenMode,chosenCount);
    sessions.current.set(key,s);lastKeys.current.set(arch,key);active.current=s;s.remaining=0;
    setTarget(s.expected?.slice()??Array(s.task.labels.length).fill(0));publish(s);
  }
  function chapter(next:Page){
    if(next==='neuron'){stop();setPage(next);return;}
    const last=lastKeys.current.get(next),saved=last?sessions.current.get(last):undefined;
    open(next,saved?.task??getTask(chapters[next].defaultTask),saved?.mode??(next==='dense'?'projection':'pixels'),saved?.count??(next==='transformer'?32:24));
  }
  function pick(e:Example){const s=active.current;if(!s)return;s.probe=e.pixels.slice();s.expected=e.target.slice();setTarget(e.target.slice());setNotice('');publish(s);}
  function image(pixels:number[]){const s=active.current;if(!s)return;s.probe=pixels.slice();s.expected=null;setTarget(Array(s.task.labels.length).fill(0));setNotice('');publish(s);}
  function save(split:'train'|'test'){
    const s=active.current;if(!s||running)return;
    if(!s.probe.some(Boolean)){setNotice('ציירו משהו לפני השמירה.');return;}
    if(s.task.objective==='single'&&target.filter(Boolean).length!==1){setNotice('סמנו מה באמת מצויר בתמונה.');return;}
    if(!addSample(s,{pixels:s.probe,target},split)){setNotice('הציור הזה כבר קיים באחד המאגרים.');return;}
    s.expected=target.slice();setNotice(split==='train'?'הציור ייכלל באימון הבא.':'הציור נוסף לבדיקה בלבד.');publish(s);
  }
  function reset(){
    const s=active.current;if(!s)return;setRunning(false);s.remaining=0;s.evaluation=null;s.model=new Network(s.arch,s.task.labels.length,s.task.objective,42,s.mode);s.steps=0;s.epoch=0;s.cursor=0;s.sum=0;s.history=[];s.last=null;s.lastBefore=0;s.lastAfter=0;setNotice('אופסו המשקלים. הדוגמאות נשמרו.');publish(s);
  }
  function start(cycles=Infinity){const s=active.current;if(!s)return;s.remaining=Number.isFinite(cycles)?cycles*s.train.length:Infinity;setRunning(true);publish(s);}
  function step(){
    const s=active.current;if(!s||running)return;
    // Finish the evaluation of the previous completed epoch before changing weights.
    while(s.evaluation)evaluationOne(s);
    trainOne(s,rate);if(s.last)s.lastAfter=s.model.loss(s.last);
    while(s.evaluation)evaluationOne(s);
    publish(s);
  }
  useEffect(()=>{
    if(!running)return;
    let last=0;
    const timer=window.setInterval(()=>{
      const s=active.current;if(!s)return;
      work(s,rate,slow?8:12,slow?1:36);
      const now=performance.now(),done=s.remaining<=0&&!s.evaluation;
      if(done||now-last>=120){setView(snapshot(s));last=now;}
      if(done)setRunning(false);
    },slow?170:24);
    return ()=>window.clearInterval(timer);
  },[running,rate,slow]);
  const metric=view?.history.at(-1);
  return <div className="anatomy" dir="rtl">
    <header className="an-header"><div className="an-brand"><strong>אנטומיה של רשת</strong><small>מעבדה להבנת רשתות נוירונים</small></div><nav aria-label="פרקי הלימוד">{(Object.keys(chapters) as Page[]).map(p=><button key={p} aria-current={page===p?'page':undefined} onClick={()=>chapter(p)}><span>{chapters[p].number}</span>{chapters[p].name}</button>)}</nav><button className="an-legacy" onClick={()=>{stop();openLegacy();}}>המעבדה המקורית</button></header>
    <main className="an-main">{page==='neuron'?<Neuron next={()=>chapter('dense')}/>:view&&<article className="an-page">
      <div className="an-heading"><div><p className="an-kicker">{chapters[page].number} / {chapters[page].name}</p><h1>{chapters[page].title}</h1><p>{chapters[page].description}</p></div><span className="an-index" aria-hidden="true">{chapters[page].number}</span></div>
      <nav className="an-mobile-jump" aria-label="ניווט בתוך המעבדה"><a href="#an-network">הרשת</a><a href="#an-draw">ציור לבדיקה</a><a href="#an-tasks">משימות</a><a href="#an-examples">דוגמאות</a></nav>
      <div className="an-workspace">
        <aside className="an-rail" id="an-tasks"><h2>מה נלמד לזהות?</h2><div className="an-tasks">{tasks.map(t=><button key={t.id} className="an-task" aria-pressed={view.task.id===t.id} onClick={()=>open(page,t,mode,count)}><b>{t.title}</b><small>{t.prompt}</small></button>)}</div><h3>כמות דוגמאות מכל סוג</h3><div className="an-row">{(page==='transformer'?[8,24,32,48]:[8,24,48]).map(n=><button key={n} aria-pressed={count===n} onClick={()=>open(page,view.task,mode,n)}>{n}</button>)}</div><p className="an-muted">כמות גדולה לא בהכרח טובה יותר. בדקו כמה דוגמאות מספיקות כדי ללמוד.</p>{page==='dense'&&<><h3>איך הופכים ציור למספרים?</h3><button className="an-task" aria-pressed={mode==='projection'} onClick={()=>open(page,view.task,'projection',count)}><b>סכומי שורות ועמודות</b><small>50 מספרים, לאחר הגדלת הציור.</small></button><button className="an-task" aria-pressed={mode==='pixels'} onClick={()=>open(page,view.task,'pixels',count)}><b>כל הפיקסלים</b><small>576 מספרים, ללא הגדלה.</small></button></>}</aside>
        <section className="an-stage" id="an-network">
          <div className="an-stage-head"><h2>הרשת עצמה</h2><div className="an-key"><span><i/>{page==='transformer'?'עוצמת קשר':'משקל חיובי'}</span>{page!=='transformer'&&<span><i className="negative"/>משקל שלילי</span>}<span><i className="focus"/>בחירה</span></div></div>
          <div className="an-graph-shell"><div className={'an-graph '+(zoom?'zoom':'')}><Diagram arch={page} mode={mode} image={view.image} inspection={view.inspection} labels={view.task.labels} focus={focus} onFocus={setFocus}/></div><div className="an-diagram-tools"><span>התרשים מראה את הציור לבדיקה ואת המשקלים העדכניים.</span><button onClick={()=>setZoom(v=>!v)}>{zoom?'התאם למסך':'הגדל תרשים'}</button></div></div>
          <FocusControls view={view} focus={focus} onFocus={setFocus}/>
          <div className="an-training"><button className={running?'an-stop':'an-primary'} onClick={()=>running?stop():start()}>{running?'עצור אימון':'התחל אימון רציף'}</button><button disabled={running} onClick={step}>צעד אחד</button><button disabled={running} onClick={()=>start(1)}>סיבוב אחד</button><button disabled={running} onClick={()=>start(5)}>5 סיבובים</button><button onClick={reset}>אפס משקלים</button><label className="an-slow"><input type="checkbox" checked={slow} onChange={e=>setSlow(e.target.checked)}/> האטה להתבוננות</label><span role="status">{view.steps} צעדים · {view.epoch} סיבובים{view.evaluating?(running?' · בודקים…':' · בדיקה מושהית'):''}</span></div>
          <FocusPanel view={view} focus={focus} onFocus={setFocus}/>
          <div className="an-learning"><div><h3>האם הרשת לומדת?</h3><div className="an-metric"><small>דיוק בציורים שלא השתתפו באימון</small><b dir="ltr">{metric?(100*metric.accuracy).toFixed(0)+'%':'—'}</b></div><p className="an-muted">סיבוב אחד = מעבר על כל ציורי האימון. ציון טוב באימון לבדו לא מספיק.</p></div><History points={view.history}/><div className="an-last"><h3>הדוגמה האחרונה באימון</h3>{view.last?<><button className="an-last-img" onClick={()=>view.last&&pick(view.last)} title="פתח את הדוגמה לבדיקה"><Pixels pixels={view.last.pixels}/><span>{answer(view.task,view.last.target)}</span></button><p>הטעות לפני הצעד: <b>{view.lastBefore.toFixed(3)}</b><br/>אחריו: <b>{view.lastAfter.toFixed(3)}</b></p></>:<p className="an-muted">כשתתחילו לאמן, נראה כאן מאיזו דוגמה למדה הרשת.</p>}</div></div>
        </section>
        <aside className="an-side" id="an-draw"><h2>ציור לבדיקה</h2><Drawing key={view.key} image={view.image} onImage={image}/><div className="an-row"><button onClick={()=>{const e=view.test[Math.floor(Math.random()*view.test.length)];if(e)pick(e);}}>דוגמה חדשה</button><button onClick={()=>image(blank())}>ציור חדש</button></div><Predictions view={view}/>
          <div className="an-labeling"><h3>ללמד ציור משלכם</h3><p className="an-muted">סמנו מה באמת ציירתם, ואז הוסיפו את הציור למאגר. זו התשובה הנכונה שאתם נותנים לרשת, לא הניחוש שלה.</p><div className="an-labels">{view.task.labels.map((label,n)=><button key={label} aria-pressed={Boolean(target[n])} onClick={()=>setTarget(old=>view.task.objective==='single'?old.map((_,j)=>Number(j===n)):old.map((v,j)=>n===j?1-v:v))}>{label}</button>)}</div><div className="an-row"><button disabled={running} onClick={()=>save('train')}>הוסף לאימון</button><button disabled={running} onClick={()=>save('test')}>הוסף לבדיקה</button></div><p role="status" className="an-notice">{notice}</p></div>
        </aside>
      </div>
      <div className="an-galleries" id="an-examples"><Gallery key={view.key+'-train'} title="ציורים לאימון" examples={view.train} task={view.task} selected={view.image} onSelect={pick}/><Gallery key={view.key+'-test'} title="ציורים לבדיקה" examples={view.test} task={view.task} selected={view.image} onSelect={pick}/></div>
      <div className="an-foot"><div><h3>נסו עכשיו</h3><p>{page==='dense'?'בחרו נוירון, התחילו אימון והסתכלו על עובי וצבע הקווים. אחר כך ציירו אות משלכם, שונה מהדוגמאות.':page==='cnn'?'בחרו מסנן, עברו בין תאים במפת התגובה, ואז ציירו קו במקום אחר. האם התגובה זזה איתו?':'בחרו חלק בתמונה ושנו את הציור. שימו לב שעוצמות הקשב משתנות בלי שהמשקלים הנלמדים השתנו. אחר כך נסו את משימת שני הקווים.'}</p><p className="an-muted an-font-sources">דוגמאות האותיות מבוססות על {fontSources().Arial} ו־{fontSources().David}, עם שינויים קטנים בגודל, בעובי ובנטייה. אלו אותיות דפוס, לא מאגר כתב יד אנושי.</p></div><details><summary>מידע טכני למי שרוצה להעמיק</summary><p>מספר המשקלים והתוספות הנלמדות: {view.inspection.parameters.toLocaleString()}. גודל הקלט 24×24 פיקסלים. הרשת משתמשת ב־Backpropagation (חישוב השפעת כל משקל על הטעות) וב־Adam לעדכון המשקלים. מדד הטעות הוא Cross entropy.</p><label>קצב השינוי במשקלים <select value={rate} disabled={running} onChange={e=>setRate(Number(e.target.value))}>{[.0003,.001,.003,.01].map(v=><option key={v} value={v}>{v}</option>)}</select></label>{page==='transformer'&&<p>זהו Transformer קטן לתמונות: חלוקה ל־16 חלקים, ייצוגים בני 16 מספרים, שני ראשי קשב, חיבור המידע המקורי (residual), נרמול, ועיבוד נוסף לכל חלק (feed-forward). לבסוף מחברים את הייצוגים לשכבת תשובות. עובי קווי הקשב הוא משקל ערבוב, לא הסבר סיבתי להחלטה.</p>}</details></div>
    </article>}</main>
  </div>;
}

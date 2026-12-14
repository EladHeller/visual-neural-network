import { useState } from 'react';
import { SIZE } from './network';
import type { Architecture, Inspection, MatrixView } from './network';

type Props = { arch: Architecture; inspection: Inspection; pixels: number[]; labels: string[] };
const seq = (n: number) => Array.from({ length: n }, (_, i) => i);
const row = (m: MatrixView, i: number) => m.values.slice(i * m.cols, (i + 1) * m.cols);
const col = (m: MatrixView, i: number) => seq(m.rows).map(r => m.values[r * m.cols + i]);
const number = (n: number) => n.toFixed(2);
const shade = (v: number, max: number) => 'rgba(8,125,128,' + (0.12 + 0.88 * Math.min(1, Math.abs(v) / Math.max(max, 1e-9))) + ')';
const weightColor = (v: number) => v < 0 ? '#c85b48' : '#087d80';
const magnitude = (values: number[]) => Math.max(1e-9, ...values.map(Math.abs));
function Tile({ values, side, x, y, size, binary = false, selected = -1, onSelect }: {
  values: number[]; side: number; x: number; y: number; size: number; binary?: boolean; selected?: number; onSelect?: (index: number) => void;
}) {
  const cell = size / side, max = magnitude(values);
  return <g>{values.map((v, i) => <rect key={i} x={x + i % side * cell} y={y + Math.floor(i / side) * cell} width={cell} height={cell}
    fill={binary ? (v ? '#193c40' : '#fff') : shade(v, max)} stroke={i === selected ? '#d58a2e' : '#c6d9d4'} strokeWidth={i === selected ? 2 : .35}
    onClick={onSelect ? () => onSelect(i) : undefined} className={onSelect ? 'graph-click' : undefined}><title>{'[' + Math.floor(i / side) + ',' + i % side + '] = ' + number(v)}</title></rect>)}</g>;
}
function Caption({ x, y = 20, children }: { x: number; y?: number; children: string }) {
  return <text x={x} y={y} textAnchor="middle" fontSize="15" fontWeight="700" fill="#193c40">{children}</text>;
}
function Arrow({ x1, x2, y }: { x1: number; x2: number; y: number }) {
  return <path d={'M'+x1+' '+y+' H'+x2+' m-7 -5 l7 5 -7 5'} stroke="#719e99" strokeWidth="1.7" fill="none"/>;
}
function Connections({ values, points, x, y }: { values: number[]; points: { x: number; y: number }[]; x: number; y: number }) {
  const max = magnitude(values);
  return <g>{values.map((w, i) => <line key={i} x1={points[i].x} y1={points[i].y} x2={x} y2={y} stroke={weightColor(w)} strokeOpacity={.08 + .7 * Math.abs(w) / max} strokeWidth={.35 + 1.7 * Math.abs(w) / max}><title>{'משקל: '+number(w)}</title></line>)}</g>;
}
function Hidden({ values, x, selected, onSelect }: { values: number[]; x: number; selected: number; onSelect: (i: number) => void }) {
  const max = magnitude(values);
  return <g>{values.map((v, i) => <g key={i} onClick={() => onSelect(i)} className="graph-click"><circle cx={x + i % 4 * 24} cy={58 + Math.floor(i / 4) * 32} r="9" fill={shade(v,max)} stroke={i === selected ? '#d58a2e' : '#087d80'} strokeWidth={i === selected ? 3 : 1}/><title>{'נוירון '+(i+1)+': '+number(v)}</title></g>)}</g>;
}
function outputIndices(scores: number[]) {
  // Keep the natural class order for a small task. For alphabets, show the six
  // strongest predictions; the adjacent full results list includes every class.
  return scores.length<=6?seq(scores.length):seq(scores.length).sort((a,b)=>scores[b]-scores[a]).slice(0,6).sort((a,b)=>a-b);
}
function Outputs({ scores, labels, x, indices }: { scores: number[]; labels: string[]; x: number; indices: number[] }) {
  return <g>{indices.map((i,n) => <g key={i} transform={'translate('+x+','+(60+n*32)+')'}>
    <circle cx="0" cy="0" r="8" fill={shade(scores[i],1)} stroke="#087d80" strokeWidth="1"/>
    <text x="15" y="4" fontSize="12" fill="#193c40" textAnchor="start">{labels[i]}</text>
    <rect x="66" y="-5" width="56" height="10" rx="3" fill="#e4ece9"/><rect x="66" y="-5" width={56*scores[i]} height="10" rx="3" fill="#087d80"/>
    <text x="128" y="4" fontSize="11" fill="#193c40">{Math.round(scores[i]*100)+'%'}</text></g>)}</g>;
}
function OutputConnections({ weights, indices, hiddenX, outputX, selected }: { weights: MatrixView; indices: number[]; hiddenX: number; outputX: number; selected: number }) {
  const max = magnitude(weights.values);
  return <g>{indices.flatMap((label,n)=>seq(weights.rows).map(h=>{
    const w=weights.values[h*weights.cols+label], strong=h===selected;
    return <line key={label+'-'+h} x1={hiddenX+h%4*24} y1={58+Math.floor(h/4)*32} x2={outputX} y2={60+n*32} stroke={weightColor(w)} strokeOpacity={(strong?.30:.025)+(strong?.6:.18)*Math.abs(w)/max} strokeWidth={(strong?.7:.25)+(strong?1.8:.8)*Math.abs(w)/max}><title>{'משקל מנוירון '+(h+1)+' לתשובה: '+number(w)}</title></line>;
  }))}</g>;
}
function Picker({ label, value, count, change, labels }: { label: string; value: number; count: number; change: (n: number) => void; labels?: string[] }) {
  return <label>{label} <select value={value} onChange={e => change(Number(e.target.value))}>{seq(count).map(n=><option key={n} value={n}>{labels?.[n] ?? n+1}</option>)}</select></label>;
}
const describe: Record<Architecture,string> = {
  dense:'כל נקודה באמצע היא תא חישוב (נוירון). הוא מקבל מספרים מכל פיקסלי התמונה, מכפיל אותם במשקלים ומחבר. בחרו תא ותראו את החיבורים האמיתיים שלו.',
  cnn:'במקום לתת לכל תא את כל התמונה, מסתכלים בכל פעם על ריבוע קטן. אותו מסנן מחפש דפוס דומה במקומות רבים. אחר כך מחברים את המידע כדי לזהות את הציור.',
  transformer:'מחלקים את התמונה ל־16 חלקים. כל חלק יכול לקבל מידע מכל החלקים האחרים, גם הרחוקים ממנו. בחרו חלק וראו לאילו חלקים הוא נותן יותר תשומת לב.',
};
export default function NetworkGraph({ arch, inspection:i, pixels, labels }: Props) {
  const [pixel,setPixel]=useState(300),[hidden,setHidden]=useState(0),[filter,setFilter]=useState(0),[cell,setCell]=useState(65),[query,setQuery]=useState(0),[head,setHead]=useState(0),[all,setAll]=useState(false);
  const h = arch==='dense'?i.layers[1].values:arch==='cnn'?i.layers[2].values:[];
  const outputs = outputIndices(i.scores);
  const hiddenPoints=seq(24).map(n=>({x:420+n%4*24,y:58+Math.floor(n/4)*32}));
  const denseWeights=arch==='dense'?col(i.weights[0],hidden):[];
  const inputPoints=seq(SIZE*SIZE).map(n=>({x:20+(n%SIZE+.5)*7,y:43+(Math.floor(n/SIZE)+.5)*7}));
  const visible = all ? seq(SIZE*SIZE) : seq(SIZE*SIZE).sort((a,b)=>Math.abs(denseWeights[b])-Math.abs(denseWeights[a])).slice(0,36);
  const map=arch==='cnn'?col(i.layers[0],filter):[];
  const pool=arch==='cnn'?col(i.layers[1],filter):[];
  const convX=cell%12*2-1,convY=Math.floor(cell/12)*2-1;
  const attention=arch==='transformer'?row(i.attention[head],query):[];
  const tokenPoint=(n:number,x:number)=>({x:x+n%4*30,y:61+Math.floor(n/4)*34});
  const finalTokens=arch==='transformer'?i.layers.find(m=>m.name==='Feed-forward + residual + norm') : undefined;
  const convPatch=arch==='cnn'?seq(9).map(n=>{const x=convX+n%3,y=convY+Math.floor(n/3);return x>=0&&x<SIZE&&y>=0&&y<SIZE?pixels[y*SIZE+x]:0;}):[];
  const convWeights=arch==='cnn'?col(i.weights[0],filter):[];
  const convBias=arch==='cnn'?i.biases[0].values[filter]:0;
  const convSum=convPatch.reduce((sum,v,n)=>sum+v*convWeights[n],0);
  const denseBias=arch==='dense'?i.biases[0].values[hidden]:0;
  const denseSum=denseWeights.reduce((sum,w,n)=>sum+w*pixels[n],0);
  const valueMatrix=arch==='transformer'?i.layers.find(m=>m.name==='V'+(head+1)):undefined;
  const mixedValue=valueMatrix?attention.reduce((sum,w,n)=>sum+w*valueMatrix.values[n*valueMatrix.cols],0):0;
  return <section className="panel live-network"><h2>הרשת עצמה</h2><p>{describe[arch]}</p>
    <div className="draw-tools">
      {arch!=='transformer'&&<Picker label="נוירון" value={hidden} count={24} change={setHidden}/>}
      {arch==='dense'&&<label><input type="checkbox" checked={all} onChange={e=>setAll(e.target.checked)}/> כל 576 החיבורים לנוירון</label>}
      {arch==='cnn'&&<Picker label="מסנן" value={filter} count={8} change={setFilter}/>}
      {arch==='transformer'&&<><Picker label="חלק בתמונה" value={query} count={16} change={setQuery}/><Picker label="מנגנון קשב" value={head} count={2} change={setHead}/></>}
    </div>
    <div className="graph-scroll" dir="ltr"><svg className="network-svg" viewBox={arch==='cnn'?'0 0 910 275':'0 0 730 275'} role="img" aria-label={'מבנה רשת '+arch+' והערכים הנוכחיים'}>
      {arch==='dense'&&<>
        <Caption x={104}>פיקסלים</Caption><Caption x={456}>24 נוירונים</Caption><Caption x={650}>תשובות</Caption>
        <Connections values={visible.map(n=>denseWeights[n])} points={visible.map(n=>inputPoints[n])} x={hiddenPoints[hidden].x} y={hiddenPoints[hidden].y}/>
        {hiddenPoints.map((p,n)=>{const w=i.weights[0].values[pixel*24+n];return <line key={n} x1={inputPoints[pixel].x} y1={inputPoints[pixel].y} x2={p.x} y2={p.y} stroke={weightColor(w)} strokeWidth={.8+Math.min(2,Math.abs(w)*8)} strokeOpacity=".65"><title>{'משקל הפיקסל לנוירון '+(n+1)+': '+number(w)}</title></line>})}
        <OutputConnections weights={i.weights[1]} indices={outputs} hiddenX={420} outputX={565} selected={hidden}/>
        <Tile values={pixels} side={SIZE} x={20} y={43} size={168} binary selected={pixel} onSelect={setPixel}/>
        <Hidden values={h} x={420} selected={hidden} onSelect={setHidden}/>
        <Outputs scores={i.scores} labels={labels} x={565} indices={outputs}/>
        <Caption x={104} y={235}>576 מספרים</Caption>
        <text x="270" y="235" textAnchor="middle" fontSize="12" fill="#546f71">{all?'כל החיבורים':'36 המשקלים החזקים ביותר'}</text>
      </>}
      {arch==='cnn'&&<>
        <Caption x={85}>תמונה</Caption><Caption x={246}>מסננים</Caption><Caption x={390}>מפת תגובה</Caption><Caption x={515}>סיכום מקומי</Caption><Caption x={655}>נוירונים</Caption><Caption x={830}>תשובות</Caption>
        <Tile values={pixels} side={SIZE} x={13} y={50} size={144} binary/>
        <rect x={13+Math.max(0,convX)*6} y={50+Math.max(0,convY)*6} width={Math.min(3,convX+3,SIZE-convX)*6} height={Math.min(3,convY+3,SIZE-convY)*6} fill="#d58a2e33" stroke="#d58a2e" strokeWidth="2"/>
        <Arrow x1={161} x2={186} y={122}/>
        {seq(8).map(n=><g key={n} transform={'translate('+(190+n%2*55)+','+(43+Math.floor(n/2)*52)+')'} onClick={()=>setFilter(n)} className="graph-click"><rect width="47" height="47" rx="4" fill={n===filter?'#f5dcae':'#eef5f2'} stroke={n===filter?'#d58a2e':'#cbdcda'}/>{col(i.weights[0],n).map((v,k)=><rect key={k} x={5+k%3*12} y={5+Math.floor(k/3)*12} width="11" height="11" fill={weightColor(v)} opacity={.1+.9*Math.abs(v)/magnitude(col(i.weights[0],n))}/>)}</g>)}
        <Arrow x1={300} x2={320} y={122}/><Tile values={map} side={12} x={326} y={58} size={128} selected={cell} onSelect={setCell}/>
        <Arrow x1={458} x2={472} y={122}/><Tile values={pool} side={6} x={478} y={76} size={80}/>
        <Arrow x1={565} x2={603} y={122}/><OutputConnections weights={i.weights[2]} indices={outputs} hiddenX={617} outputX={746} selected={hidden}/><Hidden values={h} x={617} selected={hidden} onSelect={setHidden}/>
        <Outputs scores={i.scores} labels={labels} x={746} indices={outputs}/>
        <text x="390" y="220" textAnchor="middle" fontSize="12" fill="#546f71">לחצו על תא כדי להזיז את החלון</text><text x="515" y="220" textAnchor="middle" fontSize="12" fill="#546f71">ממוצע של כל 4 תאים</text>
      </>}
      {arch==='transformer'&&<>
        <Caption x={90}>תמונה בחלקים</Caption><Caption x={270}>חלקים לפני קשב</Caption><Caption x={470}>אחרי איסוף ועיבוד</Caption><Caption x={650}>תשובות</Caption>
        <Tile values={pixels} side={SIZE} x={12} y={51} size={156} binary/>
        {seq(16).map(n=><g key={n} onClick={()=>setQuery(n)} className="graph-click"><rect x={12+n%4*39} y={51+Math.floor(n/4)*39} width="39" height="39" stroke={n===query?'#d58a2e':'#087d80'} strokeWidth={n===query?3:1} fill={n===query?'#d58a2e44':'transparent'}/><text x={16+n%4*39} y={64+Math.floor(n/4)*39} fontSize="9" fill="#d58a2e" fontWeight="bold">{n+1}</text></g>)}
        <Arrow x1={173} x2={210} y={120}/>
        {attention.map((v,n)=>{const p=tokenPoint(n,225),q=tokenPoint(query,423);return <line key={n} x1={p.x} y1={p.y} x2={q.x} y2={q.y} stroke="#087d80" strokeOpacity={.1+.85*v/magnitude(attention)} strokeWidth={.5+5*v/magnitude(attention)}><title>{'קשב מחלק '+(query+1)+' לחלק '+(n+1)+': '+(v*100).toFixed(1)+'%'}</title></line>})}
        {seq(16).map(n=>{const p=tokenPoint(n,225),q=tokenPoint(n,423);const embedding=row(i.layers[1],n);const processed=finalTokens?row(finalTokens,n):[];return <g key={n}><g className="graph-click" onClick={()=>setQuery(n)}><circle cx={p.x} cy={p.y} r="10" fill={shade(embedding.reduce((s,v)=>s+Math.abs(v),0)/embedding.length,1)} stroke={n===query?'#d58a2e':'#087d80'} strokeWidth={n===query?3:1}/><text x={p.x} y={p.y+3} textAnchor="middle" fontSize="9" fill="#173b40">{n+1}</text></g><circle cx={q.x} cy={q.y} r="10" fill={shade(processed.reduce((s,v)=>s+Math.abs(v),0)/Math.max(1,processed.length),1)} stroke={n===query?'#d58a2e':'#087d80'} strokeWidth={n===query?3:1}/><title>{'חלק '+(n+1)}</title></g>})}
        <Arrow x1={525} x2={558} y={120}/><Outputs scores={i.scores} labels={labels} x={565} indices={outputs}/>
        <text x="368" y="220" fontSize="12" textAnchor="middle" fill="#546f71">עובי הקו = כמה מידע נאסף מכל חלק</text>
        <text x="368" y="242" fontSize="12" textAnchor="middle" fill="#546f71">כל חלק עובר גם חישובים נוספים לפני התשובה</text>
      </>}
    </svg></div>
    {arch==='dense'&&<p className="graph-explain">כחול־ירוק: משקל חיובי. אדום: משקל שלילי. קו עבה: משקל גדול יותר בערכו המוחלט. צבע הנוירון מראה את המספר שהוא מוציא עכשיו. לחצו גם על פיקסל: תוכלו לראות איך פיקסל אחד מחובר לכל 24 הנוירונים. מימין רואים את החיבורים מהנוירונים לתשובות שהרשת עצמה מחשבת. החיבורים של הנוירון הנבחר מודגשים.</p>}
    {arch==='cnn'&&<p className="graph-explain">המסנן הנבחר מופעל שוב ושוב על חלונות בתמונה. התא שסימנתם במפה מכיל את התוצאה של החלון הכתום: <strong>{number(map[cell])}</strong>. בשלב הבא מקטינים את המפה באמצעות ממוצעים. זהו מבנה הרשת האמיתי; החצים בין הקבוצות מסמנים מעבר מידע. הקווים בין הנוירונים לתשובות הם משקלים אמיתיים.</p>}
    {arch==='transformer'&&<p className="graph-explain">חלק {query+1} מחלק את תשומת הלב שלו בין 16 החלקים. המשקל הגדול ביותר כרגע הוא לחלק {attention.indexOf(Math.max(...attention))+1}: <strong>{(Math.max(...attention)*100).toFixed(1)}%</strong>. ציירו משהו אחר וראו שהקווים משתנים גם בלי אימון. יש שני מנגנוני קשב שפועלים במקביל; אפשר לעבור ביניהם. צבע העיגול מראה את הגודל הממוצע של המספרים המייצגים את החלק. הקווים אינם הוכחה לסיבה שבגללה הרשת בחרה תשובה.</p>}
    <details className="graph-calculation"><summary>בואו נראה חישוב אחד במספרים</summary>
      {arch==='dense'&&<><p>בחרתם פיקסל אחד ונוירון אחד. הפיקסל כרגע שווה {pixels[pixel]}, והמשקל בחיבור ביניהם הוא {number(denseWeights[pixel])}. מכפילים אותם, ועושים כך גם לכל שאר הפיקסלים.</p><div className="graph-equation" dir="ltr">{pixels[pixel]} × ({number(denseWeights[pixel])}) = {number(pixels[pixel]*denseWeights[pixel])}</div><p>סכום כל 576 המכפלות הוא {number(denseSum)}. מוסיפים מספר קבוע ({number(denseBias)}); אם התוצאה שלילית מחזירים אפס.</p><div className="graph-equation" dir="ltr">{number(denseSum)} + ({number(denseBias)}) → {number(h[hidden])}</div><p className="muted small">המספר שמתקבל הוא בדיוק הערך של הנוירון הנבחר. זו הפעולה שנקראת ReLU: מחזירים את המספר אם הוא חיובי, ואפס אם הוא שלילי.</p></>}
      {arch==='cnn'&&<><p>בחלון הכתום יש תשעה פיקסלים. לכל אחד יש משקל במסנן הנבחר. שחור הוא 1, לבן הוא 0. מכפילים כל מספר במשקלו ומחברים את כל המכפלות.</p><div className="graph-math-grids" dir="ltr">{[{title:'הפיקסלים',values:convPatch},{title:'המשקלים',values:convWeights},{title:'תוצאות הכפל',values:convPatch.map((v,n)=>v*convWeights[n])}].map((g,n)=><div key={n}><h3 dir="rtl">{g.title}</h3><div className="math-3x3">{g.values.map((v,j)=><span key={j}>{number(v)}</span>)}</div></div>)}</div><div className="graph-equation" dir="ltr">{number(convSum)} + ({number(convBias)}) → {number(map[cell])}</div><p>מוסיפים את המספר הקבוע של המסנן, ומאפסים תוצאה שלילית. זה בדיוק הערך בתא הנבחר במפת התגובה. מזיזים את החלון ומשתמשים שוב באותם המשקלים.</p></>}
      {arch==='transformer'&&valueMatrix&&<><p>לכל חלק בתמונה יש רשימה של מספרים שמייצגים אותו. מנגנון הקשב מחלק 100% בין 16 החלקים. כך הוא יודע כמה לקחת מכל אחד. נתבונן רק במספר הראשון שמועבר מכל חלק.</p><div className="attention-sample" dir="ltr">{seq(16).sort((a,b)=>attention[b]-attention[a]).slice(0,3).map(n=><div key={n}><span dir="rtl">חלק {n+1}</span><span>{(attention[n]*100).toFixed(1)}% × ({number(valueMatrix.values[n*valueMatrix.cols])}) = {number(attention[n]*valueMatrix.values[n*valueMatrix.cols])}</span></div>)}</div><p>מחברים את המכפלות האלה ואת 13 המכפלות הנותרות. המספר הראשון שנאסף הוא <strong>{number(mixedValue)}</strong>. אותו רעיון מופעל על יתר המספרים.</p><p className="muted small">זהו ממוצע משוקלל. החלקים שהרשת נותנת להם אחוז גדול יותר משפיעים יותר על המספר החדש. דרך חישוב האחוזים נמצאת בהעמקה.</p></>}
    </details>
    {labels.length>6&&<p className="muted small">בתרשים מוצגות שש התשובות בעלות הציון הגבוה ביותר. כל התשובות מופיעות ברשימת החיזוי לצד הציור.</p>}
  </section>;
}

import { useEffect, useRef, useState } from 'react';
import type { PointerEvent as ReactPointerEvent } from 'react';
import { Network, SIZE, random, correct, parameterCount } from './network';
import type { Architecture, Example, Inspection, MatrixView } from './network';
import { TASKS, taskById, dataset, blank, targetName } from './data';
import type { Task, TaskId } from './data';
import NetworkGraph from './NetworkGraph';

const INTRO: Record<Architecture, string> = {
  dense: 'כל ריבוע בציור הוא מספר: שחור הוא 1 ולבן הוא 0. הרשת מחברת את המספרים בדרכים שונות כדי לנחש מה ציירנו.',
  cnn: 'כדי לזהות ציור, לא תמיד צריך להסתכל על כולו בבת אחת. הרשת לומדת לחפש דפוסים קטנים, למשל קווים ופינות, בכל מקום בתמונה.',
  transformer: 'לפעמים צריך להבין מה הקשר בין שני חלקים רחוקים בתמונה. הרשת לומדת להחליט כמה מידע כדאי לקחת מכל חלק אחר.',
};
const TIPS: Record<Architecture, string> = {
  dense: 'ציירו משהו ואז בחרו נוירון בתרשים. התחילו אימון וראו איך החיבורים משתנים. נסו להזיז את הצורה.',
  cnn: 'בחרו אחד המסננים ולחצו על תא במפת התגובה. עקבו אחר הריבוע הכתום בתמונה. עכשיו הזיזו או הוסיפו קו בציור.',
  transformer: 'בחרו חלק בתמונה וראו לאילו חלקים הוא מחובר בחוזקה. שנו את הציור בלי לאמן את הרשת: האם הקשרים השתנו?',
};
const ARCH: Record<Architecture, { title: string; subtitle: string; idea: string; flow: string[]; experiment: string; formula: string }> = {
  dense: { title: 'Dense', subtitle: 'כל קלט מחובר לכל נוירון', idea: 'התמונה נפרשת לווקטור של 576 פיקסלים. לכל נוירון בשכבה הנסתרת יש משקל נפרד לכל פיקסל. אין כאן הנחה מפורשת על שכנות או על הזזת צורה.', flow: ['24×24 pixels', 'Flatten: 576', 'Dense: 24 + ReLU', 'Dense: logits'], experiment: 'בחרו נוירון נסתר וצפו במפת 576 המשקלים שלו. ציירו צורה במרכז ואז הזיזו אותה. האם אותה הפעלה מתקבלת?', formula: 'h = ReLU(xW + b)' },
  cnn: { title: 'Convolution', subtitle: 'לזהות תבנית בכל מקום', idea: 'שמונה פילטרים נלמדים בגודל 3×3 מחליקים על התמונה בצעד של 2. אותם תשעה משקלים משמשים בכל מיקום. מפות התכונות עוברות pooling ואז שכבות Dense מסווגות.', flow: ['24×24 pixels', '8 × 3×3 kernels', '12×12×8 maps', '6×6×8 pool', 'Dense: 24 → logits'], experiment: 'בחרו פילטר וצפו במפה שלו. הזיזו קו על הקנבס: האם התגובה של הפילטר עוברת יחד איתו? שימו לב שהסיווג הסופי אינו בהכרח בלתי תלוי במיקום.', formula: 'map[y,x,k] = ReLU(Σ patch · kernel[k] + b[k])' },
  transformer: { title: 'Transformer', subtitle: 'קשרים שמשתנים עם התוכן', idea: 'התמונה מחולקת ל־16 טוקנים של 6×6 פיקסלים. לכל טוקן ייצוג של 16 מספרים ומידע מיקום נלמד. שני ראשים מחשבים Q, K, V ו־Attention; אחריהם residual, נרמול ו־Feed-forward לכל טוקן. לבסוף מסווגים את כל הייצוגים.', flow: ['16 × 6×6 patches', 'Embedding + position', '2-head self-attention', 'Residual + norm', 'FFN + residual + norm', 'Flatten → logits'], experiment: 'עברו למשימת זהים/שונים, לחצו על טלאי ובחרו ראש. שנו את הציור והסתכלו על שורת ה־Attention. אלו משקלי ערבוב אמיתיים המחושבים מחדש, לא הוכחה סיבתית להחלטת המודל.', formula: 'Attention(Q,K,V) = softmax(QKᵀ / √8) V' },
};

type Point = { epoch: number; trainLoss: number; testLoss: number; accuracy: number };
type Session = {
  key: string; arch: Architecture; task: Task; count: number; model: Network;
  train: Example[]; test: Example[]; probe: number[]; expected: number[] | null;
  cursor: number; steps: number; epoch: number; sum: number; history: Point[];
  remaining: number; ms: number; last: Example | null; lastBefore: number; lastAfter: number;
  rng: () => number;
};
type View = {
  key: string; arch: Architecture; task: Task; pixels: number[]; expected: number[] | null;
  inspection: Inspection; trainCount: number; testCount: number; steps: number; epoch: number; remaining: number; ms: number;
  history: Point[]; previews: Example[]; trainPreviews: Example[]; last: Example | null; lastBefore: number; lastAfter: number; gradientNorm: number;
  comparison: { arch: Architecture; epoch: number; accuracy: number | null; parameters: number }[];
};
function keyFor(arch: Architecture, task: TaskId, count: number) { return [arch, task, count].join(':'); }
function create(arch: Architecture, taskId: TaskId, count: number): Session {
  const task = taskById(taskId), data = dataset(task, count);
  return { key: keyFor(arch, taskId, count), arch, task, count, model: new Network(arch, task.labels.length, task.objective),
    train: data.train, test: data.test, probe: data.test[0]?.pixels.slice() ?? blank(), expected: data.test[0]?.target ?? null,
    cursor: 0, steps: 0, epoch: 0, sum: 0, history: [], remaining: 0, ms: 0, last: null, lastBefore: 0, lastAfter: 0, rng: random(962) };
}
function evaluate(s: Session) {
  let hits = 0, loss = 0;
  for (const e of s.test) {
    const result = s.model.evaluate(e);
    hits += Number(correct(result.scores, e.target, s.task.objective));
    loss += result.loss;
  }
  return { accuracy: hits / Math.max(1, s.test.length), testLoss: loss / Math.max(1, s.test.length) };
}
function advance(s: Session, rate: number) {
  const e = s.train[s.cursor];
  if (!e) return;
  const loss = s.model.train(e, rate);
  s.last = e; s.lastBefore = loss;
  s.sum += loss; s.steps++; s.cursor++;
  if (s.cursor === s.train.length) {
    s.epoch++;
    s.history.push({ epoch: s.epoch, trainLoss: s.sum / s.train.length, ...evaluate(s) });
    s.history = s.history.slice(-100);
    s.cursor = 0; s.sum = 0;
    for (let i = s.train.length - 1; i > 0; i--) { const j = Math.floor(s.rng() * (i + 1)); [s.train[i], s.train[j]] = [s.train[j], s.train[i]]; }
  }
}
function advanceTimed(s: Session, rate: number) {
  const start = performance.now();
  advance(s, rate);
  if (s.last) s.lastAfter = s.model.loss(s.last);
  s.ms += performance.now() - start;
}
function snapshot(s: Session, all: Map<string, Session>): View {
  let norm = 0;
  for (const p of s.model.parameters.values()) for (const g of p.g) norm += g * g;
  return { key: s.key, arch: s.arch, task: s.task, pixels: s.probe.slice(), expected: s.expected?.slice() ?? null,
    inspection: s.model.inspect(s.probe), trainCount: s.train.length, testCount: s.test.length, steps: s.steps, epoch: s.epoch,
    remaining: s.remaining, ms: s.ms, history: s.history.slice(), previews: s.test.slice(), trainPreviews: s.train.slice(), last: s.last,
    lastBefore: s.lastBefore, lastAfter: s.lastAfter, gradientNorm: Math.sqrt(norm),
    comparison: (Object.keys(ARCH) as Architecture[]).map(arch => {
      const other = all.get(keyFor(arch, s.task.id, s.count));
      return { arch, epoch: other?.epoch ?? 0, accuracy: other?.history.at(-1)?.accuracy ?? null,
        parameters: other?.model.parameterCount() ?? parameterCount(arch, s.task.labels.length) };
    }) };
}
function heatColor(value: number, max: number, signed: boolean) {
  const a = Math.min(1, Math.abs(value) / Math.max(max, 1e-9));
  return signed && value < 0 ? 'rgba(220,83,71,' + (0.07 + 0.93 * a) + ')' : 'rgba(12,116,123,' + (0.07 + 0.93 * a) + ')';
}
function Heat({ values, rows, cols, name, signed = false, onSelect, selected = -1, fixedMax }: {
  values: number[]; rows: number; cols: number; name: string; signed?: boolean; onSelect?: (i: number) => void; selected?: number; fixedMax?: number;
}) {
  const max = fixedMax ?? values.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-9);
  return <svg className="heat" role={onSelect ? 'group' : 'img'} aria-label={name} viewBox={'0 0 ' + cols + ' ' + rows} direction="ltr">
    <title>{name}</title>
    {values.map((v, i) => <rect key={i} x={i % cols + 0.035} y={Math.floor(i / cols) + 0.035} width=".93" height=".93"
      rx=".06" fill={heatColor(v, max, signed)} stroke={i === selected ? '#d78121' : 'none'} strokeWidth=".12"
      onClick={onSelect ? () => onSelect(i) : undefined}>
      <title>{'[' + Math.floor(i / cols) + ',' + i % cols + '] = ' + v.toFixed(5)}</title>
    </rect>)}
  </svg>;
}
function Mini({ pixels }: { pixels: number[] }) {
  return <svg className="mini" viewBox={'0 0 ' + SIZE + ' ' + SIZE} aria-hidden="true">
    <rect width={SIZE} height={SIZE} fill="#fff" />
    {pixels.map((v, i) => v > 0 ? <rect key={i} x={i % SIZE} y={Math.floor(i / SIZE)} width="1" height="1" fill="#17373b" opacity={v} /> : null)}
  </svg>;
}
function Drawing({ pixels, onPaint }: { pixels: number[]; onPaint: (indices: number[], erase: boolean) => void }) {
  const last = useRef<number | null>(null);
  const [erase, setErase] = useState(false), [brush, setBrush] = useState(1);
  function paint(e: ReactPointerEvent<SVGSVGElement>, start: boolean) {
    if (!start && last.current === null) return;
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.min(SIZE - 1, Math.max(0, Math.floor((e.clientX - r.left) / r.width * SIZE)));
    const y = Math.min(SIZE - 1, Math.max(0, Math.floor((e.clientY - r.top) / r.height * SIZE)));
    if (start) { e.currentTarget.setPointerCapture(e.pointerId); last.current = y * SIZE + x; }
    const prev = last.current ?? y * SIZE + x, px = prev % SIZE, py = Math.floor(prev / SIZE);
    const n = Math.max(1, Math.abs(x - px), Math.abs(y - py)), cells = new Set<number>();
    for (let t = 0; t <= n; t++) {
      const xx = Math.round(px + (x - px) * t / n), yy = Math.round(py + (y - py) * t / n);
      for (let dy = 0; dy < brush; dy++) for (let dx = 0; dx < brush; dx++) if (xx + dx < SIZE && yy + dy < SIZE) cells.add((yy + dy) * SIZE + xx + dx);
    }
    last.current = y * SIZE + x; onPaint(Array.from(cells), erase);
  }
  return <div>
    <div className="draw-tools"><button className={!erase ? 'chosen' : ''} onClick={() => setErase(false)}>עט</button><button className={erase ? 'chosen' : ''} onClick={() => setErase(true)}>מחק</button>
      <label>עובי <select value={brush} onChange={e => setBrush(Number(e.target.value))}><option value={1}>1</option><option value={2}>2</option><option value={3}>3</option></select></label></div>
    <svg className="draw" role="img" aria-label="קנבס לציור של 24 על 24 פיקסלים" viewBox={'0 0 ' + SIZE + ' ' + SIZE}
      onPointerDown={e => paint(e, true)} onPointerMove={e => paint(e, false)}
      onPointerUp={() => { last.current = null; }} onPointerCancel={() => { last.current = null; }} onLostPointerCapture={() => { last.current = null; }}>
      {pixels.map((v, i) => <rect key={i} x={i % SIZE} y={Math.floor(i / SIZE)} width="1" height="1" fill={v > 0 ? '#17373b' : '#fff'} stroke="#dce5e4" strokeWidth=".025" />)}
    </svg>
    <p className="muted small">כל ריבוע הוא פיקסל אמיתי בקלט. אפשר לצייר עם העכבר או האצבע.</p>
  </div>;
}
type NeuronState = { w1: number; w2: number; bias: number; steps: number };
function learnNeuron(n: NeuronState, x1: number, x2: number, target: number): NeuronState {
  const y = 1 / (1 + Math.exp(-(x1 * n.w1 + x2 * n.w2 + n.bias)));
  const delta = 2 * (y - target) * y * (1 - y);
  return { w1: n.w1 - 0.5 * delta * x1, w2: n.w2 - 0.5 * delta * x2, bias: n.bias - 0.5 * delta, steps: n.steps + 1 };
}
function NeuronLesson({ onStart }: { onStart: () => void }) {
  const [x1, setX1] = useState(1), [x2, setX2] = useState(0.5), [target, setTarget] = useState(1);
  const [neuron, setNeuron] = useState({ w1: 0.4, w2: -0.7, bias: 0.1, steps: 0 });
  const [running, setRunning] = useState(false);
  const { w1, w2, bias, steps } = neuron;
  const setW1 = (v: number) => setNeuron(n => ({ ...n, w1: v }));
  const setW2 = (v: number) => setNeuron(n => ({ ...n, w2: v }));
  const setBias = (v: number) => setNeuron(n => ({ ...n, bias: v }));
  const range = Math.max(3, Math.ceil(Math.max(Math.abs(w1), Math.abs(w2), Math.abs(bias))));
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => {
      setNeuron(n => learnNeuron(n, x1, x2, target));
    }, 80);
    return () => window.clearInterval(timer);
  }, [running, x1, x2, target]);
  const z = x1 * w1 + x2 * w2 + bias, y = 1 / (1 + Math.exp(-z)), loss = (y - target) ** 2;
  const dz = 2 * (y - target) * y * (1 - y);
  const fields = [
    { name: 'קלט ראשון (x₁)', value: x1, set: setX1, min: 0, max: 1 }, { name: 'קלט שני (x₂)', value: x2, set: setX2, min: 0, max: 1 },
    { name: 'משקל ראשון (w₁)', value: w1, set: setW1, min: -range, max: range }, { name: 'משקל שני (w₂)', value: w2, set: setW2, min: -range, max: range }, { name: 'תוספת קבועה (b)', value: bias, set: setBias, min: -range, max: range },
  ];
  return <div className="lesson-page">
    <section className="hero"><div><span className="eyebrow">01 / יסודות</span><h1>איך מספרים הופכים ללמידה?</h1><p>איך מחשב לומד לזהות ציור, בלי שמישהו כותב לו כללים לזיהוי? מתחילים בתא חישוב קטן: הוא מקבל מספרים, מחבר ומכפיל אותם ומחזיר תשובה. המספרים שהוא משתמש בהם משתנים כשהוא לומד.</p></div><div className="hero-index" aria-hidden="true">01<span>→</span>∞</div></section>
    <section className="panel"><h2>בנו תשובה משני מספרים</h2><p>שנו את הקלטים והמשקלים. משקל חיובי מחזק את השפעת הקלט, ומשקל שלילי פועל בכיוון ההפוך. הנוירון מכפיל כל קלט במשקלו, מחבר את התוצאות ומוסיף מספר קבוע. אחר כך הוא ממיר את הסכום לתשובה בין 0 ל־1.</p><div className="foundation-grid"><div className="sliders">
      {fields.map(f => <label key={f.name}><span dir="ltr">{f.name} = {f.value.toFixed(2)}</span><input type="range" min={f.min} max={f.max} step=".01" value={f.value} onChange={e => f.set(Number(e.target.value))} /></label>)}
      <label>התשובה הנכונה <select value={target} onChange={e => setTarget(Number(e.target.value))}><option value={0}>0</option><option value={1}>1</option></select></label>
    </div><div className="neuron-result" dir="ltr"><svg viewBox="0 0 350 160" role="img" aria-label="שני קלטים עם משקלים מחוברים לנוירון ופלט">
      <path d="M55 35 L175 80 M55 125 L175 80 M175 80 L300 80" fill="none" stroke="#488e8e" strokeWidth="2"/>
      <circle cx="40" cy="35" r="22" fill="#d9efec"/><circle cx="40" cy="125" r="22" fill="#d9efec"/><circle cx="175" cy="80" r="36" fill="#157b7c"/><circle cx="310" cy="80" r="28" fill="#f4c77c"/>
      <g textAnchor="middle" dominantBaseline="middle" fontSize="13" fill="#17373b"><text x="40" y="35">{x1.toFixed(2)}</text><text x="40" y="125">{x2.toFixed(2)}</text><text x="92" y="45">{w1.toFixed(2)}</text><text x="92" y="115">{w2.toFixed(2)}</text><text x="175" y="80" fill="white">0–1</text><text x="310" y="80">{y.toFixed(2)}</text></g>
    </svg><div className="plain-calc" dir="rtl"><p>הכפלה וחיבור:</p><code dir="ltr">{x1.toFixed(2)} × {w1.toFixed(2)} + {x2.toFixed(2)} × {w2.toFixed(2)} + ({bias.toFixed(2)}) = {z.toFixed(3)}</code><p>תשובת הנוירון: <strong>{y.toFixed(3)}</strong> · התשובה הרצויה: {target}</p><p>מדד הטעות: <strong>{loss.toFixed(4)}</strong> (קטן יותר = טוב יותר)</p></div><details dir="rtl"><summary>איך מחושבת הטעות ואיך משתנים המשקלים?</summary><div dir="ltr"><code>ŷ = 1 / (1 + exp(−z)) = {y.toFixed(4)}</code><p>Loss = ({y.toFixed(3)} − {target})² = {loss.toFixed(5)}</p><p>∂L/∂w₁ = {(dz * x1).toFixed(5)} · ∂L/∂w₂ = {(dz * x2).toFixed(5)}</p></div><p>נגזרת (גרדיאנט) היא מדד לכמה שינוי קטן במשקל ישפיע על הטעות. לא צריך לדעת חשבון דיפרנציאלי כדי להתנסות.</p></details>
    </div></div><div className="draw-tools"><button className={running?'stop':'primary'} onClick={()=>setRunning(v=>!v)}>{running?'עצור אימון':'התחל אימון רציף'}</button><button disabled={running} onClick={()=>setNeuron(n=>learnNeuron(n,x1,x2,target))}>למד פעם אחת</button><span role="status">{steps} צעדי למידה</span></div><p className="muted">בלחיצה, המחשב בודק באיזה כיוון לשנות כל משקל כדי להקטין את הטעות, ומשנה אותו מעט. לחצו שוב ושוב ועקבו אחרי התשובה. הקלטים עצמם נשארים בדיוק כפי שהיו.</p></section>
    <section className="concept-grid">{[{ n:'1', title:'מנסים לנחש', text:'המספרים עוברים דרך תאי החישוב. בהתחלה הרשת מנחשת לפי משקלים שנבחרו באקראי.' }, { n:'2',title:'בודקים את הטעות',text:'משווים את הניחוש לתשובה הנכונה. אפשר לתת לטעות ציון: ככל שהוא קטן, הניחוש טוב יותר.' }, { n:'3',title:'מגלים מה לשנות',text:'המחשב מחשב אילו שינויים במשקלים עשויים לשפר את הניחוש. השיטה נקראת Backpropagation.' }, { n:'4',title:'מנסים שוב',text:'משנים מעט את המשקלים ועוברים לדוגמה הבאה. אחרי הרבה דוגמאות, הרשת עשויה לזהות גם ציורים שלא ראתה.' }].map(c => <article className="panel" key={c.n}><span className="eyebrow">{c.n}</span><h3>{c.title}</h3><p>{c.text}</p></article>)}</section>
    <button className="primary next" onClick={onStart}>המשך לרשת Dense ←</button>
  </div>;
}
function vectorChannel(m: MatrixView, col: number) { return Array.from({ length: m.rows }, (_, i) => m.values[i * m.cols + col]); }
function NumberRow({ values }: { values: number[] }) { return <div className="numbers" dir="ltr">{values.map((v, i) => <span key={i}>{v.toFixed(3)}</span>)}</div>; }

function Inspector({ view }: { view: View }) {
  const [channel, setChannel] = useState(0), [query, setQuery] = useState(0), [head, setHead] = useState(0), [layerIndex, setLayerIndex] = useState(0), [cell, setCell] = useState(65), [keyToken, setKeyToken] = useState(1);
  const [weightIndex, setWeightIndex] = useState(0);
  const i = view.inspection, selected = i.layers[layerIndex] ?? i.layers[0];
  const weights = vectorChannel(i.weights[0], channel);
  const bias = i.biases[0]?.values[channel] ?? 0;
  const patch = view.arch === 'cnn' ? Array.from({length:9},(_,n)=>{const y=Math.floor(cell/12)*2+Math.floor(n/3)-1,x=cell%12*2+n%3-1;return x>=0&&x<SIZE&&y>=0&&y<SIZE?view.pixels[y*SIZE+x]:0;}) : [];
  const denseZ = view.arch === 'dense' ? weights.reduce((sum,w,n)=>sum+w*view.pixels[n],bias) : 0;
  const convZ = view.arch === 'cnn' ? weights.reduce((sum,w,n)=>sum+w*patch[n],bias) : 0;
  const q = i.layers.find(l=>l.name==='Q'+(head+1));
  const k = i.layers.find(l=>l.name==='K'+(head+1));
  const dot = q&&k ? q.values.slice(query*q.cols,(query+1)*q.cols).reduce((sum,v,n)=>sum+v*k.values[keyToken*k.cols+n],0) : 0;
  const selectedWeight = i.weights[weightIndex] ?? i.weights[0];
  return <section className="panel inspector"><div className="section-head"><div><span className="eyebrow">03 / בתוך הרשת</span><h2>מה הרשת מחשבת?</h2></div><span className="tag">{i.parameters.toLocaleString()} פרמטרים נלמדים</span></div>
    <div className="pipeline" dir="ltr">{ARCH[view.arch].flow.map((s, index) => <div key={s}><span>{index + 1}</span>{s}</div>)}</div>
    <p>{ARCH[view.arch].idea}</p><code className="formula" dir="ltr">{ARCH[view.arch].formula}</code>
    {view.arch === 'dense' && <><label>נוירון נסתר <select value={channel} onChange={e => setChannel(Number(e.target.value))}>{Array.from({length:24}, (_, n) => <option key={n} value={n}>{n + 1}</option>)}</select></label>
      <div className="visual-grid"><div><h3>משקלים של הנוירון</h3><Heat values={vectorChannel(i.weights[0], channel)} rows={SIZE} cols={SIZE} signed name="מפת משקלים" /><p className="muted">ירוק חיובי, אדום שלילי. עובי הצבע הוא גודל יחסי.</p></div><div><h3>הפעלת 24 נוירונים</h3><Heat values={i.layers[1].values} rows={4} cols={6} selected={channel} name="הפעלות" onSelect={setChannel}/><p>הפעלת הנוירון הנבחר: <strong dir="ltr">{i.layers[1].values[channel].toFixed(4)}</strong></p><p dir="ltr">Σ(xᵢwᵢ) + b = {(denseZ-bias).toFixed(4)} + {bias.toFixed(4)} = {denseZ.toFixed(4)}</p><p dir="ltr">ReLU(z) = {Math.max(0,denseZ).toFixed(4)}</p></div></div></>}
    {view.arch === 'cnn' && <><label>פילטר <select value={channel} onChange={e => setChannel(Number(e.target.value))}>{Array.from({length:8}, (_, n) => <option key={n} value={n}>{n + 1}</option>)}</select></label>
      <div className="visual-grid three"><div><h3>Kernel · 3×3</h3><Heat values={vectorChannel(i.weights[0], channel)} rows={3} cols={3} signed name="משקלי הפילטר" /><NumberRow values={vectorChannel(i.weights[0], channel)}/></div><div><h3>Feature map · 12×12</h3><Heat values={vectorChannel(i.layers[0], channel)} rows={12} cols={12} name="מפת הפעלה" selected={cell} onSelect={setCell} /></div><div><h3>Pooling · 6×6</h3><Heat values={vectorChannel(i.layers[1], channel)} rows={6} cols={6} name="מפת איגום" /></div></div><div className="calc-detail"><h3>לחצו על תא במפת התכונות: איך חושב הערך הזה?</h3><label>שורה <select value={Math.floor(cell/12)} onChange={e=>setCell(Number(e.target.value)*12+cell%12)}>{Array.from({length:12},(_,n)=><option key={n} value={n}>{n}</option>)}</select> עמודה <select value={cell%12} onChange={e=>setCell(Math.floor(cell/12)*12+Number(e.target.value))}>{Array.from({length:12},(_,n)=><option key={n} value={n}>{n}</option>)}</select></label><div className="visual-grid three"><div><h3>Input patch</h3><Heat values={patch} rows={3} cols={3} name="חלון הקלט" fixedMax={1}/></div><div><h3>Products</h3><Heat values={patch.map((p,n)=>p*weights[n])} rows={3} cols={3} name="מכפלות פיקסל ומשקל" signed/></div><div><h3>Sum + ReLU</h3><p dir="ltr">Σ = {(convZ-bias).toFixed(4)}</p><p dir="ltr">bias = {bias.toFixed(4)}</p><p dir="ltr">ReLU({convZ.toFixed(4)}) = {Math.max(0,convZ).toFixed(4)}</p></div></div></div><p className="muted">ה־Kernel הוא 9 משקלים נלמדים ועוד bias. בכל חלון מחשבים מכפלות וסכום עם אותם משקלים. מפת התגובה נמדדת על הציור הנוכחי.</p></>}
    {view.arch === 'transformer' && <><div className="draw-tools"><label>ראש Attention <select value={head} onChange={e => setHead(Number(e.target.value))}><option value={0}>1</option><option value={1}>2</option></select></label><label>טלאי שואל <select value={query} onChange={e => setQuery(Number(e.target.value))}>{Array.from({length:16},(_, n) => <option key={n} value={n}>{n + 1}</option>)}</select></label></div>
      <div className="visual-grid three"><div><h3>הקלט מחולק ל־16</h3><div className="patch-overlay"><Mini pixels={view.pixels}/><div className="patch-grid" dir="ltr">{Array.from({length:16},(_,n)=><button key={n} className={query===n?'active':''} onClick={()=>setQuery(n)} aria-label={'טלאי '+(n+1)}>{n+1}</button>)}</div></div></div>
      <div><h3>כל הקשרים · 16×16</h3><Heat values={i.attention[head].values} rows={16} cols={16} name="מטריצת Attention; שורה היא query, עמודה היא key" onSelect={n=>setQuery(Math.floor(n/16))}/><p className="small muted">שורה = טלאי שואל, עמודה = טלאי יעד.</p></div>
      <div><h3>לאן טלאי {query+1} מתייחס?</h3><Heat values={i.attention[head].values.slice(query*16,query*16+16)} rows={4} cols={4} selected={keyToken} onSelect={setKeyToken} name="משקלי הקשב של הטלאי הנבחר" /><p className="small muted">סכום המשקלים בשורה הוא 1.</p></div></div>
      {['Q','K','V'].map(part=>{const m=i.layers.find(l=>l.name===part+(head+1))!;return <div key={part} className="qkv"><strong dir="ltr">{part} · token {query+1}</strong><NumberRow values={m.values.slice(query*m.cols,(query+1)*m.cols)}/></div>})}
      <div className="calc-detail"><label>טלאי מפתח <select value={keyToken} onChange={e=>setKeyToken(Number(e.target.value))}>{Array.from({length:16},(_,n)=><option key={n} value={n}>{n+1}</option>)}</select></label><NumberRow values={k?.values.slice(keyToken*k.cols,(keyToken+1)*k.cols)??[]}/><p dir="ltr">Q · K = {dot.toFixed(4)}; scaled = {(dot/Math.sqrt(8)).toFixed(4)}</p><p dir="ltr">softmax score = {i.attention[head].values[query*16+keyToken].toFixed(5)}</p><p className="muted">ה־softmax מנרמל את ציוני כל 16 המפתחות בשורה; לאחר מכן מחשבים ממוצע משוקלל של וקטורי V.</p></div><p className="muted">Q הוא וקטור השאילתה, K מייצג את המפתח, V את המידע שנאסף. משקלי Q/K/V נלמדים; מטריצת Attention מחושבת מהקלט בכל הרצה.</p></>}
    <details><summary>חקר שכבות וערכים מספריים</summary><label>שכבה <select value={layerIndex} onChange={e=>setLayerIndex(Number(e.target.value))}>{i.layers.map((l,n)=><option key={n} value={n}>{l.name} ({l.rows}×{l.cols})</option>)}</select></label><p dir="ltr">{selected.name} · {selected.rows} × {selected.cols}</p><NumberRow values={selected.values.slice(0,48)}/>{selected.values.length>48&&<p className="muted">מוצגים 48 הערכים הראשונים מתוך {selected.values.length}.</p>}<label>מטריצת פרמטרים <select value={weightIndex} onChange={e=>setWeightIndex(Number(e.target.value))}>{i.weights.map((w,n)=><option key={n} value={n}>{w.name} ({w.rows}×{w.cols})</option>)}</select></label><NumberRow values={selectedWeight.values.slice(0,48)}/><p className="muted">מוצגים עד 48 משקלים מתוך {selectedWeight.values.length}.</p></details>
    <p className="experiment"><strong>נסו בעצמכם:</strong> {ARCH[view.arch].experiment}</p>
  </section>;
}
function History({ points }: { points: Point[] }) {
  if (!points.length) return <p className="muted">אחרי סיבוב אימון אחד יופיע גרף הטעויות ונדע כמה ציורים חדשים הרשת זיהתה.</p>;
  const max = Math.max(0.01, ...points.flatMap(p => [p.trainLoss, p.testLoss]));
  const path = (key: 'trainLoss' | 'testLoss') => points.map((p, n) => (n === 0 ? 'M' : 'L') + (20 + n / Math.max(1, points.length - 1) * 320) + ' ' + (120 - p[key] / max * 105)).join(' ');
  return <div><svg className="loss-plot" viewBox="0 0 360 145" role="img" aria-label="גרף Loss באימון ובבדיקה">
    <path d="M20 10 V120 H340" fill="none" stroke="#9eb4b4"/><path d={path('trainLoss')} fill="none" stroke="#087d80" strokeWidth="2.5"/><path d={path('testLoss')} fill="none" stroke="#c36c35" strokeWidth="2.5"/>
    {points.length===1&&<><circle cx="20" cy={120-points[0].trainLoss/max*105} r="3" fill="#087d80"/><circle cx="20" cy={120-points[0].testLoss/max*105} r="3" fill="#c36c35"/></>}
    <text x="23" y="9" fontSize="9" fill="#526568">{max.toFixed(2)}</text><text x="10" y="133" fontSize="9">0</text><text x="320" y="137" fontSize="10">{points.at(-1)?.epoch}</text>
  </svg><div className="legend"><span>● אימון</span><span>● בדיקה</span></div></div>;
}

export default function Studio() {
  const [page, setPage] = useState<'intro' | Architecture>('intro');
  const [taskId, setTaskId] = useState<TaskId>('shapes'), [count, setCount] = useState(30), [rate, setRate] = useState(0.003);
  const [view, setView] = useState<View | null>(null), [running, setRunning] = useState(false), [target, setTarget] = useState<number[]>([]), [notice, setNotice] = useState('');
  const sessions = useRef(new Map<string, Session>()), active = useRef<Session | null>(null);
  const [gallerySplit,setGallerySplit]=useState<'train'|'test'>('test'),[galleryPage,setGalleryPage]=useState(0);
  function publish(s: Session) { setView(snapshot(s, sessions.current)); }
  function open(arch: Architecture, nextTask = taskId, nextCount = count, reset = false) {
    setRunning(false); setPage(arch); setTaskId(nextTask); setCount(nextCount); setNotice(''); setGalleryPage(0);
    const key = keyFor(arch, nextTask, nextCount);
    const s = !reset && sessions.current.get(key) || create(arch, nextTask, nextCount);
    if (active.current) active.current.remaining = 0;
    s.remaining = 0; sessions.current.set(key, s); active.current = s;
    setTarget(new Array(s.task.labels.length).fill(0)); publish(s);
  }
  function intro() { if (active.current) active.current.remaining=0; setRunning(false); setPage('intro'); }
  function chooseProbe(pixels: number[], expected: number[] | null) {
    const s = active.current; if (!s) return;
    s.probe=pixels.slice(); s.expected=expected?.slice()??null; setTarget(expected?.slice()??new Array(s.task.labels.length).fill(0)); publish(s);
  }
  function paint(indices: number[], erase: boolean) {
    const s=active.current; if(!s)return;
    indices.forEach(i=>{s.probe[i]=erase?0:1;}); s.expected=null; publish(s);
  }
  function addExample(split: 'train' | 'test') {
    const s=active.current; if(!s||running)return;
    if(s.task.objective==='single'&&target.filter(Boolean).length!==1){setNotice('בחרו תווית אחת לפני שמירת הדוגמה.');return;}
    if([...s.train,...s.test].some(e=>e.pixels.every((v,i)=>v===s.probe[i]))){setNotice('ציור זה כבר נמצא באחד המאגרים. אין להכניס אותו פעמיים.');return;}
    s[split].push({pixels:s.probe.slice(),target:target.slice()}); s.expected=target.slice();
    // Evaluation points from the old split no longer describe the same benchmark.
    if(split==='test')s.history=[];
    setNotice(split==='train'?'הציור נוסף לאימון.':'הציור נשמר לבדיקה בלבד.');publish(s);
  }
  function start(epochs = Infinity) {
    const s=active.current;if(!s||!s.train.length)return;
    s.remaining=Number.isFinite(epochs)?epochs*s.train.length:Infinity;setRunning(true);publish(s);
  }
  function step() {
    const s=active.current;if(!s||running)return;
    advanceTimed(s,rate);publish(s);
  }
  function stop() {const s=active.current;if(s){s.remaining=0;publish(s);}setRunning(false);}
  useEffect(()=>{
    if(!running)return;
    const timer=window.setInterval(()=>{
      const s=active.current;if(!s)return;
      if(s.remaining<=0){setRunning(false);return;}
      const t=performance.now();let n=0;
      do {advance(s,rate);if(Number.isFinite(s.remaining))s.remaining--;n++;} while(s.remaining>0&&n<24&&performance.now()-t<14);
      if(s.last)s.lastAfter=s.model.loss(s.last);
      s.ms+=performance.now()-t;setView(snapshot(s,sessions.current));
      if(s.remaining<=0)setRunning(false);
    },35);
    return()=>window.clearInterval(timer);
  },[running,rate]);

  const lastPoint=view?.history.at(-1);
  const gallery=view ? (gallerySplit==='train'?view.trainPreviews:view.previews) : [];
  const pageCount=Math.max(1,Math.ceil(gallery.length/12));
  const shownPage=Math.min(galleryPage,pageCount-1);
  return <div className="studio" dir="rtl"><header className="studio-top"><div className="brand"><span className="brand-mark">∑</span><div><strong>מעבדת רשתות נוירונים</strong><small>Neural Network Studio</small></div></div><nav aria-label="מסלולי למידה"><button className={page==='intro'?'active':''} onClick={intro}>01 יסודות</button>{(Object.keys(ARCH) as Architecture[]).map((arch,n)=><button key={arch} className={page===arch?'active':''} onClick={()=>open(arch)}>{'0'+(n+2)} {ARCH[arch].title}</button>)}</nav></header>
    <main className="studio-main">
      {page==='intro'?<NeuronLesson onStart={()=>open('dense')}/>:view&&<>
        <section className="hero"><div><span className="eyebrow">{page==='dense'?'02':page==='cnn'?'03':'04'} / ארכיטקטורה</span><h1>{ARCH[page].title}</h1><p className="hero-sub">{ARCH[page].subtitle}</p><p>{INTRO[page]}</p></div><div className="hero-index" aria-hidden="true">{page==='dense'?'•••':page==='cnn'?'▦':'↔'}</div></section>
        <section className="panel dataset-panel"><h2>מה נלמד את הרשת לזהות?</h2><p className="muted">בחרו משימה. יש כבר דוגמאות מוכנות, כך שאפשר להתחיל מיד.</p>
          <div className="draw-tools"><label>משימה <select value={taskId} disabled={running} onChange={e=>open(page,e.target.value as TaskId)}>{TASKS.map(t=><option key={t.id} value={t.id}>{t.title}</option>)}</select></label></div><p>{view.task.description}</p><details><summary>הצגת כל המשימות ודוגמאות האימון והבדיקה</summary><div className="task-grid">{TASKS.map(t=><button key={t.id} disabled={running} className={taskId===t.id?'task active':'task'} onClick={()=>open(page,t.id)}><strong>{t.title}</strong><span>{t.description}</span></button>)}</div>
          <div className="draw-tools"><label>דוגמאות לכל סוג <select disabled={running} value={count} onChange={e=>open(page,taskId,Number(e.target.value))}><option value={5}>5 · מעט</option><option value={30}>30 · רגיל</option><option value={80}>80 · מורחב</option></select></label><span>{view.trainCount} ציורים ללמידה, {view.testCount} ציורים לבדיקה</span></div>
          <p className="muted small">הציורים נוצרו אוטומטית. הרשת לומדת מקבוצה אחת, ונבחנת על קבוצה אחרת של ציורים שלא ראתה. האותיות הן אותיות דפוס, לא כתב יד. ציור ריק מופיע באימון בלבד במשימה של כמה צורות.</p>
          <h3>עיינו במאגר ופתחו כל דוגמה בקנבס</h3><div className="draw-tools"><button className={gallerySplit==='train'?'chosen':''} onClick={()=>{setGallerySplit('train');setGalleryPage(0);}}>אימון</button><button className={gallerySplit==='test'?'chosen':''} onClick={()=>{setGallerySplit('test');setGalleryPage(0);}}>בדיקה</button><button disabled={shownPage===0} onClick={()=>setGalleryPage(shownPage-1)}>הקודם</button><span className="muted small">{shownPage+1} / {pageCount}</span><button disabled={shownPage===pageCount-1} onClick={()=>setGalleryPage(shownPage+1)}>הבא</button></div><div className="samples">{gallery.slice(shownPage*12,(shownPage+1)*12).map((e,n)=><button key={n} className="sample" onClick={()=>chooseProbe(e.pixels,e.target)}><Mini pixels={e.pixels}/><small>{targetName(view.task,e.target)}</small></button>)}</div></details>
        </section>
        <div className="panel session-actions"><div><h2>למדו את הרשת</h2><p>אפשר ללמוד מדוגמה אחת ולראות מה משתנה, או לאמן ברצף.</p></div><div className="draw-tools"><button className={running?'stop':'primary'} onClick={()=>running?stop():start()}>{running?'עצור אימון':'התחל אימון רציף'}</button><button disabled={running} onClick={()=>start(5)}>5 סיבובים</button><button disabled={running} onClick={()=>start(1)}>סיבוב אחד</button><button disabled={running} onClick={step}>למד מדוגמה אחת</button></div><span role="status" className="muted small">{running && Number.isFinite(view.remaining) ? "נותרו "+view.remaining+" צעדים" : view.steps+" צעדי למידה · "+view.epoch+" סיבובים"}</span></div><div className="workspace-grid live-workspace"><section className="panel"><h2>ציירו או בחרו דוגמה</h2><p>הרשת מנסה לנחש מה יש בתמונה, אפילו לפני שלמדה.</p>
          <Drawing pixels={view.pixels} onPaint={paint}/><div className="draw-tools"><button onClick={()=>chooseProbe(blank(),null)}>נקה ציור</button><button onClick={()=>{const e=view.previews[Math.floor(Math.random()*view.previews.length)];chooseProbe(e?.pixels??blank(),e?.target??null);}}>דוגמה אקראית</button></div>
          <p className="expected">{view.expected?'תשובה ידועה: '+targetName(view.task,view.expected):'ציור חופשי · אתם יודעים את התשובה'}</p>
          <div className="predictions">{view.task.labels.map((name,n)=>({name,n,score:view.inspection.scores[n]})).sort((a,b)=>b.score-a.score).map(({name,n,score})=><div className="prediction" key={n}><span>{name}</span><div className="bar"><i style={{width:(score*100)+'%'}}/></div><strong dir="ltr">{(score*100).toFixed(1)}%</strong></div>)}</div>
          <p className="small muted">{view.task.objective==='multi'?'כאן אפשר לזהות כמה צורות יחד. תשובה מעל 50% נחשבת לצורה שהרשת זיהתה.':'האחוזים מראים עד כמה הרשת מעדיפה כל תשובה. הם אינם הבטחה שהיא צודקת.'}</p>
          <details><summary>הוספת דוגמה משלכם</summary><div className="labels">{view.task.labels.map((name,n)=><button key={n} className={target[n]?'chosen':''} aria-pressed={Boolean(target[n])} onClick={()=>setTarget(prev=>view.task.objective==='single'?prev.map((_,j)=>Number(j===n)):prev.map((v,j)=>j===n?1-v:v))}>{name}</button>)}</div>
          <div className="draw-tools"><button disabled={running} onClick={()=>addExample('train')}>הוסף לאימון</button><button disabled={running} onClick={()=>addExample('test')}>הוסף לבדיקה</button></div><p role="status" className="muted">{notice}</p></details>
        </section>
        <NetworkGraph key={view.key} arch={view.arch} inspection={view.inspection} pixels={view.pixels} labels={view.task.labels}/><section className="panel training"><h2>איך יודעים שהרשת למדה?</h2><p>מציגים ציור עם תשובה נכונה. הרשת מנחשת, בודקת כמה טעתה ומתקנת מעט את המשקלים. חזרו על התהליך וראו אם היא משתפרת.</p><div className="metrics"><div><span>סיבובי אימון</span><strong>{view.epoch}</strong></div><div><span>ציורים שראתה באימון</span><strong>{view.steps}</strong></div><div><span>דיוק בבדיקה</span><strong>{lastPoint?(lastPoint.accuracy*100).toFixed(1)+'%':'—'}</strong></div><div><span>מדד הטעות בבדיקה</span><strong>{lastPoint?lastPoint.testLoss.toFixed(4):'—'}</strong></div></div>
          <details><summary>הגדרות למידה למתקדמים</summary><p>קצב הלמידה משפיע על גודל השינוי במשקלים בכל צעד.</p><label className="rate">קצב למידה <select value={rate} disabled={running} onChange={e=>setRate(Number(e.target.value))}><option value={0.0003}>0.0003</option><option value={0.001}>0.001</option><option value={0.003}>0.003</option><option value={0.01}>0.01</option></select></label></details>
          
          <div className="draw-tools"><button disabled={running} onClick={()=>open(page,taskId,count,true)}>התחל מחדש (גם הדוגמאות האישיות יימחקו)</button><span role="status" className="muted small">{running?(Number.isFinite(view.remaining)?'נותרו '+view.remaining+' צעדים':'אימון רציף פעיל'):'זמן חישוב: '+(view.ms/1000).toFixed(2)+' שנ׳'}</span></div>
          <History points={view.history}/><p className="muted small">סיבוב אימון אחד הוא מעבר על כל ציורי האימון. בסוף כל סיבוב בודקים אם הרשת יודעת לזהות גם ציורים חדשים. אם היא משתפרת רק באימון, ייתכן שהיא פשוט משננת.</p>
          {view.last&&<div className="last-step"><Mini pixels={view.last.pixels}/><div><h3>צעד הלמידה האחרון</h3><p>התשובה הנכונה: {targetName(view.task,view.last.target)}</p><p>מדד הטעות לפני הלמידה: {view.lastBefore.toFixed(4)} · אחרי: {view.lastAfter.toFixed(4)}</p><details><summary>ערך מתמטי נוסף</summary><p dir="ltr">‖gradient‖ = {view.gradientNorm.toFixed(4)}</p><p className="small">גודל הגרדיאנט מתאר את עוצמת השינוי שהחישוב מציע, לפני עדכון המשקלים.</p></details></div></div>}
          <p className="muted small">כל צעד משנה את המשקלים של הרשת עצמה. השינויים בתרשים הם תוצאה של האימון.</p>
        </section></div>
        <p className="experiment"><strong>נסו:</strong> {TIPS[view.arch]}</p><details className="panel advanced-panel"><summary>להעמיק: מה בדיוק הרשת מחשבת?</summary><Inspector key={view.arch} view={view}/></details>
        <details className="panel advanced-panel"><summary>השוואה בין שלוש הרשתות (לא חובה)</summary><h2>אותה משימה, שלוש דרכי חישוב</h2><p>כל ארכיטקטורה מתאמנת בנפרד על אותו סט בסיסי. מעבר בין המסלולים שומר את המודלים בזיכרון במהלך הביקור. דוגמאות אישיות מתווספות רק למסלול הפעיל; לאחר הוספתן ההשוואה אינה מבוקרת.</p>
          <div className="comparison"><table><thead><tr><th>רשת</th><th>פרמטרים</th><th>מחזורים</th><th>דיוק בדיקה</th></tr></thead><tbody>{view.comparison.map(row=><tr key={row.arch}><td><button onClick={()=>open(row.arch)}>{ARCH[row.arch].title}</button></td><td>{row.parameters.toLocaleString()}</td><td>{row.epoch}</td><td>{row.accuracy===null?'—':(row.accuracy*100).toFixed(1)+'%'}</td></tr>)}</tbody></table></div><p className="muted small">רשת אחת לא תמיד טובה יותר מאחרת. התוצאה תלויה במשימה, בדוגמאות ובמשך הלמידה.</p>
        </details>
      </>}
    </main><footer className="studio-footer">מעבדת רשתות נוירונים</footer>
  </div>;
}

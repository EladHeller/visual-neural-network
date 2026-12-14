import { useState } from 'react';

type Stage = 'input' | 'forward' | 'loss' | 'backward';
const stages: { id: Stage; title: string; description: string }[] = [
  { id: 'input', title: '1. קלט ומאפיינים', description: 'הציור הוא 50×50 פיקסלים. ברשת הנוכחית מחשבים סכום לכל שורה ועמודה, ומוסיפים רוחב וגובה מקוריים: 102 ערכי קלט. זו בחירה הנדסית שמכניסה ידע על התמונה עוד לפני הלמידה.' },
  { id: 'forward', title: '2. חיזוי (Forward pass)', description: 'כל נוירון מחשב סכום משוקלל של הקלטים, מוסיף Bias ומפעיל Sigmoid. התוצאה עוברת לשכבה הבאה עד לקבלת ערכי הפלט לכל תווית.' },
  { id: 'loss', title: '3. מדידת שגיאה (Loss)', description: 'משווים את הפלט לתשובה הנכונה באמצעות Mean Squared Error. ערך נמוך יותר פירושו התאמה טובה יותר לדוגמת האימון; הוא לא מבטיח הצלחה על ציורים חדשים.' },
  { id: 'backward', title: '4. למידה (Backpropagation)', description: 'מחשבים כיצד כל משקל השפיע על השגיאה באמצעות כלל השרשרת, ואז מעדכנים את המשקלים בכיוון שמקטין את ה-Loss. חוזרים על התהליך עם דוגמאות נוספות.' },
];

export default function LearningGuide() {
  const [stage, setStage] = useState<Stage>('input');
  const [expanded, setExpanded] = useState(true);
  const current = stages.find(s => s.id === stage)!;
  return (
    <section className="max-w-6xl mx-auto mb-8 rounded-2xl border border-indigo-200 bg-white p-5 shadow-sm" dir="rtl" aria-label="מדריך למידה">
      <button type="button" onClick={() => setExpanded(v => !v)} aria-expanded={expanded} className="w-full text-right flex items-center justify-between gap-3">
        <span className="font-bold text-xl text-indigo-900">איך רשת נוירונים לומדת? מדריך אינטראקטיבי</span>
        <span className="text-indigo-700">{expanded ? 'הסתר' : 'הצג'}</span>
      </button>
      {expanded && <>
        <p className="text-sm text-slate-600 mt-2">מתחילים ב-Dense: עברו בין שלבי הלמידה, ואז התנסו בציור ובאימון בהמשך הדף.</p>
        <div className="flex flex-wrap gap-2 mt-4" role="group" aria-label="שלבי הלמידה">
          {stages.map(s => <button key={s.id} type="button" onClick={() => setStage(s.id)} aria-pressed={stage === s.id} className={`rounded-lg px-3 py-2 text-sm font-semibold border ${stage === s.id ? 'bg-indigo-700 text-white border-indigo-700' : 'bg-white text-indigo-900 border-indigo-200'}`}>{s.title}</button>)}
        </div>
        <div className="mt-4 bg-indigo-50 rounded-xl p-4" aria-live="polite">
          <h3 className="font-bold text-indigo-900">{current.title}</h3>
          <p className="mt-2 text-slate-700">{current.description}</p>
        </div>
        <p className="mt-3 text-xs text-slate-500">Dense, Convolution ו-Transformer הן ארכיטקטורות שונות. המדריך מתאר את המימוש הפעיל כעת; הוא לא מציג CNN או Transformer כאילו כבר אומנו.</p>
      </>}
    </section>
  );
}

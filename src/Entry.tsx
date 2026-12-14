import { useState } from 'react';
import Studio from './studio/Studio';
import App from './App';

export default function Entry() {
  const [legacy, setLegacy] = useState(false);
  return <>
    <div className="legacy-switch" dir="rtl"><button onClick={() => setLegacy(v => !v)}>{legacy ? 'חזרה למעבדת הלמידה החדשה' : 'פתיחת המעבדה המקורית (Dense עם סכומי שורות ועמודות)'}</button></div>
    {legacy ? <App /> : <Studio />}
  </>;
}

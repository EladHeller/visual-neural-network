import { useEffect, useState } from 'react';
import Anatomy from './anatomy/Anatomy';
import App from './App';
import { prepareGlyphs } from './anatomy/fontExamples';

export default function Entry() {
  const [legacy, setLegacy] = useState(false);
  const [ready,setReady]=useState(false);
  useEffect(()=>{let active=true;void prepareGlyphs().finally(()=>{if(active)setReady(true);});return ()=>{active=false;};},[]);
  if(!ready)return <main dir="rtl" className="anatomy" aria-busy="true">טוען דוגמאות...</main>;
  return legacy ? <>
    <div className="legacy-switch" dir="rtl"><button onClick={() => setLegacy(false)}>חזרה לאנטומיה של רשת</button></div>
    <App />
  </> : <Anatomy openLegacy={()=>setLegacy(true)}/>;
}

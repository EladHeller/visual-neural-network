import { useState } from 'react';
import Anatomy from './anatomy/Anatomy';
import App from './App';

export default function Entry() {
  const [legacy, setLegacy] = useState(false);
  return legacy ? <>
    <div className="legacy-switch" dir="rtl"><button onClick={() => setLegacy(false)}>חזרה לאנטומיה של רשת</button></div>
    <App />
  </> : <Anatomy openLegacy={()=>setLegacy(true)}/>;
}

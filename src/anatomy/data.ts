import { SIZE, random } from '../studio/network';
import type { Example, Objective } from '../studio/network';

import { glyphFor, ink } from './fontExamples';
import type { Family } from './glyphs';

export type TaskId = 'shapes'|'basic'|'similar'|'alphabet'|'multi'|'relation'|'pairs';
export type Task = { id:TaskId; title:string; prompt:string; labels:string[]; objective:Objective; strata:number };
const shapes=['עיגול','ריבוע','משולש','איקס'];
const letters=Array.from('אבגדהוזחטיכלמנסעפצקרשתךםןףץ');
const pairs=['א','ב','ח'];
export const tasks:Task[]=[
  {id:'basic',title:'אותיות ראשונות',prompt:'א, ב, ה, ח — איזו אות צוירה?',labels:['א','ב','ה','ח'],objective:'single',strata:4},
  {id:'shapes',title:'צורות',prompt:'עיגול, ריבוע, משולש או איקס?',labels:shapes,objective:'single',strata:4},
  {id:'similar',title:'אותיות דומות',prompt:'הבדילו בין ד, ר, ה, ח, ת.',labels:['ד','ר','ה','ח','ת'],objective:'single',strata:5},
  {id:'alphabet',title:'כל האלפבית',prompt:'27 אותיות וצורות סופיות.',labels:letters,objective:'single',strata:letters.length},
  {id:'multi',title:'כמה צורות',prompt:'אילו צורות מופיעות יחד?',labels:shapes.slice(0,3),objective:'multi',strata:7},
  {id:'relation',title:'זהה או שונה?',prompt:'שני קווים מרוחקים: האם שניהם באותו כיוון?',labels:['זהים','שונים'],objective:'single',strata:2},
  {id:'pairs',title:'שתי אותיות',prompt:'מה סדר שתי האותיות? תשע אפשרויות.',labels:pairs.flatMap(a=>pairs.map(b=>a+b)),objective:'single',strata:9},
];
export const blank=()=>Array<number>(SIZE*SIZE).fill(0);
type Point=[number,number];
function line(p:number[],a:Point,b:Point,r:number) {
  const dx=b[0]-a[0],dy=b[1]-a[1],den=dx*dx+dy*dy||1;
  for(let y=Math.max(0,Math.floor(Math.min(a[1],b[1])-r));y<=Math.min(SIZE-1,Math.ceil(Math.max(a[1],b[1])+r));y++)for(let x=Math.max(0,Math.floor(Math.min(a[0],b[0])-r));x<=Math.min(SIZE-1,Math.ceil(Math.max(a[0],b[0])+r));x++){
    const t=Math.max(0,Math.min(1,((x-a[0])*dx+(y-a[1])*dy)/den));
    if(Math.hypot(x-a[0]-t*dx,y-a[1]-t*dy)<=r)p[y*SIZE+x]=1;
  }
}
function letter(p:number[],ch:string,cx:number,cy:number,w:number,h:number,rng:()=>number,test:boolean,family:Family) {
  const g=glyphFor(family,ch);
  // A common scale for the whole alphabet preserves narrow/short letters
  // (especially yod) and long final forms. No per-glyph stretching to a square.
  const sx=w/48*(.90+rng()*.20),sy=h/55*(.90+rng()*.20);
  const angle=(rng()-.5)*(test?.24:.19),cos=Math.cos(angle),sin=Math.sin(angle);
  const threshold=.24+rng()*.31;
  for(let y=0;y<SIZE;y++)for(let x=0;x<SIZE;x++){
    let coverage=0;
    for(const dy of [-.33,0,.33])for(const dx of [-.33,0,.33]){
      const px=x+dx-cx,py=y+dy-cy;
      const gx=Math.floor((cos*px+sin*py)/sx+g[0]/2),gy=Math.floor((-sin*px+cos*py)/sy+g[1]/2);
      coverage+=ink(g,gx,gy);
    }
    if(coverage/9>=threshold)p[y*SIZE+x]=1;
  }
}
function shape(p:number[],kind:number,cx:number,cy:number,r:number,rng:()=>number){
  const theta=(rng()-.5)*.42,cos=Math.cos(theta),sin=Math.sin(theta),th=.65+rng()*.55;
  const paths:Point[][]=kind===0?[Array.from({length:25},(_,i)=>[Math.cos(i*Math.PI/12),Math.sin(i*Math.PI/12)])]:kind===1?[[[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]]]:kind===2?[[[0,-1],[1,1],[-1,1],[0,-1]]]:[[[-1,-1],[1,1]],[[-1,1],[1,-1]]];
  for(const path of paths){const q:Point[]=path.map(([x,y])=>[cx+r*(cos*x-sin*y),cy+r*(sin*x+cos*y)]);for(let i=1;i<q.length;i++)line(p,q[i-1],q[i],th);}
}
export function generate(t:Task,k:number,rng:()=>number,test=false,font?:Family):Example{
  const pixels=blank(),target=t.labels.map((_,i)=>Number(i===k));
  const jitter=()=> (rng()-.5)*3;
  if(t.id==='shapes')shape(pixels,k,11.5+jitter()*1.7,11.5+jitter()*1.7,4.5+rng()*3,rng);
  else if(t.id==='multi'){
    const mask=k+1;
    const slots:Point[]=[[5.5,5.5],[17.5,5.5],[5.5,17.5],[17.5,17.5]];
    for(let i=slots.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));[slots[i],slots[j]]=[slots[j],slots[i]];}
    for(let i=0;i<3;i++){target[i]=Number(Boolean(mask&(1<<i)));if(target[i]){const [x,y]=slots.pop()!;shape(pixels,i,x+jitter()*.4,y+jitter()*.4,3+rng()*1.1,rng);}}
  }else if(t.id==='relation'){
    // Start with an intentionally small relation task: two distant strokes,
    // each horizontal or vertical. Neither individual stroke reveals the answer.
    const a=Math.floor(rng()*2),b=k===0?a:1-a;
    for(const [cx,kind] of [[5.5,a],[17.5,b]]){
      const x=cx+jitter()*.45,y=11.5+jitter()*.8,r=3.3+rng()*1.5,th=.6+rng()*.45;
      const tilt=(rng()-.5)*.3,dx=kind===0?r*Math.cos(tilt):r*Math.sin(tilt),dy=kind===0?r*Math.sin(tilt):r*Math.cos(tilt);
      line(pixels,[x-dx,y-dy],[x+dx,y+dy],th);
    }
  }else if(t.id==='pairs'){
    const family=font??(rng()<.5?'Arial':'David');
    Array.from(t.labels[k]).forEach((ch,i)=>letter(pixels,ch,i===0?17.5+jitter()*.2:5.5+jitter()*.2,11.5+jitter(),9+rng(),17+rng()*2,rng,test,family));
  }else{
    const ch=t.labels[k],family=font??(rng()<.5?'Arial':'David');
    const size=17+rng()*4;
    letter(pixels,ch,11.5+jitter()*1.1,11.5+jitter()*1.1,size,size,rng,test,family);
  }
  return {pixels,target};
}
function shuffle<T>(list:T[],rng:()=>number){for(let i=list.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));[list[i],list[j]]=[list[j],list[i]];}return list;}
export function makeData(t:Task,count=24,seed=721){
  const seen=new Set<string>(),train:Example[]=[],test:Example[]=[];
  for(const [held,n,out,source] of [[true,12,test,random(seed+9187)],[false,count,train,random(seed)]] as const){
    for(let k=0;k<t.strata;k++){let added=0;for(let a=0;a<n*40&&added<n;a++){
      const e=generate(t,k,source,held,added%2===0?'Arial':'David'),key=e.pixels.join('');
      if(seen.has(key)||!e.pixels.some(Boolean))continue;
      seen.add(key);out.push(e);added++;
    }}
    shuffle(out,source);
  }
  return {train,test};
}
export function answer(t:Task,y:number[]){return t.labels.filter((_,i)=>y[i]===1).join(t.objective==='multi'?' + ':'')||'אין צורה';}

import { SIZE, random } from '../studio/network';
import type { Example, Objective } from '../studio/network';

// Each character has independently drawn pen trajectories: two for training,
// one reserved for evaluation. Digits encode points on a 0..9 drawing grid.
// These are synthetic square handwriting, not typeset glyphs or human samples.
export const STROKES: Record<string, string[]> = {
  'א':['12 33 55 87|18 27 25 44|82 83 73 64 55','22 43 65 87|17 26 35 44|81 82 73 65','12 34 56 87|18 28 26 35|82 84 73 55'],
  'ב':['12 72 82 87|17 97','22 72 82 86|16 27 97','12 62 82 86|17 47 97'],
  'ג':['32 62 65 77|65 55 37','42 62 66 77|66 46 37','32 52 63 77|65 45 27'],
  'ד':['12 92|72 77','22 82 92|72 76 77','12 52 92|82 73 77'],
  'ה':['12 82 87|15 17','22 82 87|25 27','12 62 82 77|25 27'],
  'ו':['42 52 57','32 52 57','42 62 56 57'],
  'ז':['32 72|52 57','22 62|42 56 47','32 82|62 56 57'],
  'ח':['17 12 82 87','27 22 82 87','17 13 22 72 83 87'],
  'ט':['12 16 27 77 86 82|42 54 62','22 26 37 77 86 82|52 54 62','12 16 37 76 87 82|42 53 72'],
  'י':['42 52 54','32 52 53','42 63 54'],
  'כ':['12 72 83 86 77 17','22 62 82 85 77 27','12 62 82 86 67 17'],
  'ל':['30 33 83 85 59','20 23 73 84 75 58','31 33 63 83 85 69'],
  'מ':['18 35 43 72 82 87 47|12 24 35','27 35 53 82 86 77 47|22 34 35','18 26 44 72 83 87 57|12 23 26'],
  'נ':['32 62 67 37','42 72 76 67 37','32 52 63 67 27'],
  'ס':['22 72 83 86 77 27 16 13 22','22 82 87 27 17 13 22','22 62 83 86 77 37 17 13 22'],
  'ע':['12 25 57|82 85 76 57 17','22 34 57|82 84 76 57 17','12 35 57|72 84 76 47 17'],
  'פ':['12 82 86 77 17|12 14 34','22 72 83 86 77 27|22 24 44','12 62 83 86 67 17|12 24 44'],
  'צ':['12 35 77 17|82 74 54','22 45 77 27|82 74 54','12 24 46 77 17|82 64 54'],
  'ק':['12 82 84 65|15 19','22 82 85 65|25 29','12 72 83 65|25 28 19'],
  'ר':['12 72 83 87','22 72 82 86 87','12 62 73 83 87'],
  'ש':['12 15 27 77 86 82|52 55 47','22 25 37 77 87 82|52 55 57','12 25 37 77 86 82|42 55 47'],
  'ת':['27 22 82 87|27 17','37 32 82 87|37 17','27 23 32 82 87|27 17'],
  'ך':['12 82 89','22 72 82 89','12 62 83 89'],
  'ם':['22 82 87 17 12 22','22 72 83 87 27 17 12 22','12 82 87 17 12'],
  'ן':['42 52 59','32 52 59','42 62 59'],
  'ף':['12 82 89|12 14 34','22 82 89|22 24 44','12 72 83 89|12 24 44'],
  'ץ':['12 35 69|82 74 54','22 45 79|82 74 54','12 24 46 79|82 64 54'],
};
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
function letter(p:number[],ch:string,cx:number,cy:number,w:number,h:number,rng:()=>number,test:boolean) {
  const variants=STROKES[ch],template=variants[test?2:Math.floor(rng()*2)];
  const angle=(rng()-.5)*.20,cos=Math.cos(angle),sin=Math.sin(angle),radius=.65+rng()*.65;
  const scaleX=w/10,scaleY=h/10;
  for(const stroke of template.split('|')){
    const points:Point[]=stroke.split(' ').map(v=>{
      const x=(Number(v[0])-4.5+(rng()-.5)*.55)*scaleX,y=(Number(v[1])-4.5+(rng()-.5)*.55)*scaleY;
      return [cx+x*cos-y*sin,cy+x*sin+y*cos];
    });
    for(let i=1;i<points.length;i++)line(p,points[i-1],points[i],radius);
  }
}
function shape(p:number[],kind:number,cx:number,cy:number,r:number,rng:()=>number){
  const theta=(rng()-.5)*.42,cos=Math.cos(theta),sin=Math.sin(theta),th=.65+rng()*.55;
  const paths:Point[][]=kind===0?[Array.from({length:25},(_,i)=>[Math.cos(i*Math.PI/12),Math.sin(i*Math.PI/12)])]:kind===1?[[[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]]]:kind===2?[[[0,-1],[1,1],[-1,1],[0,-1]]]:[[[-1,-1],[1,1]],[[-1,1],[1,-1]]];
  for(const path of paths){const q:Point[]=path.map(([x,y])=>[cx+r*(cos*x-sin*y),cy+r*(sin*x+cos*y)]);for(let i=1;i<q.length;i++)line(p,q[i-1],q[i],th);}
}
export function generate(t:Task,k:number,rng:()=>number,test=false):Example{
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
    Array.from(t.labels[k]).forEach((ch,i)=>letter(pixels,ch,i===0?17.5+jitter()*.2:5.5+jitter()*.2,11.5+jitter(),9+rng(),17+rng()*2,rng,test));
  }else{
    // Preserve square-writing proportions, including narrow and long letters.
    const ch=t.labels[k], narrow='וזין'.includes(ch);
    const width=(narrow?19:21)*(0.82+rng()*.16),height=21*(0.85+rng()*.15);
    letter(pixels,ch,11.5+jitter()*.8,11.5+jitter()*.8,width,height,rng,test);
  }
  return {pixels,target};
}
function shuffle<T>(list:T[],rng:()=>number){for(let i=list.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));[list[i],list[j]]=[list[j],list[i]];}return list;}
export function makeData(t:Task,count=24,seed=721){
  const seen=new Set<string>(),train:Example[]=[],test:Example[]=[];
  for(const [held,n,out,source] of [[true,12,test,random(seed+9187)],[false,count,train,random(seed)]] as const){
    for(let k=0;k<t.strata;k++){let added=0;for(let a=0;a<n*40&&added<n;a++){
      const e=generate(t,k,source,held),key=e.pixels.join('');
      if(seen.has(key)||!e.pixels.some(Boolean))continue;
      seen.add(key);out.push(e);added++;
    }}
    shuffle(out,source);
  }
  return {train,test};
}
export function answer(t:Task,y:number[]){return t.labels.filter((_,i)=>y[i]===1).join(t.objective==='multi'?' + ':'')||'אין צורה';}

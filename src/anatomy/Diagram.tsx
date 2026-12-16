import { useEffect, useRef } from 'react';
import type { MouseEvent } from 'react';
import { SIZE, project } from '../studio/network';
import type { Architecture, DenseInput, Inspection, MatrixView } from '../studio/network';
export type Focus = { kind:'all'|'input'|'hidden'|'filter'|'cell'|'token'; index:number; channel?:number };
type Props={arch:Architecture; mode:DenseInput; image:number[]; inspection:Inspection; labels:string[]; focus:Focus; onFocus:(f:Focus)=>void};
type XY={x:number;y:number};
type Hit=XY & {r:number;focus:Focus};
const W=1060,H=442,BLUE='#3155a2',RED='#b54b37',INK='#273343',GOLD='#a76b19',LINE='#a8a69b',PAPER='#fcfaf4';
const seq=(n:number)=>Array.from({length:n},(_,i)=>i);
const clamp=(n:number)=>Math.max(0,Math.min(1,n));
const col=(m:MatrixView,c:number)=>seq(m.rows).map(r=>m.values[r*m.cols+c]);
const row=(m:MatrixView,r:number)=>m.values.slice(r*m.cols,(r+1)*m.cols);
const hex=(v:number)=>v>=0?BLUE:RED;
function alpha(c:string,a:number){return c+Math.round(clamp(a)*255).toString(16).padStart(2,'0');}
function activation(v:number){return Math.max(0,v)/(1+Math.max(0,v));}
function title(c:CanvasRenderingContext2D,s:string,x:number,y=20){c.font='bold 15px Arial';c.fillStyle=INK;c.textAlign='center';c.fillText(s,x,y);}
function small(c:CanvasRenderingContext2D,s:string,x:number,y:number){c.font='12px Arial';c.fillStyle='#675f52';c.textAlign='center';c.fillText(s,x,y);}
function arrow(c:CanvasRenderingContext2D,x:number,y:number,x2:number,y2:number){c.strokeStyle=LINE;c.lineWidth=1.3;c.beginPath();c.moveTo(x,y);c.lineTo(x2,y2);c.stroke();const a=Math.atan2(y2-y,x2-x);c.beginPath();c.moveTo(x2-8*Math.cos(a-.5),y2-8*Math.sin(a-.5));c.lineTo(x2,y2);c.lineTo(x2-8*Math.cos(a+.5),y2-8*Math.sin(a+.5));c.stroke();}
function circle(c:CanvasRenderingContext2D,p:XY,r:number,value:number,chosen=false){
  c.fillStyle=alpha(BLUE,.08+.87*clamp(value));c.strokeStyle=chosen?GOLD:BLUE;c.lineWidth=chosen?2.8:1;
  c.beginPath();c.arc(p.x,p.y,r,0,Math.PI*2);c.fill();c.stroke();
}
function tile(c:CanvasRenderingContext2D,values:number[],side:number,x:number,y:number,size:number,signed=false,maximum=1){
  c.fillStyle=PAPER;c.fillRect(x,y,size,size);
  const d=size/side;values.forEach((v,n)=>{c.fillStyle=alpha(signed?hex(v):BLUE,.025+.95*clamp(Math.abs(v)/maximum));c.fillRect(x+n%side*d,y+Math.floor(n/side)*d,d-.25,d-.25);});
  c.strokeStyle='#b9b5aa';c.lineWidth=.6;c.strokeRect(x,y,size,size);
}
function edgeBatch(c:CanvasRenderingContext2D,edges:{a:XY;b:XY;w:number;active:boolean}[],scale:number,focused:boolean){
  // Quantize ink strength, not topology. Every edge is drawn, including weak ones.
  const buckets=new Map<string,{color:string;weight:number;lines:typeof edges}>();
  for(const e of edges){const level=Math.min(5,Math.floor(Math.abs(e.w)/Math.max(scale,1e-9)*6)),high=!focused||e.active;
    const key=(e.w>=0?'p':'n')+level+(high?'h':'l');let bucket=buckets.get(key);
    if(!bucket){bucket={color:alpha(hex(e.w),high?(focused?.28+level*.11:.08+level*.06):.015+level*.009),weight:high?.42+level*(focused?.38:.12):.32,lines:[]};buckets.set(key,bucket);}bucket.lines.push(e);
  }
  for(const b of buckets.values()){c.strokeStyle=b.color;c.lineWidth=b.weight;c.beginPath();for(const e of b.lines){c.moveTo(e.a.x,e.a.y);c.lineTo(e.b.x,e.b.y);}c.stroke();}
}
function scaleOf(m:MatrixView){return Math.max(.01,...m.values.map(Math.abs));}
function outline(c:CanvasRenderingContext2D,x:number,y:number,w:number,h:number){c.strokeStyle=GOLD;c.lineWidth=2.5;c.strokeRect(x,y,w,h);}
export default function Diagram({arch,mode,image,inspection:i,labels,focus,onFocus}:Props){
  const ref=useRef<HTMLCanvasElement>(null),hits=useRef<Hit[]>([]);
  useEffect(()=>{
    const canvas=ref.current;if(!canvas)return;
    const dpr=Math.min(2,window.devicePixelRatio||1);canvas.width=W*dpr;canvas.height=H*dpr;
    const c=canvas.getContext('2d');if(!c)return;c.scale(dpr,dpr);c.fillStyle=PAPER;c.fillRect(0,0,W,H);
    const h:Hit[]=[];const add=(p:XY,r:number,f:Focus)=>h.push({...p,r,focus:f});const selected=focus.kind!=='all';
    const outputs=labels.map((_,n)=>({x:920,y:42+(n+.5)*370/labels.length}));
    const hidden=seq(24).map(n=>({x:arch==='dense'?615:772,y:42+(n+.5)*370/24}));
    const drawOutputs=()=>{
      title(c,'תשובות הרשת',974);const r=Math.min(8,155/labels.length);
      outputs.forEach((p,n)=>{circle(c,p,r,i.scores[n]);c.textAlign='left';c.font=(labels.length>10?'11':'14')+'px Arial';c.fillStyle=INK;c.fillText(labels[n],p.x+14,p.y+4);c.fillStyle=alpha(BLUE,.14);c.fillRect(p.x+62,p.y-3,43,6);c.fillStyle=BLUE;c.fillRect(p.x+62,p.y-3,43*i.scores[n],6);c.font='10px Arial';c.fillText(Math.round(i.scores[n]*100)+'%',p.x+108,p.y+3);});
    };
    const drawHidden=(v:number[])=>{title(c,'תאי חישוב',hidden[0].x);hidden.forEach((p,n)=>{circle(c,p,5.8,activation(v[n]),focus.kind==='hidden'&&focus.index===n);add(p,8,{kind:'hidden',index:n});});small(c,'24 נוירונים',hidden[0].x,430);};
    const drawOutEdges=(m:MatrixView)=>edgeBatch(c,hidden.flatMap((p,j)=>outputs.map((o,k)=>({a:p,b:o,w:m.values[j*m.cols+k],active:focus.kind==='hidden'&&focus.index===j}))),scaleOf(m),selected);
    if(arch==='dense'){
      const inp=i.layers[0].values,m=i.weights[0],proj=mode==='projection';
      const points=proj?inp.map((_,n)=>({x:280,y:36+(n+.5)*382/inp.length})):inp.map((_,n)=>({x:45+(n%SIZE+.5)*7.3,y:133+(Math.floor(n/SIZE)+.5)*7.3}));
      edgeBatch(c,points.flatMap((p,j)=>hidden.map((q,k)=>({a:p,b:q,w:m.values[j*m.cols+k],active:focus.kind==='input'&&focus.index===j||focus.kind==='hidden'&&focus.index===k}))),scaleOf(m),selected);
      drawOutEdges(i.weights[1]);
      if(proj){
        title(c,'הציור',100);tile(c,image,SIZE,24,132,152);
        const p=project(image);title(c,'הקלט המחושב',280);tile(c,p.normalized,SIZE,24,295,82);small(c,'לאחר מרכוז והגדלה',103,392);arrow(c,181,200,248,200);
        small(c,'24 שורות · 24 עמודות · 2 מידות',280,430);
        points.forEach((q,n)=>{circle(c,q,2.6,inp[n],focus.kind==='input'&&focus.index===n);add(q,4.5,{kind:'input',index:n});});
        small(c,'סכומי שורות',220,127);small(c,'סכומי עמודות',215,316);small(c,'רוחב וגובה',216,408);
      }else{
        title(c,'פיקסלים',131);tile(c,image,SIZE,45,133,175.2);
        points.forEach((p,n)=>add(p,5,{kind:'input',index:n}));
        if(focus.kind==='input'){const p=points[focus.index];if(p)outline(c,p.x-3.65,p.y-3.65,7.3,7.3);}
        small(c,'576 מספרים',131,331);
      }
      drawHidden(i.layers[1].values);drawOutputs();
    }else if(arch==='cnn'){
      const conv=i.layers[0],pool=i.layers[1],hiddenLayer=i.layers[2].values,filter=focus.kind==='filter'?focus.index:focus.channel??0,cell=focus.kind==='cell'?focus.index:65;
      const k=i.weights[0],weightMax=scaleOf(k),mapMax=scaleOf(conv),poolMax=scaleOf(pool);
      const layout=(n:number,x:number,dx:number)=>({x:x+n%2*dx,y:48+Math.floor(n/2)*90});
      title(c,'תמונה',85);title(c,'8 מסננים',217);title(c,'8 מפות תגובה',359);title(c,'8 מפות קטנות',540);
      tile(c,image,SIZE,20,137,130);
      const cx=cell%12*2-1,cy=Math.floor(cell/12)*2-1,step=130/SIZE;
      outline(c,20+Math.max(0,cx)*step,137+Math.max(0,cy)*step,Math.min(3,cx+3,SIZE-cx)*step,Math.min(3,cy+3,SIZE-cy)*step);
      arrow(c,154,203,175,203);small(c,'חלון של 3×3',85,291);
      const pooledPoints:XY[]=seq(288).map(n=>{const channel=n%8,cell=Math.floor(n/8),p=layout(channel,485,64);return {x:p.x+(cell%6+.5)*7.5,y:p.y+13+(Math.floor(cell/6)+.5)*7.5};});
      edgeBatch(c,pooledPoints.flatMap((p,j)=>hidden.map((q,k)=>({a:p,b:q,w:i.weights[1].values[j*24+k],active:focus.kind==='hidden'&&focus.index===k}))),scaleOf(i.weights[1]),focus.kind==='hidden');
      drawOutEdges(i.weights[2]);
      for(let n=0;n<8;n++){
        const a=layout(n,179,47),b=layout(n,286,82),p=layout(n,485,64);
        small(c,String(n+1),a.x+18,a.y+9);tile(c,col(k,n),3,a.x,a.y+13,35,true,weightMax);
        tile(c,col(conv,n),12,b.x,b.y+13,61,false,mapMax);tile(c,col(pool,n),6,p.x,p.y+13,45,false,poolMax);
        add({x:a.x+17,y:a.y+30},22,{kind:'filter',index:n});
        for(let j=0;j<144;j++)add({x:b.x+(j%12+.5)*61/12,y:b.y+13+(Math.floor(j/12)+.5)*61/12},3.7,{kind:'cell',index:j,channel:n});
        if(n===filter){outline(c,a.x-2,a.y+11,39,39);outline(c,b.x-2,b.y+11,65,65);outline(c,b.x+cell%12*61/12,b.y+13+Math.floor(cell/12)*61/12,61/12,61/12);}
      }
      arrow(c,271,204,282,204);arrow(c,448,204,473,204);small(c,'ממוצע של 2×2',540,430);drawHidden(hiddenLayer);drawOutputs();
    }else{
      const q=focus.kind==='token'?focus.index:0;
      const token=seq(16).map(n=>({x:204,y:43+n*23})),middle=seq(16).map(n=>({x:655,y:43+n*23})),final=seq(16).map(n=>({x:797,y:43+n*23}));
      const heads=[0,1].map(head=>seq(16).map(n=>({x:457,y:48+head*192+n*10.5})));
      const embed=i.layers[1],norm=i.layers.find(x=>x.name==='Attention + residual + norm')!,ff=i.layers.find(x=>x.name==='Feed-forward + residual + norm')!;
      title(c,'תמונה',80);title(c,'16 חלקים',205);title(c,'שני ראשי קשב',411);title(c,'חיבור ונרמול',655);title(c,'עיבוד לכל חלק',797);
      tile(c,image,SIZE,12,142,136);
      for(let n=0;n<16;n++){const x=12+n%4*34,y=142+Math.floor(n/4)*34;c.strokeStyle=n===q&&focus.kind==='token'?GOLD:'#a9a6a0';c.lineWidth=n===q&&focus.kind==='token'?2.5:.8;c.strokeRect(x,y,34,34);add({x:x+17,y:y+17},22,{kind:'token',index:n});}
      arrow(c,150,209,181,209);
      for(let head=0;head<2;head++){
        const a=i.attention[head],pts=heads[head];
        edgeBatch(c,token.flatMap((p,k)=>pts.map((o,j)=>({a:p,b:o,w:a.values[j*16+k],active:focus.kind==='token'&&j===q}))),Math.max(.12,...a.values),focus.kind==='token');
        for(let n=0;n<16;n++){const p=pts[n],m=middle[n];circle(c,p,3.8,Math.max(...row(a,n)),focus.kind==='token'&&n===q);c.strokeStyle=alpha('#6f7784',focus.kind==='token'&&n===q?.8:.23);c.lineWidth=1;c.beginPath();c.moveTo(p.x+4,p.y);c.lineTo(m.x-8,m.y);c.stroke();add(p,5,{kind:'token',index:n,channel:head});}
        small(c,'ראש '+(head+1),499,head===0?43:235);
      }
      // Each line here represents a whole token vector, not a single scalar weight.
      for(let n=0;n<16;n++){const p=token[n],m=middle[n],f=final[n];c.strokeStyle=alpha('#77766e',focus.kind==='token'&&n===q?.8:.15);c.setLineDash([3,3]);c.beginPath();c.moveTo(p.x,p.y);c.lineTo(m.x,m.y);c.stroke();c.setLineDash([]);arrow(c,m.x+8,m.y,f.x-8,f.y);
        const v=(x:MatrixView)=>Math.min(1,row(x,n).reduce((sum,v)=>sum+Math.abs(v),0)/x.cols);
        circle(c,p,7,v(embed),focus.kind==='token'&&n===q);circle(c,m,7,v(norm),focus.kind==='token'&&n===q);circle(c,f,7,v(ff),focus.kind==='token'&&n===q);
        add(p,10,{kind:'token',index:n});add(m,10,{kind:'token',index:n});add(f,10,{kind:'token',index:n});
      }
      const outW=i.weights.find(x=>x.name==='output.W')!;
      edgeBatch(c,final.flatMap((p,n)=>outputs.map((o,k)=>{let sum=0;for(let j=0;j<16;j++)sum+=outW.values[(n*16+j)*outW.cols+k]**2;return {a:p,b:o,w:Math.sqrt(sum),active:focus.kind==='token'&&n===q};})),2,focus.kind==='token');
      small(c,'עובי קו = עוצמת הקשב',360,430);small(c,'חיבור מידע מקורי + חדש',653,430);small(c,'כל קו לפלט מאגד 16 משקלים',870,430);drawOutputs();
    }
    hits.current=h;
  },[arch,mode,image,i,labels,focus]);
  function click(e:MouseEvent<HTMLCanvasElement>){const r=e.currentTarget.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*W,y=(e.clientY-r.top)/r.height*H;const sorted=hits.current.map(p=>({p,d:Math.hypot(p.x-x,p.y-y)})).filter(a=>a.d<=a.p.r).sort((a,b)=>a.d-b.d);const hit=sorted[0]?.p;if(hit){const f=hit.focus;onFocus(focus.kind===f.kind&&focus.index===f.index&&focus.channel===f.channel?{kind:'all',index:0}:f);}}
  return <canvas className="an-diagram" ref={ref} onClick={click} width={W} height={H} role="img" aria-label={'תרשים חי של '+arch+': קלט, שכבות ופלט. לחצו על רכיב כדי לחקור אותו; כפתורי ניווט זמינים מתחת לתרשים.'}/>;
}

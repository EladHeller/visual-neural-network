import { fallbackGlyphs } from './glyphs';
import type { Family, Glyph } from './glyphs';
const alphabet='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const letters=Object.keys(fallbackGlyphs.Arial);
const active:Record<Family,Record<string,Glyph>>={...fallbackGlyphs};
const labels:Record<Family,string>={Arial:'Arimo',David:'David Libre'};
export function fontSources(){return {...labels};}
export function glyphFor(family:Family,char:string){return active[family][char];}
export function ink(g:Glyph,x:number,y:number){
  if(x<0||y<0||x>=g[0]||y>=g[1])return 0;
  const i=y*g[0]+x;
  return (alphabet.indexOf(g[2][Math.floor(i/6)])>>(5-i%6))&1;
}
function encode(values:number[]){
  let mask='';for(let i=0;i<values.length;i+=6){let v=0;for(let j=0;j<6;j++)v=v*2+(values[i+j]??0);mask+=alphabet[v];}return mask;
}
async function loadLocal(family:Family){
  // FontFace.load fails if the named local font is not accessible. Unlike
  // document.fonts.check or CSS fallback stacks, this does not silently substitute.
  const alias='AnatomyLocal'+family;
  try{
    const face=new FontFace(alias,family==='Arial'?'local("Arial"), local("ArialMT")':'local("David"), local("David Regular")');
    await face.load();document.fonts.add(face);
    const canvas=document.createElement('canvas');canvas.width=160;canvas.height=160;
    const ctx=canvas.getContext('2d',{willReadFrequently:true});if(!ctx)return;
    ctx.font='72px "'+alias+'"';ctx.textBaseline='alphabetic';ctx.textAlign='left';ctx.fillStyle='#000';
    const glyphs:Record<string,Glyph>={};
    for(const char of letters){
      ctx.clearRect(0,0,160,160);ctx.fillText(char,20,100);
      const pixels=ctx.getImageData(0,0,160,160).data;
      let x0=160,y0=160,x1=-1,y1=-1;
      for(let y=0;y<160;y++)for(let x=0;x<160;x++)if(pixels[(y*160+x)*4+3]>100){x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);}
      if(x1<0||y1<0)return;
      const w=x1-x0+1,h=y1-y0+1,values=[];
      for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++)values.push(Number(pixels[(y*160+x)*4+3]>100));
      glyphs[char]=[w,h,encode(values)];
    }
    // Some installed Latin-only fonts yield fallback Hebrew glyphs. Require
    // distinct letter shapes, and keep the explicitly named fallback otherwise.
    if(new Set(Object.values(glyphs).map(g=>g.join(':'))).size!==letters.length)return;
    active[family]=glyphs;labels[family]=family;
  }catch{/* The bundled bitmap examples are always available. */}
}
let loading:Promise<void>|undefined;
export function prepareGlyphs(){
  if(typeof document==='undefined'||typeof FontFace==='undefined')return Promise.resolve();
  return loading??=Promise.all([loadLocal('Arial'),loadLocal('David')]).then(()=>undefined);
}

import { describe, expect, it } from 'vitest';
import { Network, SIZE, project, correct } from '../studio/network';
import { tasks, makeData } from './data';
import { fallbackGlyphs } from './glyphs';
import { ink, fontSources } from './fontExamples';
import { createSession, trainOne, evaluationOne, work, addSample } from './session';
import type { Architecture, DenseInput } from '../studio/network';
import type { TaskId } from './data';

describe('font-based training examples',()=>{
  it('provides 27 distinct nonempty bitmap glyphs for each named fallback',()=>{
    expect(fontSources()).toEqual({Arial:'Arimo',David:'David Libre'});
    for(const family of Object.values(fallbackGlyphs)){
      expect(Object.keys(family)).toHaveLength(27);
      expect(new Set(Object.values(family).map(g=>g.join(':'))).size).toBe(27);
      for(const g of Object.values(family)){
        expect(g[2]).toMatch(/^[A-Za-z0-9+/]+$/);
        expect(g[2].length).toBe(Math.ceil(g[0]*g[1]/6));
        expect(Array.from({length:g[0]*g[1]},(_,n)=>ink(g,n%g[0],Math.floor(n/g[0]))).some(Boolean)).toBe(true);
      }
    }
  });
  for(const task of tasks)it(task.id+' has deterministic, disjoint and balanced datasets',()=>{
    const a=makeData(task,8),b=makeData(task,24);
    expect(a.test).toEqual(b.test);
    expect(a.train).toEqual(makeData(task,8).train);
    expect(a.train.length).toBe(task.strata*8);
    expect(a.test.length).toBe(task.strata*12);
    const set=new Set(a.train.map(e=>e.pixels.join('')));
    expect(a.test.every(e=>!set.has(e.pixels.join('')))).toBe(true);
    for(const e of [...a.train,...a.test]){
      expect(e.pixels.length).toBe(SIZE*SIZE);
      expect(e.pixels.every(v=>v===0||v===1)).toBe(true);
      expect(e.target.length).toBe(task.labels.length);
      expect(e.pixels.some(Boolean)).toBe(true);
    }
  });
});
it('keeps original-style projection features inspectable and trainable',()=>{
  const image=Array<number>(SIZE*SIZE).fill(0);image[SIZE*5+4]=1;image[SIZE*5+5]=1;image[SIZE*6+5]=1;
  const p=project(image);expect(p.width).toBe(2);expect(p.height).toBe(2);
  expect(p.features).toHaveLength(50);expect(p.features[48]).toBe(2/SIZE);
  const m=new Network('dense',2,'single',42,'projection');
  const i=m.inspect(image);expect(i.layers[0].values).toEqual(p.features);
  expect(i.weights[0].rows).toBe(50);
  const before=m.loss({pixels:image,target:[1,0]});
  for(let n=0;n<25;n++)m.train({pixels:image,target:[1,0]});
  expect(m.loss({pixels:image,target:[1,0]})).toBeLessThan(before);
});
it('pauses and resumes without resetting weights or losing the next sample',()=>{
  const s=createSession('dense',tasks[0],'projection',8);
  s.remaining=Infinity;work(s,.003,100,3);expect(s.steps).toBe(3);
  const old=Array.from(s.model.parameters.values())[0].v.slice(),cursor=s.cursor;
  s.remaining=0;work(s,.003,100,3);expect(s.steps).toBe(3);expect(s.cursor).toBe(cursor);
  expect(Array.from(s.model.parameters.values())[0].v).toEqual(old);
  s.remaining=Infinity;work(s,.003,100,2);expect(s.steps).toBe(5);
});
it('keeps evaluation separate from optimization and prevents train/test duplicates',()=>{
  const s=createSession('dense',tasks[0],'projection',8);
  for(let n=0;n<s.train.length;n++)expect(trainOne(s,.003)).toBe(true);
  expect(s.evaluation).not.toBeNull();const params=Array.from(s.model.parameters.values())[0].v.slice();
  expect(trainOne(s,.003)).toBe(false);
  while(s.evaluation)evaluationOne(s);
  expect(s.history).toHaveLength(1);
  expect(Array.from(s.model.parameters.values())[0].v).toEqual(params);
  expect(addSample(s,s.test[0],'train')).toBe(false);
});
const benchmarks:{id:TaskId;arch:Architecture;mode:DenseInput;count:number;epochs:number;threshold:number}[]=[
  {id:'basic',arch:'dense',mode:'projection',count:24,epochs:6,threshold:.70},
  {id:'shapes',arch:'cnn',mode:'pixels',count:24,epochs:6,threshold:.65},
  {id:'relation',arch:'transformer',mode:'pixels',count:32,epochs:8,threshold:.75},
];
describe('introductory experiments are feasible',()=>{
  for(const b of benchmarks)it(b.arch+' learns its default task on held-out examples',()=>{
    const task=tasks.find(t=>t.id===b.id)!,data=makeData(task,b.count),m=new Network(b.arch,task.labels.length,task.objective,42,b.mode);
    const score=()=>data.test.filter(e=>correct(m.predict(e.pixels),e.target,task.objective)).length/data.test.length;
    const start=performance.now(),before=score();
    for(let epoch=0;epoch<b.epochs;epoch++)for(const e of data.train)m.train(e);
    const after=score();
    console.log(b.arch+' '+b.id+': '+Math.round(before*100)+'% → '+Math.round(after*100)+'%; '+Math.round(performance.now()-start)+' ms');
    expect(after).toBeGreaterThanOrEqual(b.threshold);
    expect(after).toBeGreaterThan(before);
  },30000);
});

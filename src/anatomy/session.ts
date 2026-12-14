import { Network, correct, random } from '../studio/network';
import type { Architecture, DenseInput, Example } from '../studio/network';
import { makeData } from './data';
import type { Task } from './data';

export type Metric={epoch:number;trainLoss:number;testLoss:number;accuracy:number};
type Evaluation={index:number;hits:number;loss:number;epoch:number;trainLoss:number};
export type Session={
  arch:Architecture;task:Task;mode:DenseInput;count:number;model:Network;train:Example[];test:Example[];
  order:number[];rng:()=>number;cursor:number;steps:number;epoch:number;sum:number;remaining:number;
  evaluation:Evaluation|null;history:Metric[];last:Example|null;lastBefore:number;lastAfter:number;
  probe:number[];expected:number[]|null;
};
export function keyFor(arch:Architecture,task:Task,mode:DenseInput,count:number){return [arch,task.id,arch==='dense'?mode:'pixels',count].join(':');}
function shuffle(s:Session){
  s.order=Array.from({length:s.train.length},(_,i)=>i);
  for(let i=s.order.length-1;i>0;i--){const j=Math.floor(s.rng()*(i+1));[s.order[i],s.order[j]]=[s.order[j],s.order[i]];}
}
export function createSession(arch:Architecture,task:Task,mode:DenseInput,count:number):Session{
  const {train,test}=makeData(task,count),first=test[0];
  const s:Session={arch,task,mode,count,model:new Network(arch,task.labels.length,task.objective,42,mode),train,test,
    order:[],rng:random(995),cursor:0,steps:0,epoch:0,sum:0,remaining:0,evaluation:null,history:[],last:null,lastBefore:0,lastAfter:0,probe:first.pixels.slice(),expected:first.target.slice()};
  shuffle(s);return s;
}
export function trainOne(s:Session,rate:number){
  if(s.evaluation||!s.order.length)return false;
  const sample=s.train[s.order[s.cursor]];
  s.lastBefore=s.model.train(sample,rate);s.last=sample;s.sum+=s.lastBefore;s.steps++;s.cursor++;
  if(s.cursor===s.order.length){
    s.epoch++;s.evaluation={index:0,hits:0,loss:0,epoch:s.epoch,trainLoss:s.sum/s.order.length};
    s.cursor=0;s.sum=0;shuffle(s);
  }
  return true;
}
export function evaluationOne(s:Session){
  const e=s.evaluation;if(!e)return false;
  const example=s.test[e.index];if(example){const r=s.model.evaluate(example);e.hits+=Number(correct(r.scores,example.target,s.task.objective));e.loss+=r.loss;e.index++;}
  if(e.index>=s.test.length){s.history.push({epoch:e.epoch,trainLoss:e.trainLoss,testLoss:e.loss/Math.max(1,s.test.length),accuracy:e.hits/Math.max(1,s.test.length)});s.history=s.history.slice(-160);s.evaluation=null;}
  return true;
}
export function work(s:Session,rate:number,maxMs=12,maxItems=36){
  const begin=performance.now();let n=0,trained=false;
  do{
    if(s.evaluation)evaluationOne(s);
    else if(s.remaining>0){if(!trainOne(s,rate))break;trained=true;if(Number.isFinite(s.remaining))s.remaining--;}
    else break;
    n++;
  }while(n<maxItems&&performance.now()-begin<maxMs);
  if(trained&&s.last)s.lastAfter=s.model.loss(s.last);
}
export function addSample(s:Session,example:Example,split:'train'|'test'){
  if([...s.train,...s.test].some(e=>e.pixels.every((v,n)=>v===example.pixels[n])))return false;
  s[split].push({pixels:example.pixels.slice(),target:example.target.slice()});
  // Do not mix old and new denominators inside a single epoch.
  s.cursor=0;s.sum=0;s.evaluation=null;shuffle(s);if(split==='test')s.history=[];
  return true;
}
export function snapshot(s:Session){
  return {key:keyFor(s.arch,s.task,s.mode,s.count),task:s.task,arch:s.arch,mode:s.mode,image:s.probe.slice(),expected:s.expected?.slice()??null,
    inspection:s.model.inspect(s.probe),train:s.train.slice(),test:s.test.slice(),steps:s.steps,epoch:s.epoch,cursor:s.cursor,remaining:s.remaining,
    evaluating:!!s.evaluation,history:s.history.slice(),last:s.last,lastBefore:s.lastBefore,lastAfter:s.lastAfter};
}
export type View=ReturnType<typeof snapshot>;

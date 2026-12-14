import { chromium } from '../.browser-test/node_modules/playwright/index.mjs';
import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';

const browser=await chromium.launch({headless:true});
await mkdir('browser-screenshots',{recursive:true});
const errors=[];
const page=await browser.newPage({viewport:{width:1440,height:1000}});
page.on('pageerror',e=>errors.push(e.message));
const nav=page.getByRole('navigation',{name:'פרקי הלימוד'});
const start=()=>page.getByRole('button',{name:'התחל אימון רציף',exact:true});
const stop=()=>page.getByRole('button',{name:'עצור אימון',exact:true});
async function train(){
  await start().click();
  await page.waitForTimeout(850);
  await stop().click();
  const status=page.locator('.an-training [role=status]');
  const before=await status.innerText();
  assert(Number(before.match(/\d+/)?.[0])>0,'training should update the steps');
  await page.waitForTimeout(400);
  assert.equal(await status.innerText(),before,'stopping should stop updates');
}
async function diagram(){
  await page.locator('.an-diagram').waitFor();
  assert.equal(await page.locator('.an-task').count()>=7,true);
  assert.equal(await page.locator('.an-gallery').count(),2);
  assert(await page.locator('.an-gallery').first().locator('.an-strip button').count()>0);
  assert(await page.locator('.an-gallery').last().locator('.an-strip button').count()>0);
  const canvas=page.locator('.an-diagram');
  assert(await canvas.evaluate(c=>{const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;return d.some((v,i)=>i%4===0&&v<100);}));
}
try{
  await page.goto('http://127.0.0.1:4173/visual-neural-network/');
  await page.locator('.an-neuron-svg').waitFor();
  await train();
  await page.screenshot({path:'browser-screenshots/neuron.png',fullPage:true});
  for(const title of ['שני המתגים דולקים','לפחות מתג אחד דולק','בדיוק מתג אחד דולק']){
    await page.locator('.an-neuron-layout .an-rail button').filter({hasText:title}).click();
    assert.equal(await page.locator('.an-rule-example').count(),4);
    await page.locator('.an-rule-example').nth(1).click();
    assert.equal(await page.locator('.an-rule-example').nth(1).getAttribute('aria-pressed'),'true');
    await train();
  }
  await page.getByRole('heading',{name:'למה האימון לא מספיק?'}).waitFor();
  await page.screenshot({path:'browser-screenshots/neuron-rule.png',fullPage:true});
  for(const [name,key,focus,heading] of [
    ['Dense','dense','נוירון 1','בתוך נוירון 1'],
    ['CNN','cnn','מסנן 1','מסנן 1 על חלון אחד'],
    ['Transformer','transformer','חלק 1','חלק 1 אוסף מידע'],
  ]){
    await nav.getByRole('button',{name:new RegExp(name)}).click();
    await diagram();await train();
    await page.getByRole('button',{name:focus,exact:true}).click();
    await page.getByRole('heading',{name:heading,exact:true}).waitFor();
    await page.getByRole('button',{name:'כל הרשת',exact:true}).click();
    await page.locator('.an-gallery').last().locator('.an-strip button').first().click();
    await page.locator('.an-known').waitFor();
    await page.screenshot({path:'browser-screenshots/'+key+'.png',fullPage:true});
    await page.setViewportSize({width:390,height:844});
    await diagram();
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1),'mobile page overflows');
    await page.getByRole('button',{name:focus,exact:true}).click();
    await page.getByRole('heading',{name:heading,exact:true}).waitFor();
    await page.screenshot({path:'browser-screenshots/'+key+'-mobile.png',fullPage:true});
    await page.setViewportSize({width:1440,height:1000});
  }
  await nav.getByRole('button',{name:/Dense/}).click();
  await page.getByRole('button',{name:'ציור חדש',exact:true}).click();
  await page.locator('.an-drawing canvas').scrollIntoViewIfNeeded();
  const box=await page.locator('.an-drawing canvas').boundingBox();
  assert(box);
  await page.mouse.move(box.x+box.width*.25,box.y+box.height*.25);
  await page.mouse.down();await page.mouse.move(box.x+box.width*.75,box.y+box.height*.75,{steps:8});await page.mouse.up();
  assert(await page.locator('.an-drawing canvas').evaluate(c=>c.getContext('2d').getImageData(0,0,c.width,c.height).data.some((v,i)=>i%4===0&&v<100)));
  await page.locator('.an-labels').getByRole('button',{name:'א',exact:true}).click();
  await page.getByRole('button',{name:'הוסף לאימון',exact:true}).click();
  await page.getByText('הציור ייכלל באימון הבא.',{exact:true}).waitFor();
  assert.deepEqual(errors,[]);
  console.log('Browser smoke tests passed: four chapters, continuous training and stop, live diagrams, focus, mobile layout, drawing and labeling.');
}finally{await browser.close();}

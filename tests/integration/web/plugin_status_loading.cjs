// Drive the shipping tab and Studio lifecycles against delayed native visibility and replies.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const {fixture,Element} = require("./manager_role_models.cjs");
const settings = ["app-plugin.js", "app-forms.js", "app-settings.js", "app-settings-panels.js"].map(name =>
  fs.readFileSync(require("node:path").join(require("node:path").dirname(process.argv[3]), name), "utf8")).join("\n");
const tick = () => new Promise(setImmediate);

function box(url, folder=null) {
  const h = new Element({dataset:{pluginRead:url}});
  if (!folder) h.setAttribute("data-plugin-manager","");
  const disclosure = new Element();
  disclosure.open = false;
  const output = new Element(), message = new Element({dataset:{checking:"checking",stale:"stale",failed:"failed"}});
  let markup;
  Object.defineProperty(output, "innerHTML", {
    get: () => markup,
    set(html) {
      markup = html;
      if (folder) {
        output.children.delete("[data-plugin-folder-problem]");
        if (html === "missing folder") output.children.set("[data-plugin-folder-problem]", new Element());
        return;
      }
      const guide = new Element();
      guide.open = false;
      const summary = new Element();
      guide.children.set("summary", summary);
      output.children.set("[data-manager-plugin-guide]", guide);
    },
  });
  output.innerHTML = "waiting";
  h.children.set("[data-plugin-content]",output);
  h.children.set("[data-plugin-message]",message);
  h.isConnected = true;
  h.closest = () => folder ? {querySelector:selector=>selector === "[data-plugin-folder]" ? disclosure : folder} : null;
  return {h,output,message,disclosure};
}
function install(context, managerOnly = false) {
  const requests=[], visibility=[], intersections=[];
  let visible = true;
  context.AbortController=AbortController;
  context.kitshotView={visible:()=>visible,observe:fn=>{visibility.push(fn);fn(visible);}};
  context.fetch=(url,options)=>new Promise((resolve,reject)=>requests.push({
    url,options,reject,reply(html,status=200){resolve({ok:status===200,status,text:async()=>html});},
  }));
  context.IntersectionObserver=class {
    constructor(fn){this.fn=fn;intersections.push(this);}
    observe(target){this.target=target;}
    disconnect(){}
    show(on){this.fn([{target:this.target,isIntersecting:on}]);}
  };
  vm.runInContext(managerOnly ? fs.readFileSync(process.argv[3], "utf8") : settings, context);
  return {requests,intersections,visible(on){visible=on;visibility.forEach(fn=>fn(on));}};
}
async function system() {
  const document = new Element(), window = new Element();
  const nav = new Element(), folder=new Element();
  folder.value=folder.defaultValue="checked path"; folder.matches=()=>true;
  const target=box("/status",folder);
  const panels=["cutoffs","system"].map(name=>new Element({dataset:{tabPanel:name}}));
  panels[1].children.set("[data-plugin-read]",target.h);
  const links=panels.map(p=>{
    const el=new Element({dataset:{tab:p.dataset.tabPanel}});
    el.classList.toggle=()=>{}; el.closest=()=>el;return el;
  });
  nav.querySelectorAll=()=>links;
  nav.dataset.anchors=JSON.stringify({"portrait-plugin":"system"});
  document.children.set("[data-tab-pills]",nav);
  document.querySelectorAll=s=>s==="[data-tab-panel]"?panels:[];
  document.getElementById=()=>null;
  document.documentElement=new Element();
  const location={hash:"#tab-cutoffs"},history={pushState(_,__,hash){location.hash=hash;}};
  class FormData extends Map {
    constructor(form) { super(Object.entries(form.fields)); }
  }
  const {requests,visible}=install(vm.createContext({document,window,location,history,FormData}));
  const open=i=>nav.send("click",{target:links[i],preventDefault(){}});
  assert.equal(requests.length,0);
  open(1);assert.equal(requests.length,1);
  open(0);assert.ok(requests[0].options.signal.aborted);
  requests[0].reply("old");await tick();assert.equal(target.output.innerHTML,"waiting");
  location.hash="#portrait-plugin";window.send("hashchange");
  assert.equal(requests.length,2);
  document.activeElement=folder;folder.value="typed path";document.send("input",{target:folder});
  requests[1].reply("previous folder");await tick();
  assert.equal(folder.value,"typed path");assert.equal(document.activeElement,folder);
  assert.equal(target.message.textContent,"stale");assert.equal(target.output.innerHTML,"waiting");
  folder.value=folder.defaultValue;document.send("input",{target:folder});
  requests[2].reject(Error("offline"));await tick();assert.equal(target.message.textContent,"failed");
  const retry={closest:s=>s==="[data-plugin-read]"?target.h:retry};
  document.send("click",{target:retry,preventDefault(){}});
  assert.equal(requests[3].options.headers["X-Kitshot-Recheck"],"1");
  requests[3].reply("outdated",409);await tick();assert.equal(target.message.textContent,"stale");
  visible(false);visible(true);requests[4].reply("missing folder");await tick();
  assert.equal(target.disclosure.open,true);
  assert.equal(target.output.innerHTML,"missing folder");assert.equal(target.message.textContent,"");
  open(1);assert.equal(requests.length,5);

  const swaps = [];
  const recheck = () => document.send("click",{target:retry,preventDefault(){}});
  const button = new Element();
  button.focus = () => { document.activeElement = button; };
  document.createElement = () => {
    const preview = new Element();
    preview.children.set("[data-plugin-cancel]",new Element());
    preview.replaceWith = node => swaps.push(node);
    return preview;
  };
  async function eligible() {
    const form = new Element();
    form.isConnected = true;
    form.children.set("button",button);
    form.getAttribute = key => key === "action" ? "/preview" : null;
    form.fields = {csrf_token:"token",fm_install:"checked path",expected_root:"resolved",expected_version:"1.1.0"};
    form.replaceWith = node => swaps.push(node);
    target.output.children.set("form[data-plugin-install]",form);
    const status = requests.at(-1);
    assert.equal(status.url,"/status");
    status.reply("eligible");await tick();
    const review = requests.at(-1);
    assert.equal(form.hidden,true);
    assert.equal(review.url,"/preview");
    assert.equal(review.options.method,"POST");
    assert.equal(review.options.signal,status.options.signal);
    assert.equal(review.options.headers["X-Kitshot-Fragment"],"1");
    assert.equal(review.options.headers["X-CSRF-Token"],"token");
    assert.deepEqual(Object.fromEntries(review.options.body),{...form.fields,action:"install"});
    return {review,form};
  }
  recheck();
  for (const interrupt of [
    recheck,
    () => { open(0);open(1); },
    () => { visible(false);visible(true); },
    () => {
      folder.value="edited";document.send("input",{target:folder});
      folder.value=folder.defaultValue;document.send("input",{target:folder});
    },
  ]) {
    const {review}=await eligible();
    interrupt();assert.ok(review.options.signal.aborted);
    review.reply("previous review");await tick();
    assert.equal(swaps.length,0);
  }
  for (const [status,feedback] of [[409,"stale"],[503,"failed"]]) {
    const {review}=await eligible();
    review.reply("error",status);await tick();
    assert.equal(swaps.length,0);
    assert.equal(target.message.textContent,feedback);
    recheck();
  }
  // A changed value can also arrive without an input event (e.g. autofill).
  const pending=await eligible();
  folder.value="different folder";
  pending.review.reply("mismatched review");await tick();
  assert.equal(target.message.textContent,"stale");
  assert.equal(swaps.length,0);
  folder.value=folder.defaultValue;
  recheck();
  const {review,form}=await eligible();
  const count=requests.length;
  review.reply("fresh review");await tick();
  assert.equal(target.message.textContent,"");
  assert.equal(swaps[0].innerHTML,"fresh review");
  swaps[0].querySelector("[data-plugin-cancel]").send("click");
  assert.equal(swaps[1],form);
  assert.equal(form.hidden,false);
  assert.equal(document.activeElement,button);
  assert.equal(requests.length,count);
  assert.ok(requests.every(r=>r.url==="/status" || r.url==="/preview"));
}
async function manager() {
  let network, doc, page, replace;
  const original=box("/status?uid=1&career_id=1&selection=4");
  const next=box("/status?uid=2&career_id=2&selection=7");
  const p=fixture({installLive(api) {
    doc=api.document;page=api.page;
    replace=api.makeCard;
    page.querySelector("#manager-current").children.set("[data-plugin-read]",original.h);
    network=install(api.context, true);
  }});
  assert.equal(network.requests.length,0);
  network.intersections[0].show(true);
  assert.equal(network.requests.length,1);
  p.fields.appearance_prompt.value="unsaved Studio input";doc.activeElement=p.fields.appearance_prompt;
  const card=replace("animagine","unchanged");card.children.set("[data-plugin-read]",next.h);
  original.h.isConnected=false;page.children.set("#manager-current",card);doc.send("live:after");
  assert.ok(network.requests[0].options.signal.aborted);
  network.intersections.at(-1).show(true);
  const guide = next.output.querySelector("[data-manager-plugin-guide]");
  guide.open = true;
  network.requests[1].reply("new manager");network.requests[0].reply("old manager");await tick();
  assert.equal(next.output.innerHTML,"new manager");assert.equal(original.output.innerHTML,"waiting");
  assert.equal(next.output.querySelector("[data-manager-plugin-guide]").open, true);
  assert.equal(p.fields.appearance_prompt.value,"unsaved Studio input");assert.equal(doc.activeElement,p.fields.appearance_prompt);
  doc.send("live:after");assert.equal(network.requests.length,2);
}
(async()=>{await system();await manager();})().catch(e=>{console.error(e);process.exitCode=1;});

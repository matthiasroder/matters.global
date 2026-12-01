import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import vm from 'node:vm';
import * as cloudLayout from '../src/matters/web_assets/cloud-layout.js';
const { buildCloudLayout, buildDependencyLayout, projectConditionNodes, readableLabel } = cloudLayout;

const rendererSource = fs.readFileSync(new URL('../src/matters/web_assets/cloud-renderer.js', import.meta.url), 'utf8');

export function rendererHarness(source = rendererSource, options = {}) {
  const metrics = {attributes: 0, measurements: 0, hidden: 0, storage: 0, frames: 0, graphData: 0, reheats: 0};
  class Events {
    listeners = new Map();
    addEventListener(name, listener) {
      if (!this.listeners.has(name)) this.listeners.set(name, new Set());
      this.listeners.get(name).add(listener);
    }
    removeEventListener(name, listener) { this.listeners.get(name)?.delete(listener); }
    emit(name) { for (const listener of this.listeners.get(name) || []) listener(); }
  }
  class Element extends Events {
    children = []; className = ''; textContent = ''; style = {}; dataset = {};
    attributes = new Map(); _hidden = false;
    classList = {
      contains: name => this.className.split(' ').includes(name),
      add: name => { if (!this.classList.contains(name)) this.className += ` ${name}`; },
      remove: name => { this.className = this.className.split(' ').filter(value => value !== name).join(' '); },
      toggle: (name, enabled) => enabled ? this.classList.add(name) : this.classList.remove(name)
    };
    setAttribute(name, value) { metrics.attributes++; this.attributes.set(name, value); }
    getAttribute(name) { return this.attributes.get(name) ?? null; }
    get hidden() { return this._hidden; }
    set hidden(value) { metrics.hidden++; this._hidden = value; }
    get offsetWidth() { metrics.measurements++; return this.hidden ? 0 : 180; }
    get offsetHeight() { metrics.measurements++; return this.hidden ? 0 : 36; }
    append(...items) { this.children.push(...items); }
    replaceChildren(...items) { this.children = items; }
    querySelector() { return new Element(); }
    getBoundingClientRect() { return {width: 1000, height: 700}; }
  }
  class Vector {
    constructor(x = 0, y = 0, z = 500) { Object.assign(this, {x, y, z}); }
    clone() { return new Vector(this.x, this.y, this.z); }
    sub(point) { this.x -= point.x; this.y -= point.y; this.z -= point.z; return this; }
    normalize() { const d = Math.hypot(this.x, this.y, this.z) || 1; this.x /= d; this.y /= d; this.z /= d; return this; }
    set(x, y, z) { Object.assign(this, {x, y, z}); return this; }
    project() { this.x /= 1000; this.y /= 1000; this.z = 0; return this; }
    distanceTo(point) { return Math.hypot(this.x - point.x, this.y - point.y, this.z - point.z); }
  }
  const controls = new Events();
  controls.target = new Vector(0, 0, 0);
  controls.update = () => controls.emit('change');
  const camera = {position: new Vector(), fov: 50, far: 20000, updateProjectionMatrix() {}};
  let graph;
  function ForceGraph3D() {
    graph = new Proxy({
      controls: () => controls,
      renderer: () => ({setPixelRatio() {}}),
      camera: () => camera,
      cameraPosition(position, target) { Object.assign(camera.position, position); Object.assign(controls.target, target); return graph; }
    }, {
      get(target, key) {
        if (key in target) return target[key];
        return (...args) => {
          if (key === 'd3ReheatSimulation') { metrics.reheats++; return graph; }
          if (!args.length) return target[`_${key}`];
          if (key === 'graphData') metrics.graphData++;
          target[`_${key}`] = args[0]; return graph;
        };
      }
    });
    return graph;
  }
  const frames = new Map(); let nextFrame = 0, now = 0;
  const window = new Events(), fonts = new Events();
  const context = vm.createContext({
    ForceGraph3D, buildCloudLayout, buildDependencyLayout, projectConditionNodes, readableLabel,
    document: {createElement: () => new Element(), fonts}, window,
    ResizeObserver: class { constructor(listener) { this.listener = listener; } observe() {} disconnect() {} },
    localStorage: {getItem: () => null, setItem() { metrics.storage++; }},
    performance: {now: () => now},
    requestAnimationFrame(callback) { const id = ++nextFrame; frames.set(id, callback); return id; },
    cancelAnimationFrame(id) { frames.delete(id); }
  });
  vm.runInContext(source.replace(/^import .*;\n/gm, '').replace('export function createCloudRenderer', 'function createCloudRenderer'), context);
  const container = new Element();
  const renderer = context.createCloudRenderer({container, onSelect() {}, onError(error) { throw error; }, ...options});
  function advance(milliseconds = 16) {
    now += milliseconds;
    const callbacks = [...frames.values()]; frames.clear();
    for (const callback of callbacks) { metrics.frames++; callback(now); }
  }
  return {renderer, container, metrics, controls, camera, fonts, window, graph, advance, pending: () => frames.size};
}

const nodes = [
  {id: 'first_matter', resolved: false, actionable: true, prerequisites: [], dependents: ['second_matter']},
  {id: 'second_matter', resolved: false, actionable: false, prerequisites: ['first_matter'], dependents: []}
];
function model(patch = {}) {
  return {graphId: 'test', nodes, edges, selectedId: null, filterActive: false, ...patch};
}
const edges = [{source: 'first_matter', target: 'second_matter'}];
function settle(harness) { harness.advance(1000); harness.advance(1000); }

test('idle clouds stop scheduling label work after placement', () => {
  const h = rendererHarness();
  h.renderer.setModel(model()); h.renderer.setVisible(true); settle(h);
  const before = {...h.metrics};
  for (let i = 0; i < 60; i++) h.advance();
  assert.deepEqual(h.metrics, before);
  assert.equal(h.pending(), 0);
  h.renderer.destroy();
});

test('camera and hover changes reposition labels without measuring or rewriting metadata', () => {
  const h = rendererHarness();
  h.renderer.setModel(model()); h.renderer.setVisible(true); settle(h);
  const before = {...h.metrics};
  h.camera.position.x += 25; h.controls.emit('change'); h.advance();
  h.graph._onNodeHover(nodes[0]); h.advance();
  assert.equal(h.metrics.frames, before.frames + 2);
  assert.equal(h.metrics.measurements, before.measurements);
  assert.equal(h.metrics.attributes, before.attributes);
  assert.equal(h.pending(), 0);
  h.renderer.destroy();
});

test('filters reuse payload topology and do not persist layout or touch label metadata', () => {
  const h = rendererHarness();
  h.renderer.setModel(model()); h.renderer.setVisible(true); settle(h);
  const before = {...h.metrics};
  // Payload arrays are reused by app.js for filter and selection changes.
  // A map trap proves this path never recalculates the topology signature.
  nodes.map = () => { throw new Error('unnecessary topology scan'); };
  try { h.renderer.setModel(model({filterActive: true, matchIds: ['first_matter']})); }
  finally { delete nodes.map; }
  h.advance();
  assert.equal(h.metrics.storage, before.storage);
  assert.equal(h.metrics.attributes, before.attributes);
  assert.equal(h.metrics.measurements, before.measurements);
  h.renderer.destroy();
});

test('camera animation finishes, refreshed text is measured, and fonts and resize invalidate measurements', () => {
  const h = rendererHarness();
  h.renderer.setModel(model()); h.renderer.setVisible(true); settle(h);
  const stored = h.metrics.storage;
  h.renderer.zoom(1.1); h.advance(30);
  assert.ok(h.pending() > 0);
  h.advance(200);
  assert.equal(h.pending(), 0);
  assert.equal(h.metrics.storage, stored + 1);
  const measured = h.metrics.measurements;
  h.renderer.setModel(model({nodes: nodes.map(node => ({...node, label: `changed ${node.id}`}))}));
  h.advance();
  assert.ok(h.metrics.measurements > measured);
  const beforeFonts = h.metrics.measurements;
  h.fonts.emit('loadingdone'); h.advance();
  assert.ok(h.metrics.measurements > beforeFonts);
  const beforeResize = h.metrics.measurements;
  h.window.emit('resize'); h.advance();
  assert.ok(h.metrics.measurements > beforeResize);
  h.renderer.setVisible(false);
  const hiddenFrames = h.metrics.frames;
  h.controls.emit('change'); h.advance();
  assert.equal(h.metrics.frames, hiddenFrames);
  h.renderer.setVisible(true); h.advance();
  assert.ok(h.metrics.frames > hiddenFrames);
  h.renderer.destroy();
  h.controls.emit('change'); h.fonts.emit('loadingdone'); h.window.emit('resize');
  assert.equal(h.pending(), 0);
});

test('dependency mode freezes canonical coordinates through status, filters, selection and Focus roundtrips', () => {
  const allNodes = [
    {id:'goal',resolved:false,actionable:true,prerequisites:[],dependents:['design','review']},
    {id:'design',resolved:false,actionable:false,prerequisites:['goal'],dependents:['release']},
    {id:'review',resolved:false,actionable:false,prerequisites:['goal'],dependents:['release']},
    {id:'release',resolved:false,actionable:false,prerequisites:['design','review'],dependents:[]}
  ];
  const allEdges = [
    {source:'goal',target:'design'}, {source:'goal',target:'review'},
    {source:'design',target:'release'}, {source:'review',target:'release'}
  ];
  const h = rendererHarness(rendererSource, {minimal:true,persist:false,layoutMode:'dependencies'});
  const full = {graphId:'dependency-example',nodes:allNodes,edges:allEdges,
    layoutNodes:allNodes,layoutEdges:allEdges,selectedId:null,filterActive:false,matchIds:[]};
  const coordinates = () => Object.fromEntries(h.graph._graphData.nodes.map(node=>[
    node.id, Object.fromEntries(['x','y','z','fx','fy','fz'].map(axis=>[axis,node[axis]]))
  ]));
  h.renderer.setModel(full);h.renderer.setVisible(true);settle(h);
  const original = coordinates();
  for (const point of Object.values(original)) {
    assert.ok(Object.values(point).every(Number.isFinite));
    for (const axis of ['x','y','z']) assert.equal(point[axis],point['f'+axis],'A visible node was not fixed');
    assert.ok(Math.abs(point.z)<=6.000001,'Dependency depth exceeded the reviewed shallow bound');
  }
  for (const edge of allEdges) assert.ok(original[edge.source].y>original[edge.target].y,'A prerequisite was not above its dependent');
  const radius = h.graph._nodeRelSize;
  assert.ok(Number.isFinite(radius)&&radius>0);
  assert.equal(h.graph._nodeVal,1);
  const changedNodes = allNodes.map(node=>({...node,resolved:node.id==='goal',actionable:node.id==='design'}));
  h.renderer.setModel({...full,nodes:changedNodes,layoutNodes:changedNodes});settle(h);
  assert.deepEqual(coordinates(),original,'A condition/status refresh moved existing matters');
  assert.equal(h.graph._nodeRelSize,radius,'Status changes resized matter spheres');
  h.renderer.setModel({...full,filterActive:true,matchIds:['design']});settle(h);
  assert.deepEqual(coordinates(),original,'Search/status filtering moved matters');
  h.renderer.setModel({...full,selectedId:'design',ancestorIds:['goal'],directDependentIds:['release']});settle(h);
  assert.deepEqual(coordinates(),original,'Selecting a matter moved its graph coordinates');
  assert.equal(h.graph._nodeRelSize,radius,'Selection resized matter spheres');
  const focusIds = new Set(['goal','design','release']);
  h.renderer.setModel({...full,nodes:allNodes.filter(node=>focusIds.has(node.id)),
    edges:allEdges.filter(edge=>focusIds.has(edge.source)&&focusIds.has(edge.target)),
    selectedId:'design',ancestorIds:['goal'],directDependentIds:['release']});settle(h);
  for (const [id, point] of Object.entries(coordinates())) assert.deepEqual(point,original[id],'Focus recomputed a partial-graph layout');
  h.renderer.setModel({...full,nodes:[...allNodes].reverse(),edges:[...allEdges].reverse(),
    layoutNodes:[...allNodes].reverse(),layoutEdges:[...allEdges].reverse()});settle(h);
  assert.deepEqual(coordinates(),original,'Overview did not restore the same canonical coordinates');
  assert.equal(h.metrics.storage,0,'Hosted dependency rendering persisted graph data');
  h.renderer.destroy();
});

test('wide dependency layouts fit within usable orbit distance and camera far plane', () => {
  const leaves = Array.from({length:300},(_,index)=>({id:`branch_${index}`,prerequisites:['root'],dependents:[]}));
  const allNodes = [{id:'root',prerequisites:[],dependents:leaves.map(node=>node.id)},...leaves];
  const allEdges = leaves.map(node=>({source:'root',target:node.id}));
  const h = rendererHarness(rendererSource,{minimal:true,persist:false,layoutMode:'dependencies'});
  h.renderer.setModel({graphId:'wide-example',nodes:allNodes,edges:allEdges,layoutNodes:allNodes,layoutEdges:allEdges});
  h.renderer.setVisible(true);settle(h);
  const distance = h.camera.position.distanceTo(h.controls.target);
  const sceneRadius = Math.max(...h.graph._graphData.nodes.map(node=>Math.hypot(node.x-h.controls.target.x,node.y-h.controls.target.y,node.z-h.controls.target.z)));
  assert.ok(distance>8000,'Fixture did not exercise the former orbit-distance limit');
  assert.ok(h.controls.maxDistance>=distance,'Orbit controls would snap the fitted camera inside a wide graph');
  assert.ok(h.camera.far>distance+sceneRadius,'The far plane would clip an otherwise correctly fitted scene');
  h.renderer.destroy();
});

const plain = value => JSON.parse(JSON.stringify(value));
const graphPoints = harness => Object.fromEntries(harness.graph._graphData.nodes.map(node=>[
  node.id,Object.fromEntries(['x','y','z','fx','fy','fz'].map(axis=>[axis,node[axis]]))
]));
function finishControlledSdkRun(harness) {
  // Only unit-test SDK callback/cache mechanics here. Genuine D3 movement is
  // independently observed in the native WebGL tests, without supplied poses.
  harness.graph._graphData.nodes.forEach((node,index)=>Object.assign(node,{x:index*73,y:index?-41*index:0,z:index*97}));
  harness.graph._onEngineTick();
  harness.graph._onEngineStop();
  settle(harness);
}

test('force Overview and spatial Focus share canonical poses and restore separate cameras', () => {
  const options={minimal:true,persist:false,layoutMode:'explore'};
  const h=rendererHarness(rendererSource,options);
  const full=model({layoutNodes:nodes,layoutEdges:edges,viewMode:'overview'});
  h.renderer.setModel(full);h.renderer.setVisible(true);
  assert.ok(h.graph._graphData.nodes.every(node=>node.fx===undefined),'Overview was pre-pinned instead of delegated to D3');
  const obsoleteOverviewStop=h.graph._onEngineStop;
  finishControlledSdkRun(h);
  const overview=graphPoints(h),overviewCamera={position:{x:140,y:80,z:900},target:{x:20,y:-10,z:30}};
  h.renderer.setCamera(overviewCamera);
  const calls=h.metrics.graphData,reheats=h.metrics.reheats;
  h.renderer.setModel({...full,nodes:nodes.map(node=>({...node,resolved:true})),selectedId:'second_matter'});
  h.renderer.setModel({...full,selectedId:'second_matter',filterActive:true,matchIds:['second_matter']});
  assert.equal(h.metrics.graphData,calls,'Status, selection or filtering rebuilt the force data');
  assert.equal(h.metrics.reheats,reheats);
  assert.deepEqual(graphPoints(h),overview);
  const focus={...full,viewMode:'focus',selectedId:'second_matter'};
  h.renderer.setModel(focus);settle(h);
  const focused=graphPoints(h),focusCamera={position:{x:50,y:60,z:1400},target:{x:1,y:2,z:3}};
  assert.deepEqual(focused,overview,'Focus replaced settled spatial positions with a different layout');
  assert.ok(Object.values(focused).some(node=>Math.abs(node.z)>6),'Fixture failed to distinguish spatial Focus from a shallow plane');
  assert.equal(h.metrics.reheats,reheats,'Focus reheated the canonical force layout');
  h.renderer.setCamera(focusCamera);
  obsoleteOverviewStop();
  h.renderer.setModel({...full,selectedId:'second_matter'});settle(h);
  assert.deepEqual(graphPoints(h),overview,'A late engine-stop callback replaced the cached Overview with Focus coordinates');
  assert.deepEqual(plain(h.renderer.getCamera()),overviewCamera);
  h.renderer.setModel(focus);settle(h);
  assert.deepEqual(graphPoints(h),focused);assert.deepEqual(plain(h.renderer.getCamera()),focusCamera);
  const captured=plain(h.renderer.getViewState());
  h.renderer.destroy();
  const restored=rendererHarness(rendererSource,{...options,initialViews:captured});
  restored.renderer.setModel({...full,selectedId:'second_matter'});restored.renderer.setVisible(true);settle(restored);
  assert.deepEqual(graphPoints(restored),overview,'Graph navigation lost its captured Overview');
  assert.deepEqual(plain(restored.renderer.getCamera()),overviewCamera);
  assert.equal(restored.graph._cooldownTicks,0,'A captured graph unnecessarily restarted physics');
  assert.equal(restored.metrics.storage,0);
  restored.renderer.destroy();
});

test('obsolete force callbacks cannot stop another graph or repopulate a destroyed renderer', () => {
  const h=rendererHarness(rendererSource,{minimal:true,persist:false,layoutMode:'explore'});
  h.renderer.setModel(model({viewMode:'overview'}));h.renderer.setVisible(true);
  const oldTick=h.graph._onEngineTick,oldStop=h.graph._onEngineStop;
  const otherNodes=[{id:'other_a'},{id:'other_b'}],otherEdges=[{source:'other_a',target:'other_b'}];
  h.renderer.setModel({graphId:'another-example',nodes:otherNodes,edges:otherEdges,viewMode:'overview'});
  const live=h.graph._graphData.nodes;
  oldTick();oldStop();
  assert.equal(h.graph._graphData.nodes,live);
  assert.ok(live.every(node=>node.fx===undefined),'An obsolete graph callback froze a new graph run');
  finishControlledSdkRun(h);
  const newStop=h.graph._onEngineStop;
  h.renderer.destroy();newStop();oldStop();oldTick();
  assert.equal(h.container.children.length,0);
  assert.equal(h.graph._graphData.nodes.length,0);
  assert.equal(h.renderer.getViewState(),null);
  assert.equal(h.pending(),0);
});

test('a filter update before SDK warmup cannot discard the pending fit and freeze', () => {
  const h=rendererHarness(rendererSource,{minimal:true,persist:false,layoutMode:'explore'});
  const full=model({viewMode:'overview'});
  h.renderer.setModel(full);h.renderer.setVisible(true);
  const pending=h.graph._graphData.nodes,stop=h.graph._onEngineStop;
  assert.ok(pending.every(node=>node.x===undefined),'Fixture did not precede SDK warmup');
  h.renderer.resetCamera();
  assert.ok(Object.values(plain(h.renderer.getCamera()).position).every(Number.isFinite),'An early Reset view introduced a NaN camera');
  h.renderer.setModel({...full,filterActive:true,matchIds:['second_matter']});
  pending.forEach((node,index)=>Object.assign(node,{x:index*80,y:index*20,z:index*45}));
  stop();settle(h);
  for(const node of pending)for(const axis of ['x','y','z'])assert.equal(node['f'+axis],node[axis],'An early metadata update discarded the guarded warmup completion');
  h.renderer.destroy();
});

for (const cold of [false,true]) test(`${cold?'cold':'pending'} Focus initializes full canonical force poses before showing a fixed subset`, () => {
  const h=rendererHarness(rendererSource,{minimal:true,persist:false,layoutMode:'explore'});
  const full=model({layoutNodes:nodes,layoutEdges:edges,viewMode:'overview'});
  if(!cold){h.renderer.setModel(full);h.renderer.setVisible(true);}
  const focus={...full,viewMode:'focus',nodes:[nodes[1]],edges:[],selectedId:'second_matter'};
  h.renderer.setModel(focus);h.renderer.setVisible(true);
  assert.deepEqual(h.graph._graphData.nodes.map(node=>node.id),nodes.map(node=>node.id),'Focus initialized a partial force graph');
  assert.ok(h.graph._graphData.nodes.every(node=>node.x===undefined&&node.fx===undefined),'Focus supplied flat fallback coordinates before SDK warmup');
  finishControlledSdkRun(h);
  assert.equal(h.container.dataset.viewMode,'focus');
  assert.deepEqual(graphPoints(h),{second_matter:{x:73,y:-41,z:97,fx:73,fy:-41,fz:97}});
  h.renderer.setModel({...full,selectedId:null});settle(h);
  assert.deepEqual(graphPoints(h),{
    first_matter:{x:0,y:0,z:0,fx:0,fy:0,fz:0},
    second_matter:{x:73,y:-41,z:97,fx:73,fy:-41,fz:97},
  },'Returning to Overview lost hidden canonical poses');
  assert.equal(h.metrics.reheats,0);
  h.renderer.destroy();
});

test('clearing an early Focus request prevents its deferred SDK stop from restoring Focus', () => {
  const h=rendererHarness(rendererSource,{minimal:true,persist:false,layoutMode:'explore'});
  const full=model({layoutNodes:nodes,layoutEdges:edges,viewMode:'overview'});
  h.renderer.setModel(full);h.renderer.setVisible(true);
  h.renderer.setModel({...full,viewMode:'focus',nodes:[nodes[1]],edges:[],selectedId:'second_matter'});
  const stop=h.graph._onEngineStop;
  h.renderer.setModel({...full,selectedId:null});
  finishControlledSdkRun(h);stop();settle(h);
  assert.equal(h.container.dataset.viewMode,'overview','A deferred Focus request survived clear selection');
  assert.equal(h.graph._graphData.nodes.length,2);
  assert.ok(Object.values(graphPoints(h)).every(node=>Object.values(node).every(Number.isFinite)));
  h.renderer.destroy();stop();settle(h);
  assert.equal(h.container.children.length,0);
});

test('optional condition nodes stay outside canonical poses and dispatch exact parent/index', () => {
  const picked=[],matterPicked=[];
  const h=rendererHarness(rendererSource,{minimal:true,persist:false,layoutMode:'explore',onConditionSelect:(id,index)=>picked.push([id,index]),onSelect:id=>matterPicked.push(id)});
  const actual=nodes.map((node,index)=>({...node,conditions:[{label:'Repeated condition',truth:index===0},{label:'Repeated condition',truth:index===1}]}));
  const full=model({nodes:actual,layoutNodes:actual,layoutEdges:edges,viewMode:'overview'});
  h.renderer.setModel(full);h.renderer.setVisible(true);finishControlledSdkRun(h);
  const matterPoints=()=>Object.fromEntries(h.graph._graphData.nodes.filter(node=>node.type!=='condition').map(node=>[node.id,{x:node.x,y:node.y,z:node.z,fx:node.fx,fy:node.fy,fz:node.fz}]));
  const before=matterPoints(),camera=plain(h.renderer.getCamera()),reheats=h.metrics.reheats;
  h.renderer.setModel({...full,showConditions:true});settle(h);
  const projected=h.graph._graphData,conditions=projected.nodes.filter(node=>node.type==='condition');
  assert.equal(conditions.length,4);assert.equal(projected.links.filter(edge=>edge.type==='ownership').length,4);
  assert.deepEqual(matterPoints(),before);assert.deepEqual(plain(h.renderer.getCamera()),camera);
  assert.equal(h.metrics.reheats,reheats);assert.equal(h.graph._cooldownTicks,0);
  const value=h.graph._nodeVal;
  assert.equal(typeof value,'function');
  assert.equal(value(projected.nodes.find(node=>node.type!=='condition')),1);
  for(const node of conditions)assert.ok(value(node)>0&&value(node)<1,'A condition sphere was not smaller than a matter');
  const length=h.graph._linkDirectionalArrowLength;
  for(const edge of projected.links)assert.equal(length(edge)===0,edge.type==='ownership','Ownership acquired a dependency arrow');
  projected.nodes.forEach((node,index)=>{node.index=index;}); // D3 reserves this field.
  const condition=conditions.find(node=>node.matterId==='second_matter'&&node.conditionIndex===1);
  h.graph._onNodeClick(condition);assert.deepEqual(picked,[['second_matter',1]]);assert.deepEqual(matterPicked,[]);
  const changed=actual.map(node=>({...node,conditions:node.conditions.map(condition=>({...condition,truth:!condition.truth}))}));
  h.renderer.setModel({...full,nodes:changed,layoutNodes:changed,showConditions:true});settle(h);
  assert.ok(h.graph._graphData.nodes.every((node,index)=>node.index===index),'Condition metadata refresh overwrote D3 reserved indexes');
  const button=h.container.children.find(node=>node.className==='cloud-labels').children.find(node=>node.dataset.nodeType==='condition'&&node.dataset.matterId==='first_matter'&&node.dataset.conditionIndex==='1');
  button.emit('click');assert.deepEqual(picked,[['second_matter',1],['first_matter',1]]);
  assert.deepEqual(Object.keys(h.renderer.getViewState().views.overview.points).sort(),actual.map(node=>node.id).sort(),'Display-only condition IDs leaked into the matter pose cache');
  h.renderer.setModel({...full,showConditions:false});settle(h);
  assert.equal(h.graph._graphData.nodes.length,2);assert.equal(h.graph._graphData.links.length,1);
  assert.deepEqual(matterPoints(),before);assert.deepEqual(plain(h.renderer.getCamera()),camera);
  h.renderer.destroy();
});

test('conditions switched on before SDK initialization are derived only from finite settled parent poses', () => {
  const actual=nodes.map(node=>({...node,conditions:[{label:'Deferred condition',truth:false}]}));
  const h=rendererHarness(rendererSource,{minimal:true,persist:false,layoutMode:'explore'});
  const full=model({nodes:actual,layoutNodes:actual,layoutEdges:edges,viewMode:'overview'});
  h.renderer.setModel(full);h.renderer.setVisible(true);
  h.renderer.setModel({...full,showConditions:true});
  assert.equal(h.graph._graphData.nodes.length,2,'Uninitialized satellites were supplied to the canonical D3 run');
  finishControlledSdkRun(h);
  const conditions=h.graph._graphData.nodes.filter(node=>node.type==='condition');
  assert.equal(conditions.length,2);
  for(const node of h.graph._graphData.nodes)for(const axis of ['x','y','z'])assert.ok(Number.isFinite(node[axis])&&node['f'+axis]===node[axis]);
  assert.ok(Object.values(plain(h.renderer.getCamera()).position).every(Number.isFinite));
  h.renderer.destroy();
});

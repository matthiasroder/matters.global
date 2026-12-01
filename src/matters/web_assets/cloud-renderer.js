import ForceGraph3D from './vendor/3d-force-graph.js';
import { buildCloudLayout, buildDependencyLayout, projectConditionNodes, readableLabel } from './cloud-layout.js?v=cloud-v1';

const COLORS = {actionable:'#76c8a3', blocked:'#efad86', resolved:'#869ba7', selected:'#fff0d4', edge:'#72888f'};

export function createCloudRenderer({container, onSelect, onConditionSelect=()=>{}, onError, reducedMotion=false, minimal=false, persist=true, layoutMode='topics', initialViews=null}) {
  const explore = layoutMode === 'explore';
  let dependencies = layoutMode === 'dependencies';
  const nodeRadius = dependencies ? 8 : minimal ? 8 : 5;
  let colors = minimal ? {actionable:'#438c64', blocked:'#bc8758', resolved:'#8eaaa0', selected:'#c2933e'} : COLORS;
  let edgeColor = minimal ? '#789783' : '#4b626c';
  let highlightedEdge = minimal ? '#54785c' : '#eed9b2';
  const stage = document.createElement('div');
  stage.className = 'cloud-stage';
  const labels = document.createElement('div');
  labels.className = 'cloud-labels';
  labels.setAttribute('aria-label', 'Matter neighborhoods');
  const hud = document.createElement('div');
  hud.className = 'cloud-hud';
  const caption = document.createElement('div');
  caption.className = 'cloud-caption';
  const title = document.createElement('strong');
  title.textContent = 'Your matters, in space';
  const counts = document.createElement('span');
  caption.append(title, counts);
  const legend = document.createElement('div');
  legend.className = 'cloud-legend';
  for (const status of ['actionable','blocked','resolved']) {
    const item = document.createElement('span');
    item.className = status;
    item.textContent = readableLabel(status);
    legend.append(item);
  }
  hud.append(caption,legend);
  const navigation = document.createElement('div');
  navigation.className = 'cloud-navigation';
  navigation.textContent = 'Drag to orbit · Scroll to zoom · Right-drag to pan';
  const fit = document.createElement('button');
  fit.type = 'button';
  fit.textContent = 'Whole cloud';
  navigation.append(fit);
  container.append(stage,labels);
  if (!minimal) container.append(hud,navigation);
  container.classList.add('cloud-view');

  let graph;
  try {
    graph = new ForceGraph3D(stage, {controlType:'orbit', rendererConfig:{antialias:true, alpha:true}});
    graph.backgroundColor(minimal ? '#fafcf9' : '#152126')
      .showNavInfo(false)
      .nodeRelSize(nodeRadius)
      .nodeVal(1)
      .nodeResolution(16)
      .nodeOpacity(1)
      .enableNodeDrag(false)
      .cooldownTicks(0)
      .linkDirectionalArrowLength(dependencies ? 11 : minimal ? 7 : 3)
      .linkDirectionalArrowRelPos(0.83)
      .linkOpacity(minimal ? 0.75 : 0.4);
  } catch (error) {
    graph?._destructor?.();
    graph?.renderer?.()?.forceContextLoss?.();
    container.replaceChildren();
    container.classList.remove('cloud-view');
    throw error;
  }
  const canvas = stage.querySelector('canvas');
  canvas.setAttribute('aria-label', 'Interactive 3D cloud. Drag to orbit, scroll to zoom. Use search to select any matter.');
  canvas.tabIndex = 0;
  canvas.addEventListener('webglcontextlost', contextLost);
  const controls = graph.controls();
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  controls.minDistance = dependencies ? 180 : 45;
  controls.maxDistance = 8000;
  if(explore){
    graph.forceEngine('d3').numDimensions(3).d3AlphaDecay(0.025).d3VelocityDecay(0.38);
    graph.d3Force('charge')?.strength?.(-90);
    graph.d3Force('link')?.distance?.(70);
    controls.minDistance=180;
  }
  graph.renderer().setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

  let graphNodes = [], nodeById = new Map();
  let matterNodes=[],displayEdges=[],requestedConditions=false,appliedConditions=false,conditionProjectionSig='',selectedCondition=null;
  let layout = {nodes:{},topics:{}};
  let storageKey = '', modelGraphId = null, signature = '', selection = null, hovered = null;
  let active = false, destroyed = false, frame = 0, width = 1, height = 1;
  let nodeLabels = new Map(), topicLabels = new Map();
  let emphasized = new Set(), filtering = false, matches = new Set();
  let modelNodes = null, modelEdges = null;
  let canonicalNodes = null, canonicalEdges = null, visibleSignature = '';
  let labelsDirty = true, animationUntil = 0, saveAfterAnimation = false;
  let exploreMode = null, exploreEpoch = 0, activeRun = null, keyboardMatter = null;
  let pendingFocus=null,focusRequest=0;
  let cameraInteraction=0;
  let views = {overview:{points:null,camera:null},focus:{camera:null,context:null}};
  const labelSizes = new Map();
  function spatialOverview() { return explore && exploreMode === 'overview'; }

  function isCondition(node){return node?.type==='condition';}
  function nodeText(node){return isCondition(node)?node.label:readableLabel(node.label||node.id);}
  function conditionSelected(node){return isCondition(node)&&selectedCondition?.matterId===node.matterId&&selectedCondition.index===node.conditionIndex;}
  function radiusFor(node){return nodeRadius*(isCondition(node)?0.42:1);}
  function selectNode(node){if(isCondition(node))onConditionSelect(node.matterId,node.conditionIndex);else onSelect(node?.id??null);}
  function status(node) { return isCondition(node)?node.truth?'met':'not met':node.resolved ? 'resolved' : node.actionable ? 'actionable' : 'blocked'; }
  function linkId(endpoint) { return typeof endpoint === 'object' ? endpoint.id : endpoint; }
  function nodeEmphasized(node) {
    if(isCondition(node))return nodeEmphasized({id:node.matterId});
    if (emphasized.size) return emphasized.has(node.id);
    return !filtering || matches.has(node.id);
  }
  function color(node) {
    if(isCondition(node)){
      if(conditionSelected(node))return colors.selected;
      if(!nodeEmphasized(node))return explore?'#25384d':minimal?'#d6dfd8':'#35484e';
      return node.truth?explore?'#67adff':'#367cbd':explore?'#ffa361':'#c87831';
    }
    if (node.id === selection) return colors.selected;
    return nodeEmphasized(node) ? colors[status(node)] : explore ? '#25384d' : minimal ? '#d6dfd8' : '#35484e';
  }
  function focusedLink(link) {
    if(link.type==='ownership')return linkId(link.source)===selection||conditionSelected(nodeById.get(linkId(link.target)));
    if ((dependencies || explore) && selection) return linkId(link.source) === selection || linkId(link.target) === selection;
    return emphasized.has(linkId(link.source)) && emphasized.has(linkId(link.target));
  }
  function linkColor(link) {
    if(link.type==='ownership')return explore?'#64778e':'#8c9dad';
    if (focusedLink(link)) return highlightedEdge;
    return explore && selection ? '#25384d' : dependencies && selection ? '#c5d0c7' : edgeColor;
  }
  function linkWidth(link) {
    if(link.type==='ownership')return explore?0.45:0.65;
    return explore ? focusedLink(link) ? 1.15 : 0.4 : focusedLink(link) ? dependencies ? 2.1 : minimal ? 1.8 : 0.9 : dependencies ? 1.4 : minimal ? 1.1 : 0.25;
  }
  graph.nodeColor(color)
    .linkColor(linkColor)
    .linkWidth(linkWidth)
    .linkDirectionalArrowColor(link => focusedLink(link) ? highlightedEdge : minimal ? '#78917d' : '#72888f')
    .nodeLabel(node => {
      if (dependencies || explore) return '';
      const element = document.createElement('div');
      element.className = 'cloud-tooltip';
      element.textContent = isCondition(node)?`Condition ${node.conditionIndex+1}: ${node.label} · ${status(node)}`:`${readableLabel(node.label || node.id)} · ${readableLabel(status(node))}`;
      return element;
    })
    .onNodeClick(selectNode)
    .onBackgroundClick(() => onSelect(null))
    .onNodeHover(node => {
      const nextHovered = node?.id || null;
      if (hovered !== nextHovered) { hovered = nextHovered; invalidateLabels(); }
    });

  function readSaved() {
    if (!persist || !storageKey) return {};
    try { return JSON.parse(localStorage.getItem(storageKey) || '{}') || {}; }
    catch { return {}; }
  }
  function save() {
    if (!persist || !storageKey || !graphNodes.length || destroyed) return;
    try { localStorage.setItem(storageKey, JSON.stringify({...layout,camera:getCamera()})); }
    catch { /* Storage may be disabled. The current scene remains usable. */ }
  }
  controls.addEventListener('end', save);
  controls.addEventListener('change', invalidateLabels);
  function cameraStarted(){cameraInteraction+=1;}
  controls.addEventListener('start',cameraStarted);

  function invalidateLabels() {
    labelsDirty = true;
    if (active && !destroyed && !frame) frame = requestAnimationFrame(renderLabels);
  }

  function moveCamera(position, target, duration) {
    graph.cameraPosition(position, target, duration);
    animationUntil = performance.now() + duration;
    saveAfterAnimation = true;
    invalidateLabels();
  }

  function finitePoints(nodes) {
    return nodes.length && nodes.every(node=>['x','y','z'].every(axis=>Number.isFinite(node[axis])));
  }
  function snapshotPoints() {
    return Object.fromEntries(graphNodes.filter(node=>!isCondition(node)).map(node=>[node.id,{x:node.x,y:node.y,z:node.z}]));
  }
  function conditionModel(next){
    requestedConditions=next.showConditions===true;
    selectedCondition=requestedConditions&&typeof next.selectedCondition?.matterId==='string'&&Number.isInteger(next.selectedCondition.index)
      &&next.selectedCondition.index>=0?next.selectedCondition:null;
  }
  function refreshConditions(force=false){
    if(!requestedConditions&&!appliedConditions)return;
    if(!finitePoints(matterNodes))return;
    freezeForce();
    if(activeRun)return;
    const positions=Object.fromEntries(matterNodes.map(node=>[node.id,node]));
    const projection=projectConditionNodes(matterNodes,displayEdges,positions,{showConditions:requestedConditions,matterIds:(canonicalNodes||matterNodes).map(node=>node.id)});
    const nextSig=JSON.stringify(projection.nodes.filter(isCondition).map(node=>node.id));
    if(force||appliedConditions!==requestedConditions||nextSig!==conditionProjectionSig){
      graphNodes=projection.nodes;nodeById=new Map(graphNodes.map(node=>[node.id,node]));
      graph.warmupTicks(0).cooldownTicks(0).nodeVal(requestedConditions?node=>isCondition(node)?0.42**3:1:1)
        .linkDirectionalArrowLength(link=>link.type==='ownership'?0:explore?4:dependencies?11:minimal?7:3);
      graph.graphData({nodes:graphNodes,links:projection.edges.map(edge=>({...edge,source:linkId(edge.source),target:linkId(edge.target)}))});
      buildLabels();conditionProjectionSig=nextSig;appliedConditions=requestedConditions;
    }else{
      for(const node of projection.nodes)if(isCondition(node))Object.assign(nodeById.get(node.id),node);
    }
    for(const node of graphNodes)updateLabelMetadata(node);
    invalidateLabels();
  }
  function currentRun(run) {
    return !destroyed&&activeRun===run&&run.epoch===exploreEpoch&&spatialOverview()
      &&graph.graphData().nodes===run.nodes;
  }
  function freezeForce() {
    const run=activeRun;
    if(!run)return;
    if(!finitePoints(run.nodes)){
      // The SDK initializes/warmups on a deferred digest. Retain its guarded
      // stop callback so an early interaction still freezes the real result.
      graph.cooldownTicks(0);
      return;
    }
    activeRun=null;
    graph.warmupTicks(0).cooldownTicks(0);
    for(const node of run.nodes){node.fx=node.x;node.fy=node.y;node.fz=node.z;node.vx=0;node.vy=0;node.vz=0;}
    views.overview.points=snapshotPoints();
    invalidateLabels();
  }
  function captureView() {
    if(!exploreMode)return;
    freezeForce();
    if(spatialOverview()&&finitePoints(graphNodes))views.overview.points=snapshotPoints();
    views[exploreMode].camera=getCamera();
    if(exploreMode==='focus')views.focus.context=`spatial:${visibleSignature}|${selection}`;
    animationUntil=0;saveAfterAnimation=false;
  }
  function getViewState() {
    if(!explore||destroyed)return null;
    captureView();
    return JSON.parse(JSON.stringify({graphId:modelGraphId,signature,views}));
  }
  function restoreViewCamera(camera) {
    if(!validCamera(camera))return false;
    const damping=controls.enableDamping;
    controls.enableDamping=false;
    controls.update();
    graph.cameraPosition(camera.position,camera.target,0);
    controls.update();
    controls.enableDamping=damping;
    animationUntil=0;saveAfterAnimation=false;
    invalidateLabels();
    return true;
  }
  function exploreTheme() {
    dependencies=false;
    container.dataset.viewMode=exploreMode;
    container.dataset.spatialTheme='dark';
    colors={actionable:'#68f4bb',blocked:'#ffac78',resolved:'#79a8ed',selected:'#fff1ad'};
    edgeColor='#607b96';highlightedEdge='#b8e3f7';
    graph.backgroundColor('#08121f').linkOpacity(0.45).linkDirectionalArrowLength(4);
  }
  function hasCanonicalPoints(points,nodes){return !nodes.length||Boolean(points&&nodes.every(node=>points[node.id]&&['x','y','z'].every(axis=>Number.isFinite(points[node.id][axis]))));}
  function resumePendingFocus(){
    if(!pendingFocus)return false;
    const epoch=exploreEpoch,ticket=focusRequest;
    requestAnimationFrame(()=>{
      if(destroyed||epoch!==exploreEpoch||ticket!==focusRequest||!pendingFocus)return;
      const next=pendingFocus;pendingFocus=null;setExploreModel(next,true);
    });
    return true;
  }
  function setExploreModel(next,internal=false) {
    if(!internal){focusRequest+=1;if(next.viewMode!=='focus')pendingFocus=null;}
    if(selection&&!next.selectedId){
      keyboardMatter=null;
      if(hovered===selection||nodeById.get(hovered)?.matterId===selection)hovered=null;
    }
    conditionModel(next);
    const nodes=Array.isArray(next.nodes)?next.nodes:[],edges=Array.isArray(next.edges)?next.edges:[];
    const allNodes=Array.isArray(next.layoutNodes)?next.layoutNodes:nodes;
    const allEdges=Array.isArray(next.layoutEdges)?next.layoutEdges:edges;
    const graphChanged=modelGraphId!==next.graphId;
    const mode=next.viewMode==='focus'?'focus':'overview';
    const modeChanged=exploreMode!==mode;
    const topology=(items,links)=>JSON.stringify([items.map(node=>node.id).sort(),links.map(edge=>[linkId(edge.source),linkId(edge.target)]).sort()]);
    const canonicalChanged=graphChanged||canonicalNodes!==allNodes||canonicalEdges!==allEdges;
    const nextSignature=canonicalChanged?topology(allNodes,allEdges):signature;
    const structuralChange=graphChanged||nextSignature!==signature;
    if(mode==='focus'){
      const points=structuralChange&&initialViews?.graphId===next.graphId&&initialViews.signature===nextSignature
        ?initialViews.views?.overview?.points:structuralChange?null:views.overview.points;
      if(!hasCanonicalPoints(points,allNodes)){
        pendingFocus=next;
        if(!structuralChange&&activeRun){
          freezeForce();
          if(!hasCanonicalPoints(views.overview.points,allNodes))return;
        }else{
          setExploreModel({...next,viewMode:'overview',nodes:allNodes,edges:allEdges},true);
          freezeForce();
          return;
        }
      }
      pendingFocus=null;
    }
    const payloadChanged=graphChanged||modelNodes!==nodes||modelEdges!==edges;
    const nextVisible=payloadChanged?topology(nodes,edges):visibleSignature;
    const selectionChanged=selection!==(next.selectedId||null);
    const contextChanged=mode==='focus'&&(selectionChanged||visibleSignature!==nextVisible);
    const nextMatches=new Set(next.matchIds||[]);
    const filterChanged=Boolean(filtering)!==Boolean(next.filterActive)||matches.size!==nextMatches.size||[...matches].some(id=>!nextMatches.has(id));
    if(structuralChange||modeChanged||contextChanged)captureView();
    else if(payloadChanged||selectionChanged||filterChanged)freezeForce();
    if(structuralChange){
      exploreEpoch+=1;activeRun=null;
      modelGraphId=next.graphId;signature=nextSignature;
      views={overview:{points:null,camera:null},focus:{camera:null,context:null}};
      if(initialViews?.graphId===modelGraphId&&initialViews.signature===signature&&initialViews.views?.overview&&initialViews.views?.focus){
        views=JSON.parse(JSON.stringify(initialViews.views));
      }
      initialViews=null;
    }
    canonicalNodes=allNodes;canonicalEdges=allEdges;modelNodes=nodes;modelEdges=edges;
    exploreMode=mode;
    selection=next.selectedId||null;
    emphasized=new Set(selection?[selection,...(next.ancestorIds||[]),...(next.directDependentIds||[])]:[]);
    filtering=Boolean(next.filterActive);matches=nextMatches;
    if(structuralChange||modeChanged)exploreTheme();
    const rebuild=structuralChange||modeChanged||visibleSignature!==nextVisible;
    if(rebuild){
      exploreEpoch+=1;activeRun=null;hovered=null;keyboardMatter=null;
      graph.warmupTicks(0).cooldownTicks(0);
      const points=views.overview.points||(!nodes.length?{}:null);
      const restore=points&&nodes.every(node=>points[node.id]&&['x','y','z'].every(axis=>Number.isFinite(points[node.id][axis])));
      graphNodes=nodes.map(node=>{
        const copy={...node};
        for(const key of ['x','y','z','fx','fy','fz','vx','vy','vz'])delete copy[key];
        if(restore){const point=points[node.id];Object.assign(copy,point,{fx:point.x,fy:point.y,fz:point.z});}
        return copy;
      });
      matterNodes=graphNodes;displayEdges=edges;appliedConditions=false;conditionProjectionSig='';
      nodeById=new Map(graphNodes.map(node=>[node.id,node]));
      if(!restore){
        const run={epoch:exploreEpoch,nodes:graphNodes,fitted:false,cameraVersion:cameraInteraction};
        activeRun=run;
        graph.warmupTicks(reducedMotion?180:80).cooldownTicks(reducedMotion?0:100).cooldownTime(2500);
        graph.onEngineTick(()=>{
          if(!currentRun(run))return;
          if(!run.fitted&&finitePoints(graphNodes)){resize();if(run.cameraVersion===cameraInteraction)resetCamera(false);run.fitted=true;}
          invalidateLabels();
        }).onEngineStop(()=>{
          if(!currentRun(run))return;
          if(!run.fitted&&finitePoints(graphNodes)){resize();if(run.cameraVersion===cameraInteraction)resetCamera(false);run.fitted=true;}
          freezeForce();
          if(resumePendingFocus())return;
          if(requestedConditions){
            const epoch=exploreEpoch;
            requestAnimationFrame(()=>{if(!destroyed&&epoch===exploreEpoch)refreshConditions(true);});
          }
        });
      }
      graph.graphData({nodes:graphNodes,links:edges.map(edge=>({source:linkId(edge.source),target:linkId(edge.target)}))});
      visibleSignature=nextVisible;buildLabels();resize();
      const camera=mode==='focus'&&views.focus.context!==`spatial:${nextVisible}|${selection}`?null:views[mode].camera;
      if(restore&&!restoreViewCamera(camera))resetCamera(false);
    }else if(payloadChanged){
      for(const node of nodes)Object.assign(nodeById.get(node.id),node);
    }
    for(const node of graphNodes)updateLabelMetadata(node);
    displayEdges=edges;
    refreshConditions(rebuild);
    graph.nodeColor(color).linkColor(linkColor).linkWidth(linkWidth).linkDirectionalArrowColor(linkColor);
    if(!rebuild&&contextChanged)resetCamera();
    invalidateLabels();
  }

  function setModel(next = {}) {
    if (destroyed) return;
    if (explore) { setExploreModel(next); return; }
    conditionModel(next);
    next = {...next, nodes: Array.isArray(next.nodes) ? next.nodes : [], edges: Array.isArray(next.edges) ? next.edges : []};
    const nextGraphId = typeof next.graphId === 'string' && next.graphId ? next.graphId : null;
    const graphChanged = modelGraphId !== nextGraphId;
    if (graphChanged) {
      save();
      modelGraphId = nextGraphId;
      storageKey = persist && nextGraphId ? `${dependencies?'matters-dependencies':'matters-cloud'}:v1:${nextGraphId}` : '';
      signature = ''; visibleSignature = ''; selection = null; hovered = null;
    }
    // Selection/filter updates reuse the payload arrays. Only a newly loaded
    // payload needs the topology comparison and node metadata refresh.
    const layoutNodes = dependencies && Array.isArray(next.layoutNodes) ? next.layoutNodes : next.nodes;
    const layoutEdges = dependencies && Array.isArray(next.layoutEdges) ? next.layoutEdges : next.edges;
    const canonicalChanged = graphChanged || canonicalNodes !== layoutNodes || canonicalEdges !== layoutEdges;
    const payloadChanged = graphChanged || modelNodes !== next.nodes || modelEdges !== next.edges;
    const topology = (nodes,edges) => JSON.stringify([nodes.map(n=>n.id).sort(),edges.map(e=>[linkId(e.source),linkId(e.target)]).sort()]);
    const nextSignature = canonicalChanged
      ? topology(layoutNodes,layoutEdges)
      : signature;
    const nextVisibleSignature = payloadChanged ? topology(next.nodes,next.edges) : visibleSignature;
    canonicalNodes = layoutNodes; canonicalEdges = layoutEdges;
    modelNodes = next.nodes; modelEdges = next.edges;
    const structuralChange = signature !== nextSignature;
    emphasized = new Set(next.derivedHighlightIds || []);
    if (!emphasized.size && next.selectedId) emphasized = new Set([next.selectedId,...(next.ancestorIds || []),...(next.directDependentIds || [])]);
    filtering = next.filterActive;
    matches = new Set(next.matchIds || []);
    const saved = graphChanged ? readSaved() : layout;
    if (structuralChange) {
      layout = dependencies ? buildDependencyLayout(layoutNodes,layoutEdges,saved) : buildCloudLayout(layoutNodes,saved);
      signature = nextSignature;
    }
    if (structuralChange || visibleSignature !== nextVisibleSignature) {
      graphNodes = next.nodes.map(node => {
        const point = layout.nodes[node.id];
        return {...node,...point,fx:point.x,fy:point.y,fz:point.z};
      });
      matterNodes=graphNodes;displayEdges=next.edges;appliedConditions=false;conditionProjectionSig='';
      nodeById = new Map(graphNodes.map(node=>[node.id,node]));
      const graphLinks = next.edges.map(edge=>({...edge}));
      graph.graphData({nodes:graphNodes,links:graphLinks});
      visibleSignature = nextVisibleSignature;
      buildLabels();
      if (graphChanged) {
        resize();
        if (validCamera(saved.camera)) setCamera(saved.camera);
        else resetCamera(false);
      }
    } else if (payloadChanged) {
      for (const node of next.nodes) Object.assign(nodeById.get(node.id), node);
    }
    const previous = selection;
    selection = next.selectedId || null;
    for (const node of graphNodes) updateLabelMetadata(node);
    graph.nodeColor(color).linkColor(linkColor)
      .linkWidth(linkWidth)
      .linkDirectionalArrowColor(link=>focusedLink(link)?highlightedEdge:minimal?'#78917d':'#72888f');
    if (structuralChange) counts.textContent = `${next.nodes.length} matters · ${Object.keys(layout.topics || {}).length} neighborhoods`;
    if (selection && selection !== previous && !graphChanged) {
      const related=graphNodes.filter(node=>emphasized.has(node.id));
      const points=related.length ? related : [nodeById.get(selection)].filter(Boolean);
      if(points.length)framePoints(points);
    }
    if (structuralChange) save();
    displayEdges=next.edges;refreshConditions(structuralChange);
    invalidateLabels();
  }

  function buildLabels() {
    labels.replaceChildren();
    nodeLabels = new Map(); topicLabels = new Map();
    labelSizes.clear();
    for (const node of graphNodes) {
      const button = document.createElement('button');
      button.type = 'button'; button.className = 'cloud-node-label';
      button.textContent = nodeText(node);
      button.dataset.nodeType=isCondition(node)?'condition':'matter';button.dataset.nodeId=node.id;
      button.dataset.matterId = isCondition(node)?node.matterId:node.id;
      if(isCondition(node))button.dataset.conditionIndex=String(node.conditionIndex);
      if(spatialOverview())button.hidden=true;
      button.addEventListener('click',()=>selectNode(node));
      labels.append(button); nodeLabels.set(node.id,button);
    }
    for (const [topic,point] of minimal || dependencies ? [] : Object.entries(layout.topics)) {
      const button=document.createElement('button');
      button.type='button'; button.className='cloud-topic-label';
      button.textContent=readableLabel(topic);
      button.dataset.topic=topic;
      button.addEventListener('click',()=>flyTo(point,350));
      labels.append(button); topicLabels.set(topic,button);
    }
  }

  function updateLabelMetadata(node) {
    const element = nodeLabels.get(node.id);
    const text = nodeText(node), nodeStatus = status(node);
    if (element.textContent !== text) { element.textContent = text; labelSizes.delete(element); }
    const selected = isCondition(node)?conditionSelected(node):node.id === selection;
    if (element.classList.contains('selected') !== selected) element.classList.toggle('selected', selected);
    if (element.dataset.status !== nodeStatus) element.dataset.status = nodeStatus;
    if(isCondition(node))element.dataset.conditionTruth=String(node.truth);
    const aria = isCondition(node)?`Condition ${node.conditionIndex+1} for ${readableLabel(node.matterId)}: ${text}, ${nodeStatus}`:`${text}, ${nodeStatus}`;
    if (element.getAttribute('aria-label') !== aria) element.setAttribute('aria-label', aria);
  }

  function validCamera(camera) {
    return camera && ['position','target'].every(part=>camera[part] && ['x','y','z'].every(axis=>Number.isFinite(camera[part][axis]) && Math.abs(camera[part][axis])<100000));
  }
  function getCamera() {
    const position=graph.camera().position,target=controls.target;
    return {position:{x:position.x,y:position.y,z:position.z},target:{x:target.x,y:target.y,z:target.z}};
  }
  function setCamera(camera) {
    if (destroyed || !validCamera(camera)) return;
    moveCamera(camera.position,camera.target,0);
    controls.update();
  }
  function flyTo(point,distance=450) {
    if (!point) return;
    const direction=graph.camera().position.clone().sub(controls.target).normalize();
    moveCamera({x:point.x+direction.x*distance,y:point.y+direction.y*distance,z:point.z+direction.z*distance},point,reducedMotion?0:650);
  }
  function resetCamera(animate=true) {
    if (destroyed || !finitePoints(graphNodes)) return;
    if(explore&&animate)freezeForce();
    framePoints(graphNodes,animate,dependencies);
  }
  function framePoints(points,animate=true,front=false) {
    const center={x:0,y:0,z:0};
    for(const axis of ['x','y','z'])center[axis]=(Math.min(...points.map(n=>n[axis]))+Math.max(...points.map(n=>n[axis])))/2;
    const radius=Math.max(100,...points.map(n=>Math.hypot(n.x-center.x,n.y-center.y,n.z-center.z)));
    const direction=front ? graph.camera().position.clone().set(0.025,0.04,1).normalize() : graph.camera().position.clone().sub(controls.target).normalize();
    let distance=radius/Math.sin(graph.camera().fov*Math.PI/360)*Math.max(1,height/width)*1.18;
    if(minimal){
      // Fit the current viewing plane rather than a sphere around its depth.
      // A deep layout otherwise becomes a tiny cluster on portrait screens.
      const length=Math.hypot(direction.z,direction.x);
      const right=length>0.00001?{x:direction.z/length,y:0,z:-direction.x/length}:{x:1,y:0,z:0};
      const up={x:direction.y*right.z,y:direction.z*right.x-direction.x*right.z,z:-direction.y*right.x};
      const vertical=Math.tan(graph.camera().fov*Math.PI/360)*Math.max(0.5,(height-64)/height);
      const horizontal=vertical*(width/height)*Math.max(0.5,(width-64)/width);
      const dot=(point,axis)=>(point.x-center.x)*axis.x+(point.y-center.y)*axis.y+(point.z-center.z)*axis.z;
      const screenRadius=explore?12:7;
      const minimum=dependencies||explore?Math.max(420,height*nodeRadius/(2*Math.tan(graph.camera().fov*Math.PI/360)*screenRadius)):180;
      distance=Math.max(minimum,...points.map(point=>dot(point,direction)+Math.max(Math.abs(dot(point,right))/horizontal,Math.abs(dot(point,up))/vertical)+40));
    }
    if(dependencies||explore){
      controls.maxDistance=Math.max(controls.maxDistance,distance*2);
      const camera=graph.camera();
      camera.far=Math.max(camera.far||10000,controls.maxDistance+radius*3+1000);
      camera.updateProjectionMatrix?.();
    }
    moveCamera({x:center.x+distance*direction.x,y:center.y+distance*direction.y,z:center.z+distance*direction.z},center,animate&&!reducedMotion?650:0);
  }
  function zoom(factor) {
    if (destroyed || !Number.isFinite(factor) || factor <= 0) return;
    cameraInteraction+=1;
    const camera=getCamera(),target=camera.target;
    const position=Object.fromEntries(['x','y','z'].map(axis=>[axis,target[axis]+(camera.position[axis]-target[axis])/factor]));
    moveCamera(position,target,reducedMotion?0:180);
  }
  fit.addEventListener('click',()=>resetCamera());

  function project(point) {
    const vector=graph.camera().position.clone().set(point.x,point.y,point.z).project(graph.camera());
    return {x:(vector.x+1)*width/2,y:(1-vector.y)*height/2,visible:vector.z>-1&&vector.z<1};
  }
  function displayLabel(element,point,occupied,priority=false) {
    const measured=labelSizes.get(element);
    const p=project(point), w=Math.min(measured.width,width-24),h=measured.height;
    const x=Math.max(12,Math.min(width-w-12,p.x+9)),y=p.y-h/2;
    const bounds={x,y,w,h};
    const outside=!p.visible||p.x<0||p.x>width||y<(minimal?8:90)||y+h>height-(minimal?8:65);
    const collides=occupied.some(b=>x<b.x+b.w+5&&x+w+5>b.x&&y<b.y+b.h+4&&y+h+4>b.y);
    setHidden(element,outside||(!priority&&collides));
    if(!element.hidden){
      const transform=`translate(${x}px,${y}px)`;
      if(element.style.transform!==transform)element.style.transform=transform;
      occupied.push(bounds);
    }
  }
  function projectedSphere(node) {
    const center=project(node), corners=[];
    // Project the sphere's actual world-radius bounding box. Its projected
    // bounds conservatively contain the sphere through orbit and perspective.
    const radius=radiusFor(node);
    for(const x of [-radius,radius])for(const y of [-radius,radius])for(const z of [-radius,radius]){
      corners.push(project({x:node.x+x,y:node.y+y,z:node.z+z}));
    }
    const left=Math.min(...corners.map(point=>point.x))-1,right=Math.max(...corners.map(point=>point.x))+1;
    const top=Math.min(...corners.map(point=>point.y))-1,bottom=Math.max(...corners.map(point=>point.y))+1;
    return {...center,left,right,top,bottom,visible:center.visible&&right>=0&&left<=width&&bottom>=0&&top<=height};
  }
  function displayDependencyLabel(element,sphere,occupied,spheres,condition=false) {
    if(!sphere?.visible){setHidden(element,true);return;}
    const measured=labelSizes.get(element),w=measured.width,h=measured.height,gap=6;
    const candidates=[
      {x:sphere.right+gap,y:sphere.y-h/2},
      {x:sphere.left-gap-w,y:sphere.y-h/2},
      {x:sphere.x-w/2,y:sphere.top-gap-h},
      {x:sphere.x-w/2,y:sphere.bottom+gap},
      {x:sphere.right+gap,y:sphere.top-gap-h},
      {x:sphere.left-gap-w,y:sphere.top-gap-h},
      {x:sphere.right+gap,y:sphere.bottom+gap},
      {x:sphere.left-gap-w,y:sphere.bottom+gap}
    ];
    if(condition)for(const distance of [24,48,80,120,176]){
      candidates.push(
        {x:sphere.right+gap+distance,y:sphere.y-h/2},
        {x:sphere.left-gap-distance-w,y:sphere.y-h/2},
        {x:sphere.x-w/2,y:sphere.top-gap-distance-h},
        {x:sphere.x-w/2,y:sphere.bottom+gap+distance},
        {x:sphere.right+gap+distance,y:sphere.top-gap-distance-h},
        {x:sphere.left-gap-distance-w,y:sphere.top-gap-distance-h},
        {x:sphere.right+gap+distance,y:sphere.bottom+gap+distance},
        {x:sphere.left-gap-distance-w,y:sphere.bottom+gap+distance});
    }
    const overlaps=(a,b,padding)=>a.x<b.x+b.w+padding&&a.x+a.w+padding>b.x&&a.y<b.y+b.h+padding&&a.y+a.h+padding>b.y;
    const bounds=candidates.map(point=>({...point,w,h})).find(candidate=>
      candidate.x>=8&&candidate.y>=8&&candidate.x+w<=width-8&&candidate.y+h<=height-8
      &&!occupied.some(other=>overlaps(candidate,other,4))
      &&!spheres.some(other=>overlaps(candidate,{x:other.left,y:other.top,w:other.right-other.left,h:other.bottom-other.top},3)));
    setHidden(element,!bounds);
    if(bounds){
      const transform=`translate(${bounds.x}px,${bounds.y}px)`;
      if(element.style.transform!==transform)element.style.transform=transform;
      occupied.push(bounds);
    }
  }
  function setHidden(element, hidden) {
    if (element.hidden !== hidden) element.hidden = hidden;
  }
  function measureLabels(elements=[...nodeLabels.values(),...topicLabels.values()]) {
    const pending=elements.filter(element=>!labelSizes.has(element));
    // Separate writes from reads: hidden elements have zero dimensions. Reveal
    // every unmeasured label first, measure once, then place/hide all labels
    // before this frame is painted.
    for(const element of pending)setHidden(element,false);
    for(const element of pending)labelSizes.set(element,{width:element.offsetWidth||170,height:element.offsetHeight||36});
  }
  function renderLabels(now=performance.now()) {
    frame=0;
    if(destroyed||!active)return;
    if(!labelsDirty&&now>animationUntil&&!saveAfterAnimation)return;
    labelsDirty=false;
    const contextual=spatialOverview()?graphNodes.filter(node=>node.id===selection||conditionSelected(node)||node.id===hovered||node.id===keyboardMatter||(filtering&&matches.has(isCondition(node)?node.matterId:node.id))):graphNodes;
    if(spatialOverview()){
      const wanted=new Set(contextual.map(node=>node.id));
      for(const [id,element] of nodeLabels)if(!wanted.has(id))setHidden(element,true);
      measureLabels(contextual.map(node=>nodeLabels.get(node.id)));
    }else measureLabels();
    const occupied=[];
    const sphereById=(dependencies||explore)&&contextual.length?new Map(graphNodes.map(node=>[node.id,projectedSphere(node)])):null;
    const spheres=sphereById?[...sphereById.values()].filter(sphere=>sphere.visible):[];
    const camera=graph.camera().position;
    const selected=nodeById.get(selection);
    const ranked=[...contextual].sort((a,b)=>{
      const score=n=>n.id===selection||conditionSelected(n)?10000:n.id===hovered||n.id===keyboardMatter?9000:emphasized.has(n.id)?5000:0;
      return score(b)-score(a)||camera.distanceTo(a)-camera.distanceTo(b);
    });
    for(const node of ranked){
      const element=nodeLabels.get(node.id);
      const important=node.id===selection||conditionSelected(node)||node.id===hovered||node.id===keyboardMatter;
      const nearby=camera.distanceTo(node)<750;
      const show=important||(nodeEmphasized(node)&&(minimal||nearby||emphasized.has(node.id)||filtering));
      if(show&&(dependencies||explore))displayDependencyLabel(element,sphereById.get(node.id),occupied,spheres,isCondition(node));
      else if(show)displayLabel(element,node,occupied,important);
      else setHidden(element,true);
    }
    for(const [topic,element] of topicLabels){
      const point=layout.topics[topic];
      const hidden=Boolean(selected&&selected.topic!==topic)||filtering;
      if(hidden)setHidden(element,true);
      else displayLabel(element,{...point,y:point.y+115},occupied);
    }
    if(now<animationUntil)frame=requestAnimationFrame(renderLabels);
    else if(saveAfterAnimation){saveAfterAnimation=false;save();}
  }
  function keyboardNavigation(event){
    if(!explore||!graphNodes.length)return;
    if(['ArrowRight','ArrowDown','ArrowLeft','ArrowUp'].includes(event.key)){
      event.preventDefault();freezeForce();
      const ids=graphNodes.map(node=>node.id).sort();
      const current=ids.indexOf(keyboardMatter||selection);
      const direction=['ArrowLeft','ArrowUp'].includes(event.key)?-1:1;
      keyboardMatter=ids[(current+direction+ids.length)%ids.length];
      const id=keyboardMatter;
      invalidateLabels();
      requestAnimationFrame(()=>{if(!destroyed&&keyboardMatter===id&&!nodeLabels.get(id)?.hidden)nodeLabels.get(id)?.focus?.();});
    }else if(event.currentTarget===canvas&&['Enter',' '].includes(event.key)){
      event.preventDefault();freezeForce();selectNode(nodeById.get(keyboardMatter||selection)||graphNodes[0]);
    }
  }
  if(explore){
    canvas.setAttribute('aria-label','Interactive 3D graph. Drag to orbit, scroll to zoom. Use arrow keys to inspect matters and Enter to select.');
    canvas.addEventListener('keydown',keyboardNavigation);
    labels.addEventListener('keydown',keyboardNavigation);
  }
  function resize() {
    if (destroyed) return;
    const rect=container.getBoundingClientRect();
    if(!rect.width||!rect.height)return;
    width=rect.width;height=rect.height;
    labelSizes.clear();
    graph.width(width).height(height);
    invalidateLabels();
  }
  const observer=new ResizeObserver(resize);
  observer.observe(container);
  function setVisible(visible) {
    if (destroyed) return;
    if(active===visible)return;
    active=visible;
    cancelAnimationFrame(frame);
    frame=0;
    if(visible){resize();graph.resumeAnimation();invalidateLabels();}
    else {save();graph.pauseAnimation();}
  }
  function fontsChanged() { labelSizes.clear(); invalidateLabels(); }
  const fonts=document.fonts;
  fonts?.addEventListener?.('loadingdone',fontsChanged);
  fonts?.ready?.then(()=>{if(!destroyed)fontsChanged();});
  function contextLost(event) { event.preventDefault();if(!destroyed)onError(new Error('3D rendering was interrupted.')); }
  function destroy() {
    if (destroyed) return;
    save();destroyed=true;exploreEpoch+=1;activeRun=null;pendingFocus=null;focusRequest+=1;cancelAnimationFrame(frame);observer.disconnect();
    controls.removeEventListener('end',save);
    controls.removeEventListener('change',invalidateLabels);
    controls.removeEventListener('start',cameraStarted);
    canvas.removeEventListener('webglcontextlost',contextLost);
    canvas.removeEventListener('keydown',keyboardNavigation);
    labels.removeEventListener('keydown',keyboardNavigation);
    window.removeEventListener('pagehide',save);
    window.removeEventListener('resize',resize);
    fonts?.removeEventListener?.('loadingdone',fontsChanged);
    try {
      graph.pauseAnimation();
      graph.graphData({nodes:[],links:[]});
      graph._destructor();
    } finally {
      const graphics = graph.renderer();
      if (!graphics.getContext?.()?.isContextLost?.()) graphics.forceContextLoss?.();
      graphNodes=[];matterNodes=[];displayEdges=[];selectedCondition=null;nodeById.clear();nodeLabels.clear();topicLabels.clear();labelSizes.clear();
      modelNodes=null;modelEdges=null;canonicalNodes=null;canonicalEdges=null;storageKey='';modelGraphId=null;
      views={overview:{points:null,camera:null},focus:{camera:null,context:null}};
      delete container.dataset.viewMode;
      delete container.dataset.spatialTheme;
      container.replaceChildren();container.classList.remove('cloud-view');
    }
  }
  window.addEventListener('pagehide',save);
  window.addEventListener('resize',resize);
  graph.pauseAnimation();
  return {setModel,setVisible,resize,zoom,resetCamera,getCamera,setCamera,getViewState,destroy,cloud:true,explore};
}

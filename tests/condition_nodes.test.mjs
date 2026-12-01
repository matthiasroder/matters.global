import assert from 'node:assert/strict';
import test from 'node:test';
import * as layout from '../src/matters/web_assets/cloud-layout.js';

const label='<img src=x onerror="unsafe()"> & _literal_text_';
const parents=[
  {id:'first',conditions:[{label:'Repeated condition',truth:true},{label:'Repeated condition',truth:false},{label,truth:false}]},
  {id:'second',conditions:[{label:'Repeated condition',truth:false},{label:'Repeated condition',truth:true},{label,truth:false}]}
];
const dependencies=[{source:'first',target:'second'}];
const positions={first:{x:12,y:88,z:3},second:{x:-40,y:0,z:-2}};
const project=(nodes=parents,edges=dependencies,points=positions,options={showConditions:true})=>layout.projectConditionNodes(nodes,edges,points,options);
const conditions=result=>result.nodes.filter(node=>node.type==='condition');

test('condition projection is opt-in and never rewrites canonical matters or dependencies',()=>{
  const before=structuredClone({parents,dependencies,positions});
  const hidden=project(parents,dependencies,positions,{showConditions:false});
  assert.equal(hidden.nodes,parents);assert.equal(hidden.edges,dependencies);
  const visible=project();
  assert.equal(visible.nodes.length,8);assert.equal(visible.edges.length,7);
  for(let index=0;index<parents.length;index++)assert.equal(visible.nodes[index],parents[index]);
  assert.equal(visible.edges[0],dependencies[0]);
  assert.deepEqual({parents,dependencies,positions},before);
  const nodes=conditions(visible),ownership=visible.edges.filter(edge=>edge.type==='ownership');
  assert.equal(nodes.length,6);assert.equal(ownership.length,6);
  assert.equal(new Set(visible.nodes.map(node=>node.id)).size,visible.nodes.length);
  for(const node of nodes){
    assert.equal(Object.hasOwn(node,'index'),false,'Display metadata used the D3-reserved index field');
    const parent=parents.find(parent=>parent.id===node.matterId);
    assert.ok(parent&&Number.isInteger(node.conditionIndex));
    assert.equal(node.label,parent.conditions[node.conditionIndex].label);
    assert.equal(node.truth,parent.conditions[node.conditionIndex].truth);
    for(const axis of ['x','y','z']){
      assert.ok(Number.isFinite(node[axis]));assert.equal(node['f'+axis],node[axis]);assert.equal(node.position[axis],node[axis]);
    }
    const edge=ownership.find(edge=>edge.target===node.id);
    assert.ok(edge);assert.equal(edge.source,parent.id);assert.equal(edge.directed,false);
  }
});

test('condition identity uses parent plus zero-based index, not duplicate text or namespace-looking legacy IDs',()=>{
  const first=project(),firstCondition=conditions(first).find(node=>node.matterId==='first'&&node.conditionIndex===0);
  const legacy={id:firstCondition.id,conditions:[{label:'Repeated condition',truth:false}]};
  const special={id:'__proto__',conditions:[{label,truth:true}]};
  const points=Object.fromEntries([...Object.entries(positions),[legacy.id,{x:300,y:80,z:0}],['__proto__',{x:-300,y:80,z:0}]]);
  const result=project([...parents,legacy,special],dependencies,points);
  assert.equal(new Set(result.nodes.map(node=>node.id)).size,result.nodes.length,'A synthetic ID collided with preserved legacy graph data');
  const repeated=conditions(result).filter(node=>node.label==='Repeated condition');
  assert.equal(repeated.length,5);
  assert.equal(new Set(repeated.map(node=>node.id)).size,5);
  assert.deepEqual(new Set(conditions(result).filter(node=>node.matterId==='first').map(node=>node.conditionIndex)),new Set([0,1,2]));
  assert.equal(conditions(result).find(node=>node.matterId==='__proto__').label,label);
  assert.equal(Object.prototype.truth,undefined);
  const focused=project([parents[0]],[],points,{showConditions:true,matterIds:[...parents.map(node=>node.id),legacy.id,special.id]});
  assert.equal(conditions(focused).find(node=>node.conditionIndex===0).id,conditions(result).find(node=>node.matterId==='first'&&node.conditionIndex===0).id,'Focus changed an ID by omitting a reserved legacy matter');
});

test('unchanged condition projections survive toggles and context subsets without shuffling satellites',()=>{
  const full=project();
  const hidden=project(parents,dependencies,positions,{showConditions:false});
  assert.deepEqual(project(hidden.nodes,hidden.edges),full);
  const subset=project([parents[1]],[],positions);
  const point=node=>({id:node.id,matterId:node.matterId,index:node.conditionIndex,x:node.x,y:node.y,z:node.z});
  assert.deepEqual(conditions(subset).map(point),conditions(full).filter(node=>node.matterId==='second').map(point));
  const changed=project(parents.map(parent=>({...parent,conditions:parent.conditions.map(condition=>({...condition,truth:!condition.truth}))})));
  assert.deepEqual(conditions(changed).map(point),conditions(full).map(point),'Truth changes moved condition satellites');
  for(const node of conditions(changed))assert.notEqual(node.truth,conditions(full).find(old=>old.id===node.id).truth);
});

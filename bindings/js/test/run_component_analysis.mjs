import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {loadModule,mixedEffects,fanova,normalizeLoss} from '../dist/index.js';
await loadModule();
const fixture = JSON.parse(readFileSync(
    new URL("../../../parity/fixtures/diagnostic_statistics_v1.json", import.meta.url), "utf8",
)).normalize_loss;
const ratios = normalizeLoss(Float64Array.from(fixture.losses), Float64Array.from(fixture.baselines));
assert.deepEqual([...ratios], fixture.expected);
const maxError = Math.max(...ratios.map((value, i) => Math.abs(value - fixture.expected[i])));
console.log(`N4M_DIAGNOSTIC_DELTA model_selection.normalize_loss ${maxError}`);
assert.throws(() => normalizeLoss(Float64Array.of(1e308), Float64Array.of(1e-308)));
assert.throws(()=>normalizeLoss(new Float64Array([1]),new Float64Array([0])));
const data=[],groups=[],y=[];
for(let g=0;g<5;g++) for(let i=0;i<4;i++){
 const x=i-1.5;data.push(1,x);groups.push(BigInt(g));y.push(3+.75*x+g-2+[.1,-.1,-.1,.1][i]);
}
const matrix=(values,rows,cols)=>({data:new Float64Array(values),rows,cols});
const lmm=mixedEffects(matrix(data,20,2),matrix(y,20,1),{data:new BigInt64Array(groups),rows:20,cols:1});
if(lmm.reason==='mixed_effects_backend_not_compiled') assert.equal(lmm.state,'unavailable');
else{
 assert.equal(lmm.state,'ready',JSON.stringify(lmm));
 assert.equal(lmm.diagnostics.fit_state,0);
 assert.ok(Math.abs(lmm.beta[0]-3)<1e-7);assert.ok(Math.abs(lmm.beta[1]-.75)<1e-7);
 assert.ok(lmm.standard_errors[1]>0);assert.equal(lmm.variances.length,2);
 assert.deepEqual(lmm.nonfinite_diagnostics,{});
 // Duplicate fixed columns: null keeps the JSON-safe value, the additive map keeps the meaning.
 const dup=[];for(let i=0;i<20;i++) dup.push(data[2*i],data[2*i+1],data[2*i+1]);
 const refused=mixedEffects(matrix(dup,20,3),matrix(y,20,1),{data:new BigInt64Array(groups),rows:20,cols:1},{max_evaluations:500n});
 assert.equal(refused.reason,'fixed_rank');assert.equal(refused.diagnostics.condition_number,null);
 assert.deepEqual(refused.nonfinite_diagnostics,{objective:'NaN',log_likelihood:'NaN',condition_number:'Infinity'});
 assert.equal(Number(refused.nonfinite_diagnostics.condition_number),Infinity);
 assert.equal(refused.options.max_evaluations,500);assert.equal(JSON.stringify(refused).includes('NaN,'),false);
}
const xx=[],yy=[];for(let repeat=0;repeat<16;repeat++) for(const [a,b] of [[0,0],[0,1],[1,0],[1,1]]){xx.push(a,b);yy.push(a+2*b);}
const bounds=matrix([0,1,0,1],2,2),X=matrix(xx,64,2),types=new Uint32Array([2,2]);
const f=fanova(X,matrix(yy,64,1),types,bounds,{n_trees:12,min_samples_leaf:1,max_depth:4});
// Options resolve before the backend check: a bigint uint64 seed is exact and echoes losslessly.
assert.equal(fanova(X,matrix(yy,64,1),types,bounds,{seed:9007199254740993n}).options.seed,'9007199254740993');
if(f.reason==='fanova_backend_not_compiled') assert.equal(f.state,'unavailable');
else{
 assert.equal(f.state,'ready',JSON.stringify(f));
 assert.ok(f.diagnostics.mean_tree_variance>0);
 assert.ok(Number.isFinite(f.diagnostics.remainder_fraction));
 assert.ok(Math.abs(f.feature_importance[0].fraction-.2)<.025,JSON.stringify(f));
 assert.ok(Math.abs(f.feature_importance[1].fraction-.8)<.025);
 const interaction=fanova(X,matrix(Array.from({length:64},(_,i)=>(2*xx[2*i]-1)*(2*xx[2*i+1]-1)),64,1),types,bounds,{n_trees:12,min_samples_leaf:1,max_depth:4});
 assert.equal(interaction.state,'ready',JSON.stringify(interaction));assert.ok(interaction.interactions[0].fraction>.95);
 const constant=fanova(X,matrix(Array(64).fill(1),64,1),types,bounds);
 assert.equal(constant.state,'unavailable');assert.equal(constant.reason,'zero_surrogate_variance');
 // Unset max_depth/seed follow the native n4m_fanova_options_init_v1 defaults; explicit values are preserved.
 assert.equal(constant.options.max_depth,8);assert.equal(constant.options.seed,0);
 assert.equal(f.options.max_depth,4);
 assert.equal(JSON.stringify(constant).includes('NaN'),false);
 // uint64 seeds above 2^53 are exact through a bigint and echo as a decimal string.
 const big=fanova(X,matrix(yy,64,1),types,bounds,{n_trees:12,min_samples_leaf:1,max_depth:4,seed:9007199254740993n});
 assert.equal(big.options.seed,'9007199254740993');assert.equal(JSON.parse(JSON.stringify(big)).options.seed,'9007199254740993');
 const small=fanova(X,matrix(yy,64,1),types,bounds,{n_trees:12,min_samples_leaf:1,max_depth:4,seed:42n});
 assert.deepEqual(small,fanova(X,matrix(yy,64,1),types,bounds,{n_trees:12,min_samples_leaf:1,max_depth:4,seed:42}));
 assert.equal(small.options.seed,42);
 assert.equal(fanova(X,matrix(yy,64,1),types,bounds,{seed:18446744073709551615n}).options.seed,'18446744073709551615');
 for (const [seed,message] of [[2**60,/safe integer/],[1.5,/safe integer/],[-1n,/nonnegative/],[2n**64n,/uint64 range/],['5',/finite/]])
  assert.throws(()=>fanova(X,matrix(yy,64,1),types,bounds,{seed}),message);
 assert.throws(()=>fanova(X,matrix(yy,64,1),types,bounds,{n_trees:2n**31n}),/int32 range/);
}
console.log('component analysis: native normalization, mixed effects and fANOVA bindings passed');

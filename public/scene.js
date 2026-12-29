/* 3D train scene. Axes in metres: +x front of train, +y up, +z right side. */
import * as THREE from 'three';
import {EffectComposer} from 'three/addons/postprocessing/EffectComposer.js';
import {Pass,FullScreenQuad} from 'three/addons/postprocessing/Pass.js';
import {UnrealBloomPass} from 'three/addons/postprocessing/UnrealBloomPass.js';
import {OutputPass} from 'three/addons/postprocessing/OutputPass.js';
import {SMAAPass} from 'three/addons/postprocessing/SMAAPass.js';
import {RectAreaLightUniformsLib} from 'three/addons/lights/RectAreaLightUniformsLib.js';
import {mergeGeometries,mergeVertices} from 'three/addons/utils/BufferGeometryUtils.js';
import {N8AOPass} from 'n8ao';

const R=Math.PI/180,mod=(a,n)=>((a%n)+n)%n,clamp=(v,a,b)=>Math.max(a,Math.min(b,v)),lerp=(a,b,f)=>a+(b-a)*f,smooth=(a,b,v)=>{v=clamp((v-a)/(b-a),0,1);return v*v*(3-2*v)};
const PITCH=1.05,WIN=.82,HALF=1.35,SILL=.85,TOP=1.5,SY=[-1.05,-.54,.54,1.05],EYE=1.2,ROWS=9,CL=ROWS*PITCH+.6,X0=-(ROWS-1)*PITCH/2,GY=-1.25;
export const rowCount=ROWS;
let seed=11;const rnd=()=>(seed=(seed*16807)%2147483647)/2147483647;
const V=(x,y,z)=>new THREE.Vector3(x,y,z);

/* ---------- textures painted in code ---------- */
function canvas(w,h,f){const c=document.createElement('canvas');c.width=w;c.height=h;f(c.getContext('2d'),w,h);return c}
function tex(c,rx=1,ry=rx,srgb=true){const t=new THREE.CanvasTexture(c);t.wrapS=t.wrapT=THREE.RepeatWrapping;t.repeat.set(rx,ry);if(srgb)t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;return t}
function surface(n,fn,str,rx,ry=rx){/* fn(u,v) returns [height, shade]; gives colour + normal maps */
 const h=new Float32Array(n*n),col=canvas(n,n,g=>{const d=g.createImageData(n,n);for(let y=0;y<n;y++)for(let x=0;x<n;x++){const[a,s]=fn(x/n,y/n);h[y*n+x]=a;const i=(y*n+x)*4,v=clamp(s*255,0,255);d.data[i]=d.data[i+1]=d.data[i+2]=v;d.data[i+3]=255}g.putImageData(d,0,0)}),
 nor=canvas(n,n,g=>{const d=g.createImageData(n,n);for(let y=0;y<n;y++)for(let x=0;x<n;x++){const a=h[y*n+(x+1)%n]-h[y*n+(x+n-1)%n],b=h[((y+1)%n)*n+x]-h[((y+n-1)%n)*n+x],l=Math.hypot(a*str,b*str,1),i=(y*n+x)*4;d.data[i]=(-a*str/l*.5+.5)*255;d.data[i+1]=(b*str/l*.5+.5)*255;d.data[i+2]=(1/l*.5+.5)*255;d.data[i+3]=255}g.putImageData(d,0,0)});
 return{map:tex(col,rx,ry),normalMap:tex(nor,rx,ry,false)}}
const T2=Math.PI*2;
const weave=()=>surface(256,(u,v)=>{const a=Math.sin(u*T2*32),b=Math.sin(v*T2*32),o=(Math.floor(u*32)+Math.floor(v*32))%2,h=o?Math.abs(a):Math.abs(b);return[h*.6+Math.random()*.35,.78+h*.12+Math.random()*.1]},1.6,5);
const pile=()=>surface(256,()=>{const r=Math.random();return[r,.62+r*.38]},1.4,14,4);
const grainy=()=>surface(256,()=>{const r=Math.random();return[r,.95+r*.05]},.12,5);

/* ---------- geometry helpers ---------- */
/* a padded block: evenly divided box, rounded edges, then bent by fn */
function pad(w,h,d,r,nx,ny,nz,fn){let g=new THREE.BoxGeometry(w,h,d,nx,ny,nz);g.deleteAttribute('uv');g.deleteAttribute('normal');g=mergeVertices(g,1e-4);const p=g.attributes.position,v=V(),c=V(),uv=new Float32Array(p.count*2);
 for(let i=0;i<p.count;i++){v.fromBufferAttribute(p,i);c.set(clamp(v.x,-w/2+r,w/2-r),clamp(v.y,-h/2+r,h/2-r),clamp(v.z,-d/2+r,d/2-r));const q=v.clone().sub(c);if(q.lengthSq()>1e-10)v.copy(c).add(q.setLength(r));uv[i*2]=v.z+v.x*.5;uv[i*2+1]=v.y+v.x*.5;if(fn)fn(v);p.setXYZ(i,v.x,v.y,v.z)}
 g.setAttribute('uv',new THREE.BufferAttribute(uv,2));g.computeVertexNormals();return g}
const rrect=(w,h,r,x=0,y=0,P=THREE.Shape)=>{const s=new P(),a=x-w/2,b=y-h/2;s.moveTo(a+r,b);s.lineTo(a+w-r,b);s.absarc(a+w-r,b+r,r,-Math.PI/2,0);s.lineTo(a+w,b+h-r);s.absarc(a+w-r,b+h-r,r,0,Math.PI/2);s.lineTo(a+r,b+h);s.absarc(a+r,b+h-r,r,Math.PI/2,Math.PI);s.lineTo(a,b+r);s.absarc(a+r,b+r,r,Math.PI,Math.PI*1.5);return s};
const extr=(s,d,b=0,seg=3,cs=8)=>new THREE.ExtrudeGeometry(s,{depth:d,bevelEnabled:b>0,bevelSize:b,bevelThickness:b,bevelSegments:seg,curveSegments:cs});
/* profile given as (z,y) pairs, swept along the car */
const sweep=(pts,len,b=0)=>{const s=new THREE.Shape(pts.map(p=>new THREE.Vector2(-p[0],p[1])));const g=extr(s,len,b);g.translate(0,0,-len/2);g.rotateY(Math.PI/2);return g};

export function make(canvasEl,glareEl){
const r=new THREE.WebGLRenderer({canvas:canvasEl,antialias:false,powerPreference:'high-performance'});
r.shadowMap.enabled=true;r.shadowMap.type=THREE.PCFSoftShadowMap;r.toneMapping=THREE.ACESFilmicToneMapping;
const sc=new THREE.Scene(),cam=new THREE.PerspectiveCamera(60,1,.06,1400);sc.fog=new THREE.Fog(0xbfd6d8,40,520);
const M=(c,o={})=>new THREE.MeshStandardMaterial({color:c,roughness:.8,...o});
const add=(g,m,x=0,y=0,z=0,p=sc,cast=true)=>{const o=new THREE.Mesh(g,m);o.position.set(x,y,z);o.castShadow=cast;o.receiveShadow=true;p.add(o);return o};
const B=(a,b,c)=>new THREE.BoxGeometry(a,b,c);
const D=new THREE.Object3D(),put=(o,i,x,y,z,s=1,ry=0,sy=s)=>{D.position.set(x,y,z);D.scale.set(s,sy,s);D.rotation.set(0,ry,0);D.updateMatrix();o.setMatrixAt(i,D.matrix)};
const inst=(g,m,n,p=sc,cast=true)=>{const o=new THREE.InstancedMesh(g,m,n);o.castShadow=cast;o.receiveShadow=true;o.frustumCulled=false;p.add(o);return o};

/* ================= sky ================= */
const SU={zen:{value:new THREE.Color()},hor:{value:new THREE.Color()},sun:{value:V(0,1,0)},glow:{value:new THREE.Color()},disc:{value:1},drift:{value:0},cloud:{value:new THREE.Color()},night:{value:0}};
const skyM=new THREE.ShaderMaterial({side:THREE.BackSide,depthWrite:false,fog:false,uniforms:SU,vertexShader:'varying vec3 v;void main(){v=position;vec4 p=projectionMatrix*mat4(mat3(viewMatrix))*vec4(position,1.);gl_Position=p.xyww;}',fragmentShader:`varying vec3 v;uniform vec3 zen,hor,sun,glow,cloud;uniform float disc,drift,night;
float h(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+1.),f.x),f.y);}
float fb(vec2 p){float a=.5,s=0.;for(int i=0;i<5;i++){s+=a*n(p);p=p*2.03+7.1;a*=.5;}return s;}
void main(){vec3 d=normalize(v);float y=max(d.y,0.);vec3 c=mix(hor,zen,1.-exp(-y*3.6));float m=max(dot(d,sun),0.);c+=glow*(pow(m,5.)*.25+pow(m,40.)*.6+pow(m,400.)*1.6);
if(d.y>.015){vec2 p=d.xz/(d.y+.12)*1.15+vec2(drift,0.);float q=fb(p),k=smoothstep(.5,.82,q)*smoothstep(.015,.2,d.y);float lit=smoothstep(.9,.45,fb(p+sun.xz*.22));c=mix(c,cloud*(.55+.65*lit)+glow*pow(m,8.)*.5,k*.78);
if(night>0.){vec2 g=floor(d.xz/(d.y+.3)*170.);c+=night*step(.9965,h(g))*(1.-k)*.55;}}
c+=glow*disc*smoothstep(.99985,.99995,dot(d,sun))*26.;gl_FragColor=vec4(c,1.);}`});
const skyG=new THREE.SphereGeometry(1,48,32),sky=new THREE.Mesh(skyG,skyM);sky.frustumCulled=false;sky.renderOrder=-10;sc.add(sky);
const envS=new THREE.Scene(),envSky=new THREE.Mesh(skyG,skyM);envSky.frustumCulled=false;envS.add(envSky);
const envG=new THREE.Mesh(new THREE.CircleGeometry(300,24),new THREE.MeshBasicMaterial({color:0x4a5030}));envG.rotation.x=-Math.PI/2;envG.position.y=-6;envS.add(envG);
const pm=new THREE.PMREMGenerator(r);let envT=null,envA=99,envR=999;

/* ================= lights ================= */
RectAreaLightUniformsLib.init();
const sun=new THREE.DirectionalLight(0xffffff,8);sun.castShadow=true;sun.shadow.mapSize.set(4096,4096);Object.assign(sun.shadow.camera,{left:-13,right:13,top:9,bottom:-9,near:1,far:120});sun.shadow.bias=-.00025;sun.shadow.normalBias=.016;sun.shadow.radius=2.4;sc.add(sun,sun.target);sun.target.position.set(0,.6,0);
const hemi=new THREE.HemisphereLight(0xffffff,0x777755,.6);sc.add(hemi);
/* daylight from each row of windows, and light bounced up from sunlit seats and floor */
const winL=[-1,1].map(s=>{const l=new THREE.RectAreaLight(0xffffff,3,CL-.8,TOP-SILL);l.position.set(0,(SILL+TOP)/2,s*(HALF-.02));l.lookAt(0,.75,0);sc.add(l);return l});
const bounce=[-3.2,0,3.2].map(x=>{const l=new THREE.PointLight(0xffe0b0,0,5.5,1.7);l.position.set(x,.75,0);sc.add(l);return l});
const lamps=[-3.4,-1.1,1.1,3.4].map(x=>{const l=new THREE.PointLight(0xffd6a0,0,5.5,1.8);l.position.set(x,2.02,0);sc.add(l);return l});

/* ================= outside ================= */
const run={value:0},gA={value:new THREE.Color(.105,.15,.045)},gB={value:new THREE.Color(.34,.29,.12)};
const groundM=M(0xffffff,{roughness:1,...surface(256,()=>{const q=Math.random();return[q,.6+q*.4]},1.1,420)});groundM.envMapIntensity=.6;
groundM.onBeforeCompile=s=>{s.uniforms.run=run;s.uniforms.gA=gA;s.uniforms.gB=gB;s.vertexShader=s.vertexShader.replace('#include <common>','#include <common>\nvarying vec3 wp;').replace('#include <begin_vertex>','#include <begin_vertex>\nwp=(modelMatrix*vec4(position,1.)).xyz;');
s.fragmentShader=s.fragmentShader.replace('#include <common>',`#include <common>
varying vec3 wp;uniform float run;uniform vec3 gA,gB;float hh(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}float nn(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(hh(i),hh(i+vec2(1,0)),f.x),mix(hh(i+vec2(0,1)),hh(i+1.),f.x),f.y);}`).replace('#include <map_fragment>',`#include <map_fragment>
{vec2 q=vec2(wp.x+mod(run,6000.),wp.z);float a=nn(q*.045)*.6+nn(q*.17)*.3+nn(q*1.3)*.2,b=nn(q*.02+9.);vec3 g=mix(gA,gB,smoothstep(.35,.75,a));g=mix(g,gA*1.3,smoothstep(.5,.7,b)*.7);g=mix(g,g*.55+vec3(.02,.03,.0),smoothstep(.55,.8,nn(q*3.1))*.35);diffuseColor.rgb*=g*1.35;}`)};
const land=add(new THREE.PlaneGeometry(1600,1600),groundM,0,GY,0,sc,false);land.rotation.x=-Math.PI/2;
const waterN=surface(256,(u,v)=>[Math.sin(u*T2*3+Math.sin(v*T2*2)*2)*.5+Math.sin(v*T2*7+Math.sin(u*T2*5))*.3+Math.sin((u+v)*T2*13)*.15,1],2.2,150);
const sea=add(new THREE.PlaneGeometry(1600,800),M(0x1d4a55,{roughness:.12,metalness:.25,normalMap:waterN.normalMap,normalScale:new THREE.Vector2(.35,.35)}),0,GY+.06,-411,sc,false);sea.rotation.x=-Math.PI/2;
/* hills in three haze layers */
const hills=[],hillG=(rad,h,wid,col,ph)=>{for(const side of[-1,1]){const n=130,k=7,p=[],id=[];for(let i=0;i<=n;i++){const a=(i/n+(side<0?1:0))*Math.PI,y=h*(.42+.24*Math.sin(a*4+ph)+.16*Math.sin(a*9+ph*2)+.1*Math.sin(a*19+ph)+.05*Math.sin(a*41));for(let j=0;j<k;j++){const f=j/(k-1),q=rad+wid*f+Math.sin(a*37+j*2)*5;p.push(Math.cos(a)*q,GY-1+y*Math.sin(f*Math.PI/2)*(1+.12*Math.sin(a*53+j*1.7)*(1-f)),Math.sin(a)*q)}}for(let i=0;i<n;i++)for(let j=0;j<k-1;j++){const a=i*k+j,b=a+k;id.push(a,a+1,b,a+1,b+1,b)}const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(p,3));g.setIndex(id);g.computeVertexNormals();const o=add(g,M(col,{side:THREE.DoubleSide,roughness:1}),0,0,0,sc,false);o.receiveShadow=false;o.userData.side=side;o.userData.lay=hills.length>>1;hills.push(o)}};
hillG(170,15,70,0x7b7f45,1.3);hillG(290,40,80,0x6b7550,4);hillG(430,78,90,0x5f6b5c,2.2);
/* track bed */
const stones=surface(256,()=>[Math.random(),.35+Math.random()*.6],2.4,220,1.6),bed=add(sweep([[-2.3,GY-.02],[-1.55,GY+.17],[1.55,GY+.17],[2.3,GY-.02]],900),M(0x9b9288,{roughness:1,...stones}),0,0,0,sc,false);stones.map.repeat.set(1.5,1.5);stones.normalMap.repeat.set(1.5,1.5);
const TS=.62,ties=inst(B(.24,.14,2.6),M(0x51402f,{roughness:1}),220);for(let i=0;i<220;i++)put(ties,i,(i-110)*TS,GY+.18,0);
const railG=sweep([[-.035,0],[-.035,.13],[.035,.13],[.035,0]],900,.006);for(const z of[-.72,.72])add(railG,M(0x9a8d80,{roughness:.28,metalness:.9}),0,GY+.24,z,sc,false);
/* foliage: alpha-cut leaf cards with rounded shading */
const leafC=canvas(256,256,(g,w)=>{g.clearRect(0,0,w,w);for(let i=0;i<230;i++){const a=rnd()*T2,q=Math.sqrt(rnd())*112,x=128+Math.cos(a)*q,y=128+Math.sin(a)*q;g.save();g.translate(x,y);g.rotate(rnd()*T2);const l=55+rnd()*60;g.fillStyle=`rgb(${l*.95|0},${l*1.28|0},${l*.45|0})`;g.beginPath();g.ellipse(0,0,13+rnd()*7,4.5+rnd()*3,0,0,T2);g.fill();g.restore()}});
const leafM=M(0xffffff,{map:tex(leafC),alphaTest:.45,side:THREE.DoubleSide,roughness:.9});
const roundLight=s=>{s.fragmentShader=s.fragmentShader.replace('#include <normal_fragment_begin>','float faceDirection=1.;vec3 normal=normalize(vNormal);vec3 nonPerturbedNormal=normal;')};leafM.onBeforeCompile=roundLight;
const cards=(L,n,sz)=>{const p=[],no=[],uv=[],id=[];L.forEach(([x,y,z,R0,k=1])=>{for(let i=0;i<n*k;i++){const a=rnd()*T2,c=rnd()*2-1,s=Math.sqrt(1-c*c),q=R0*(.55+.45*Math.cbrt(rnd())),N=V(s*Math.cos(a),c,s*Math.sin(a)),P=V(x,y,z).addScaledVector(N,q),u=V(rnd()-.5,rnd()-.5,rnd()-.5).normalize(),w=u.clone().cross(V(rnd()-.5,rnd()-.5,rnd()-.5)).normalize(),h=sz*(.7+rnd()*.6),b=p.length/3;for(const[e,f]of[[-1,-1],[1,-1],[1,1],[-1,1]]){const o=P.clone().addScaledVector(u,e*h).addScaledVector(w,f*h);p.push(o.x,o.y,o.z);const m=o.sub(V(x,y-R0*.3,z)).normalize();no.push(m.x,m.y,m.z);uv.push((e+1)/2,(f+1)/2)}id.push(b,b+1,b+2,b,b+2,b+3)}});const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(p,3));g.setAttribute('normal',new THREE.Float32BufferAttribute(no,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));g.setIndex(id);return g};
const limb=(pts,r0,r1)=>{const c=new THREE.CatmullRomCurve3(pts.map(p=>V(...p))),g=new THREE.TubeGeometry(c,10,1,7),p=g.attributes.position,v=V();for(let i=0;i<=10;i++){const o=c.getPointAt(i/10),k=lerp(r0,r1,i/10);for(let j=0;j<8;j++){const q=i*8+j;v.fromBufferAttribute(p,q).sub(o).multiplyScalar(k).add(o);p.setXYZ(q,v.x,v.y,v.z)}}return g};
const oakL=cards([[0,4.3,0,1.5],[1.4,3.7,.5,1.15],[-1.35,3.8,.7,1.2],[.2,3.6,-1.4,1.15],[-.5,5.3,-.2,1.05],[.9,4.9,-.6,1]],34,.42),oakT=mergeGeometries([limb([[0,-.1,0],[.06,1.1,.05],[-.05,2.2,0],[0,4,0]],.24,.08),limb([[0,1.8,0],[.6,2.7,.2],[1.4,3.6,.5]],.12,.04),limb([[0,2,0],[-.6,2.9,.3],[-1.3,3.7,.7]],.12,.04),limb([[0,2.1,0],[.1,2.8,-.7],[.2,3.6,-1.3]],.11,.04)]);
const gumL=cards([[0,6.9,0,1.05],[.5,5.7,.35,.95],[-.5,5.2,-.2,.9],[.15,8.1,.1,.85],[-.3,4.1,.3,.7,.7]],34,.4),gumT=limb([[0,-.1,0],[.1,2,.05],[-.08,4.5,0],[.05,7.8,0]],.2,.05);
const bark=M(0x5a4a3a,{roughness:1,...surface(128,(u,v)=>[Math.random()*.4+Math.abs(Math.sin(u*T2*6+Math.sin(v*T2*3))),.6+Math.random()*.4],2,2,4)}),pale=M(0xa39580,{roughness:1});
const SPAN=420,forest=(n,L,Tr,tm,near)=>{const o={l:inst(L,leafM,n),t:inst(Tr,tm,n),a:[...Array(n)].map((_,i)=>({x:rnd()*SPAN,z:(i%2?1:-1)*(i%near.k===0?near.a+rnd()*near.b:15+rnd()**1.8*130),s:.7+rnd()*.6,r:rnd()*6}))};for(let i=0;i<n;i++)o.l.setColorAt(i,new THREE.Color().setHSL(.2+rnd()*.09,.35+rnd()*.25,.55+rnd()*.25));return o};
const woods=[forest(84,oakL,oakT,bark,{k:6,a:8,b:4}),forest(130,gumL,gumT,pale,{k:5,a:7,b:4})];
/* things repeated every 60 m */
const rep=[],group=()=>{const g=new THREE.Group();sc.add(g);rep.push(g);return g},many=(g,m,L,cast=true)=>{const G=group(),o=inst(g,m,L.length*5,G,cast);let i=0;for(let k=-2;k<3;k++)for(const[x,y,z,s=1,ry=0]of L)put(o,i++,x+k*60,y,z,s,ry);return o},list=(n,f)=>[...Array(n)].map((_,i)=>f(i));
const bladeC=canvas(256,128,(g,w,h)=>{for(let i=0;i<95;i++){const x=12+rnd()*(w-24),t=h*(.05+rnd()*.6),l=60+rnd()*70;g.strokeStyle=`rgb(${l*1.12|0},${l*1.16|0},${l*.5|0})`;g.lineWidth=2.6;g.beginPath();g.moveTo(x,h);g.quadraticCurveTo(x+(rnd()-.5)*14,(h+t)/2,x+(rnd()-.5)*46,t);g.stroke()}});
const bladeM=M(0xffffff,{map:tex(bladeC),alphaTest:.35,side:THREE.DoubleSide,roughness:1});bladeM.map.wrapS=bladeM.map.wrapT=THREE.ClampToEdgeWrapping;bladeM.onBeforeCompile=roundLight;
const tuft=mergeGeometries([0,1.05,2.1].map(a=>{const g=new THREE.PlaneGeometry(.95,.5);g.translate(0,.22,0);g.rotateY(a);const n=g.attributes.normal;for(let i=0;i<n.count;i++)n.setXYZ(i,0,1,0);return g}));
many(tuft,bladeM,list(900,i=>{const s=i%2?1:-1,q=.6+rnd()*.8;return[rnd()*60,GY,s*(2.4+rnd()**1.7*(s<0?6:24)),q,rnd()*6]}),false);
many(cards([[0,.35,0,.55],[.45,.28,.2,.42]],26,.2),leafM,list(20,i=>[rnd()*60,GY,(i%2?1:-1)*(5.4+rnd()*4),.7+rnd()*.8,rnd()*6]));
const chip=new THREE.DodecahedronGeometry(.07,0);many(chip,M(0x8f867b,{roughness:1}),list(420,i=>[rnd()*60,GY+.19,(rnd()-.5)*3.1,.45+rnd()*.7,rnd()*6]),false);
const wood=M(0x66523f,{roughness:1,map:bark.map,normalMap:bark.normalMap}),wire=M(0x55595a,{metalness:.7,roughness:.45});
for(const z of[-4.9,4.9]){many(new THREE.CylinderGeometry(.045,.055,1.25,7),wood,list(20,i=>[i*3,GY+.6,z,1,i]));for(const y of[.45,.78,1.1])add(B(300,.012,.012),wire,0,GY+y,z,sc,false)}
{const L=[[10,GY,-6.6],[40,GY,-6.6]];many(new THREE.CylinderGeometry(.1,.15,8.4,10).translate(0,4.2,0),wood,L);many(B(.1,.13,2).translate(0,7.7,0),wood,L);const G=group();for(let k=-5;k<5;k++)for(const z of[-7.45,-6.6,-5.75]){const x=10+k*30,c=new THREE.CatmullRomCurve3([V(x,7.8,0),V(x+7.5,7.25,0),V(x+15,7.05,0),V(x+22.5,7.25,0),V(x+30,7.8,0)]);add(new THREE.TubeGeometry(c,16,.014,4),wire,0,GY,z,G,false)}}

/* ================= the car ================= */
const car=new THREE.Group();sc.add(car);
const inEnv=.1,I=(c,o={})=>{const m=M(c,o);m.envMapIntensity=inEnv;return m};
const steel=M(0xc3cbcd,{roughness:.3,metalness:.8}),plastic=I(0xd8d2c4,{roughness:.55,...grainy()}),grey=I(0x8b9293,{roughness:.45}),dark=I(0x23282a,{roughness:.6}),chrome=I(0xbcc3c5,{roughness:.25,metalness:.9});chrome.envMapIntensity=.6;
const teal=M(0x0f4e59,{roughness:.4,metalness:.2}),orange=M(0xd9531e,{roughness:.4});
/* floor */
const carpet=pile();add(B(CL,.06,2.7),I(0x6d7f86,{roughness:1,...carpet}),0,-.03,0,car);const runner=pile();runner.map.repeat.set(18,1);runner.normalMap.repeat.set(18,1);add(B(CL,.012,.56),I(0x42555d,{roughness:1,...runner}),0,.003,0,car,false);
for(const z of[-.285,.285])add(B(CL,.014,.03),I(0x59646a,{roughness:.6}),0,.004,z,car,false);
/* side walls: one panel with rounded window openings */
const sides=[-1,1].map(s=>{const g=new THREE.Group();car.add(g);const w=new THREE.Shape();w.moveTo(-CL/2,0);w.lineTo(CL/2,0);w.lineTo(CL/2,1.86);w.lineTo(-CL/2,1.86);const cy=(SILL+TOP)/2,h=TOP-SILL;for(let i=0;i<ROWS;i++)w.holes.push(rrect(WIN,h,.1,X0+i*PITCH,cy,THREE.Path));
 const wg=extr(w,.1);wg.translate(0,0,s>0?HALF:-HALF-.1);const uv=wg.attributes.uv;add(wg,plastic,0,0,0,g);
 const ring=(a,b,d,bev)=>{const o=rrect(WIN+a,h+a,.1+a/2);o.holes.push(rrect(WIN-b,h-b,.1-b/2,0,0,THREE.Path));const q=extr(o,d,bev,3,10);if(s>0)q.rotateY(Math.PI);return q};
 const f1=inst(ring(.13,-.012,.02,.012),I(0xc6c1b4,{roughness:.5}),ROWS,g),f2=inst(ring(.0,.035,.03,.008),dark,ROWS,g);for(let i=0;i<ROWS;i++){put(f1,i,X0+i*PITCH,cy,s*(HALF-.012)-(s>0?-.0:.0));put(f2,i,X0+i*PITCH,cy,s*(HALF+.045))}
 const gl=new THREE.MeshPhysicalMaterial({color:0xffffff,roughness:.04,metalness:0,transparent:true,opacity:.09,depthWrite:false,side:THREE.DoubleSide,envMapIntensity:1.6});for(let i=0;i<ROWS;i++){const o=add(new THREE.PlaneGeometry(WIN,h),gl,X0+i*PITCH,cy,s*(HALF+.06),g,false);o.receiveShadow=false;if(s>0)o.rotation.y=Math.PI}
 /* wainscot, heater grille, sill, rack */
 add(sweep([[s*HALF,.0],[s*(HALF-.05),.0],[s*(HALF-.05),.2],[s*(HALF-.02),.26],[s*HALF,.26]],CL,.004),grey,0,0,0,g);
 const slot=inst(B(.5,.008,.012),dark,ROWS*5,g,false);for(let i=0;i<ROWS;i++)for(let j=0;j<5;j++)put(slot,i*5+j,X0+i*PITCH,.05+j*.03,s*(HALF-.054));
 add(sweep([[s*HALF,.8],[s*(HALF-.045),.805],[s*(HALF-.05),.825],[s*HALF,.835]],CL,.004),I(0xb9b4a7,{roughness:.4}),0,0,0,g);
 add(sweep([[s*HALF,1.86],[s*HALF,1.76],[s*(HALF-.12),1.725],[s*(HALF-.4),1.735],[s*(HALF-.47),1.765],[s*(HALF-.47),1.81],[s*(HALF-.42),1.785],[s*(HALF-.14),1.775]],CL,.006),I(0xcfcabd,{roughness:.45}),0,0,0,g);
 add(new THREE.CylinderGeometry(.013,.013,CL,10).rotateZ(Math.PI/2),chrome,0,1.87,s*(HALF-.46),g);const st=inst(new THREE.CylinderGeometry(.008,.008,.1,8),chrome,ROWS+1,g);for(let i=0;i<=ROWS;i++)put(st,i,X0+(i-.5)*PITCH,1.83,s*(HALF-.46));
 const strip=add(B(CL-.5,.012,.05),new THREE.MeshBasicMaterial({color:0xffe6c0}),0,1.722,s*(HALF-.3),g,false);strip.receiveShadow=false;g.userData.strip=strip.material;
 /* luggage */
 const bagC=[0x7b2d26,0x23405a,0x3a3d3f,0xa8752f,0x46603f,0x5b4a78];for(let i=0;i<ROWS;i++){if(rnd()<.35)continue;const a=.32+rnd()*.3,b=.2+rnd()*.12,q=add(pad(a,b,.3,.055,10,8,8,v=>{v.y+=.012*Math.sin(v.x*17+i);v.z*=1+.06*Math.sin(v.y*14)}),I(bagC[(i*7+(s>0?2:0))%6],{roughness:.85,...weave()}),X0+i*PITCH+(rnd()-.5)*.3,1.79+b/2,s*(HALF-.22),g);q.rotation.y=(rnd()-.5)*.4;const hn=add(new THREE.TorusGeometry(.055,.009,8,16,Math.PI),dark,0,b/2-.01,0,q);}
 return g});
/* curved ceiling */
const roof=new THREE.Group();car.add(roof);{const A=[],O=[];for(let i=0;i<=22;i++){const t=i/22*Math.PI,e=.62;const c=Math.cos(t),s=Math.sin(t);A.push([Math.sign(c)*Math.abs(c)**e*HALF,1.86+.44*Math.abs(s)**.8]);O.push([Math.sign(c)*Math.abs(c)**e*(HALF+.1),1.86+.54*Math.abs(s)**.8])}add(sweep([...A,...O.reverse()],CL),I(0xe6e1d5,{roughness:.6}),0,0,0,roof);
const seam=sweep([[-.6,2.262],[-.6,2.256],[.6,2.256],[.6,2.262]],.012);for(let i=0;i<=ROWS;i++)add(seam,grey,X0+(i-.5)*PITCH,.018,0,roof,false)}
const lampM=new THREE.MeshBasicMaterial({color:0xfff0d6}),lampG=extr(rrect(.95,.1,.045),.015,.004).rotateX(Math.PI/2);for(let i=0;i<ROWS;i++)for(const z of[-.32,.32]){const l=add(lampG,lampM,X0+i*PITCH,2.265,z,roof,false);l.receiveShadow=false}
/* bulkheads with a door, and a station sign that updates */
const sign=canvas(512,96,()=>{}),signT=tex(sign);const bulk=[-1,1].map(s=>{const g=new THREE.Group();car.add(g);const h=new THREE.Shape();h.moveTo(-1.35,0);h.lineTo(1.35,0);h.lineTo(1.35,1.9);h.quadraticCurveTo(1.25,2.28,0,2.3);h.quadraticCurveTo(-1.25,2.28,-1.35,1.9);h.holes.push(rrect(.74,1.98,.06,0,1,THREE.Path));const q=extr(h,.09);q.rotateY(Math.PI/2);add(q,I(0xb8b7ab,{roughness:.6,...grainy()}),s>0?CL/2-.09:-CL/2,0,0,g);
 const dr=rrect(.72,1.96,.05,0,1);dr.holes.push(rrect(.36,.62,.07,0,1.35,THREE.Path));const e=extr(dr,.04,.005);e.rotateY(Math.PI/2);add(e,I(0x2d6a73,{roughness:.4}),s*(CL/2-.03)-.02,0,0,g);add(B(.03,.05,.2),chrome,s*(CL/2-.1),1,.2,g);
 const b=add(B(.05,.15,.8),dark,s*(CL/2-.12),2.12,0,g);const f=add(new THREE.PlaneGeometry(.76,.1425),new THREE.MeshBasicMaterial({map:signT,toneMapped:false}),s*(CL/2-.147),2.12,0,g,false);f.rotation.y=-s*Math.PI/2;
 return g});
/* body shell below the floor and neighbouring cars */
add(sweep([[-1.45,-.08],[-1.45,-.62],[1.45,-.62],[1.45,-.08]],CL+.3,.02),steel,0,0,0,car);for(const z of[-1.475,1.475]){add(B(CL+.3,.16,.012),teal,0,-.3,z,car);add(B(CL+.3,.035,.012),orange,0,-.17,z,car)}
const prof=[[-1.45,-.62],[1.45,-.62],[1.46,.4],[1.45,1.86],[1.38,2.16],[1.12,2.36],[.6,2.47],[0,2.5],[-.6,2.47],[-1.12,2.36],[-1.38,2.16],[-1.45,1.86],[-1.46,.4]],LEN=20,body=sweep(prof,LEN,.05),pane=M(0x0c1518,{metalness:.6,roughness:.06});
const wheel=new THREE.CylinderGeometry(.42,.42,.13,28).rotateX(Math.PI/2);
for(const s of[-1,1])for(const n of[0,1]){const X=s*(CL/2+.75+LEN/2+n*(LEN+.8));const o=add(body,steel,X,0,0,car);if(!n)s<0?car.userData.rear=o:0;for(const z of[-1.515,1.515]){add(B(LEN,.16,.012),teal,X,-.3,z,car,false);add(B(LEN,.035,.012),orange,X,-.17,z,car,false);const p=inst(extr(rrect(.86,.68,.1),.01).translate(0,1.18,z>0?0:-.01),pane,17,car,false);for(let i=0;i<17;i++)put(p,i,X+(i-8)*1.12,0,z)}
 add(B(.8,2,1),I(0x4a5154,{roughness:.8}),X-s*(LEN/2+.4),.95,0,car);for(const e of[-LEN/2+2,LEN/2-2])for(const f of[-.7,.7])for(const z of[-.72,.72])add(wheel,dark,X+e+f,GY+.8,z,car)}
for(const e of[-CL/2+1.6,CL/2-1.6])for(const f of[-.7,.7])for(const z of[-.72,.72])add(wheel,dark,e+f,GY+.8,z,car);

/* ================= seats ================= */
const NS=ROWS*4,fab=weave(),cloth=new THREE.MeshPhysicalMaterial({color:0x1f6c78,roughness:.95,...fab,sheen:.6,sheenRoughness:.5,sheenColor:new THREE.Color(0x7fc4c8),envMapIntensity:inEnv}),leather=I(0xffffff,{roughness:.55,...grainy()}),shell=I(0x565f62,{roughness:.5,...grainy()});
const lean=v=>{v.x-=(v.y+.02)*.24};
const backG=pad(.13,.78,.47,.05,7,34,26,v=>{const side=smooth(.13,.22,Math.abs(v.z)),f=v.x>0?1:0,y=v.y;v.x+=f*(side*.035*smooth(.32,.0,y)+.018*Math.cos(y*6)-.011*(Math.exp(-((Math.abs(v.z)-.145)**2)/.00006))-.009*Math.exp(-((y-.12)**2)/.00005)*(1-side)-.009*Math.exp(-((y+.12)**2)/.00005)*(1-side));v.y+=.39;lean(v)});
const cushG=pad(.52,.15,.47,.055,28,8,26,v=>{const side=smooth(.13,.22,Math.abs(v.z)),t=v.y>0?1:0;v.y+=t*(.018*(1-(v.x*3.2)**2*.6)+side*.018-.01*Math.exp(-((Math.abs(v.z)-.145)**2)/.00006))-Math.max(0,v.x-.12)**2*.9});
const headG=pad(.075,.21,.36,.035,5,12,20,v=>{const s=Math.abs(v.z);v.x+=.055*smooth(.09,.19,s)+(v.x>0?.01*Math.cos(v.y*12):0);v.y+=.71;lean(v);v.x+=.075});
const shellG=pad(.035,.76,.485,.016,4,16,14,v=>{v.x-=.075+.012*Math.cos(v.z*5);v.y+=.38;lean(v)});
const trayG=pad(.022,.25,.39,.01,3,8,12,v=>{v.x-=.108;v.y+=.5;lean(v)}),netG=pad(.012,.17,.36,.005,3,8,16,v=>{v.x-=.105+.02*Math.sin((v.y+.085)/.17*Math.PI)*Math.cos(v.z*6);v.y+=.17;lean(v)});
const armG=mergeGeometries([-.265,.265].map(z=>{const g=pad(.36,.05,.052,.022,16,6,6,v=>{v.y-=Math.max(0,v.x-.1)**2*.8});g.translate(-.02,.66,z);return g})),postG=mergeGeometries([-.265,.265].map(z=>new THREE.CylinderGeometry(.013,.013,.24,8).rotateZ(.25).translate(-.12,.53,z)));
const baseG=mergeGeometries([B(.34,.05,.4).translate(-.02,.33,0),B(.09,.32,.09).translate(-.02,.16,0),B(.36,.03,.2).translate(-.02,.015,0)]),barG=new THREE.CylinderGeometry(.012,.012,.42,8).rotateX(Math.PI/2).translate(-.42,.16,0);
const parts=[[backG,cloth,-.25,.43],[cushG,cloth,.02,.43],[headG,leather,-.25,.43],[shellG,shell,-.25,.43],[trayG,grey,-.25,.43],[netG,dark,-.25,.43],[armG,dark,0,0],[postG,chrome,0,0],[baseG,dark,0,0],[barG,chrome,0,0]].map(([g,m,x,y])=>{g.translate(x,y,0);return inst(g,m,NS,car)});
for(let i=0;i<NS;i++)for(const o of parts)put(o,i,X0+(i>>2)*PITCH,0,SY[i&3]);
const heads=parts[2],CREAM=new THREE.Color(0xcfc6b4),PICK=new THREE.Color(0xff4a12);for(let i=0;i<NS;i++)heads.setColorAt(i,CREAM);let picked=-1;

/* ================= light you can see in the air ================= */
const VU={tC:{value:null},tD:{value:null},tS:{value:null},sM:{value:new THREE.Matrix4()},inv:{value:new THREE.Matrix4()},eye:{value:V()},sun:{value:V()},col:{value:new THREE.Color()},t:{value:0},steps:{value:22},px:{value:new THREE.Vector2()}};
const fogM=new THREE.ShaderMaterial({depthTest:false,depthWrite:false,uniforms:VU,vertexShader:'varying vec2 u;void main(){u=uv;gl_Position=vec4(position.xy,0.,1.);}',fragmentShader:`#include <packing>
varying vec2 u;uniform sampler2D tD,tS;uniform mat4 sM,inv;uniform vec3 eye,sun,col;uniform float t,steps;
float h3(vec3 p){return fract(sin(dot(p,vec3(127.1,311.7,74.7)))*43758.5453);}
float n3(vec3 p){vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(mix(h3(i),h3(i+vec3(1,0,0)),f.x),mix(h3(i+vec3(0,1,0)),h3(i+vec3(1,1,0)),f.x),f.y),mix(mix(h3(i+vec3(0,0,1)),h3(i+vec3(1,0,1)),f.x),mix(h3(i+vec3(0,1,1)),h3(i+vec3(1,1,1)),f.x),f.y),f.z);}
void main(){float z=texture2D(tD,u).x;vec4 w=inv*vec4(u*2.-1.,z*2.-1.,1.);vec3 P=w.xyz/w.w,d=P-eye;float L=length(d);d/=L;
vec3 bm=vec3(${(-CL/2).toFixed(2)},.0,-1.34),bM=vec3(${(CL/2).toFixed(2)},2.24,1.34),a=(bm-eye)/d,b=(bM-eye)/d,mn=min(a,b),mx=max(a,b);float t0=max(max(max(mn.x,mn.y),mn.z),0.),t1=min(min(min(mx.x,mx.y),mx.z),L);
if(t1<=t0){gl_FragColor=vec4(0.);return;}float ds=(t1-t0)/steps,j=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))),s=0.;
for(float i=0.;i<32.;i++){if(i>=steps)break;vec3 p=eye+d*(t0+(i+j)*ds);vec4 q=sM*vec4(p,1.);float k=step(q.z-.0006,unpackRGBAToDepth(texture2D(tS,q.xy)));s+=k*(.6+.8*n3(p*vec3(1.6,2.4,2.4)+vec3(t*.12,t*.05,0.)));}
float c=dot(d,sun),g=.6,ph=(1.-g*g)/pow(1.+g*g-2.*g*c,1.5)*.26+.45;gl_FragColor=vec4(col*s*ds*ph*.05,1.);}`});
const mixM=new THREE.ShaderMaterial({depthTest:false,depthWrite:false,uniforms:{a:{value:null},b:{value:null},px:VU.px},vertexShader:fogM.vertexShader,fragmentShader:`varying vec2 u;uniform sampler2D a,b;uniform vec2 px;void main(){vec3 s=vec3(0.);float w=0.;for(int x=-2;x<=2;x++)for(int y=-2;y<=2;y++){float k=exp(-float(x*x+y*y)*.28);s+=k*texture2D(b,u+vec2(x,y)*px).rgb;w+=k;}vec3 c=texture2D(a,u).rgb+s/w;gl_FragColor=vec4(min(c,vec3(60.)),1.);}`});
class Air extends Pass{constructor(){super();this.q=new FullScreenQuad(fogM);this.m=new FullScreenQuad(mixM);this.rt=new THREE.WebGLRenderTarget(4,4,{type:THREE.HalfFloatType,depthBuffer:false})}
 setSize(w,h){const a=Math.max(2,w>>1),b=Math.max(2,h>>1);this.rt.setSize(a,b);VU.px.value.set(1/a,1/b)}
 render(R0,wb,rb){const ok=sun.castShadow&&sun.shadow.map;R0.setRenderTarget(this.rt);if(ok){VU.tD.value=ao.beautyRenderTarget.depthTexture;VU.tS.value=sun.shadow.map.texture;VU.sM.value.copy(sun.shadow.matrix);VU.inv.value.multiplyMatrices(cam.matrixWorld,cam.projectionMatrixInverse);VU.eye.value.copy(cam.position);this.q.render(R0)}else{R0.setClearColor(0,1);R0.clear()}mixM.uniforms.a.value=rb.texture;mixM.uniforms.b.value=this.rt.texture;R0.setRenderTarget(this.renderToScreen?null:wb);this.m.render(R0)}}
/* dust, bright only where the sun really reaches it */
const ND=1500,dp=new Float32Array(ND*3),ds=new Float32Array(ND);for(let i=0;i<ND;i++){dp.set([(rnd()-.5)*(CL-.3),rnd()*2.1+.05,(rnd()-.5)*2.6],i*3);ds[i]=rnd()}const dg=new THREE.BufferGeometry();dg.setAttribute('position',new THREE.BufferAttribute(dp,3));dg.setAttribute('s',new THREE.BufferAttribute(ds,1));
const dustM=new THREE.ShaderMaterial({transparent:true,depthWrite:false,blending:THREE.AdditiveBlending,uniforms:{tS:VU.tS,sM:VU.sM,col:VU.col,t:VU.t,k:{value:1},gain:{value:2}},vertexShader:`#include <packing>
attribute float s;uniform sampler2D tS;uniform mat4 sM;uniform float t,k;varying float v;void main(){vec3 p=position+vec3(sin(t*.11+s*40.),sin(t*.17+s*70.)*.6,cos(t*.13+s*55.))*.16;vec4 q=sM*vec4(p,1.);v=step(q.z-.0006,unpackRGBAToDepth(texture2D(tS,q.xy)))*(.35+.65*fract(s*17.))*(.6+.4*sin(t*1.3+s*90.));vec4 m=viewMatrix*vec4(p,1.);gl_Position=projectionMatrix*m;gl_PointSize=clamp(k*(.0035+.006*s*s)/-m.z,1.,5.);v*=smoothstep(.25,.7,-m.z);}`,fragmentShader:'uniform vec3 col;uniform float gain;varying float v;void main(){float d=length(gl_PointCoord-.5);gl_FragColor=vec4(col*v*smoothstep(.5,.05,d)*.13*gain,1.);}'});
const dust=new THREE.Points(dg,dustM);dust.frustumCulled=false;sc.add(dust);
const blank=new THREE.DataTexture(new Uint8Array([255,255,255,255]),1,1);blank.needsUpdate=true;VU.tS.value=blank;

/* ================= frame pipeline ================= */
const comp=new EffectComposer(r,new THREE.WebGLRenderTarget(4,4,{type:THREE.HalfFloatType}));const ao=new N8AOPass(sc,cam,4,4);Object.assign(ao.configuration,{aoRadius:.55,distanceFalloff:.6,intensity:3.2,color:new THREE.Color(0x05080a),gammaCorrection:false,screenSpaceRadius:false,halfRes:true,depthAwareUpsampling:true});ao.setQualityMode('Medium');comp.addPass(ao);
const air=new Air();comp.addPass(air);const bloom=new UnrealBloomPass(new THREE.Vector2(4,4),.26,.6,1.5);comp.addPass(bloom);comp.addPass(new OutputPass());const smaa=new SMAAPass(4,4);comp.addPass(smaa);

/* materials that sit in open air reflect the full sky; the cabin only gets what comes through its windows */
const outM=new Set([steel,teal,orange,pane]);sc.traverse(o=>{if(!o.isMesh||!o.material.isMeshStandardMaterial)return;let p=o;while(p&&p!==car)p=p.parent;if(!p)outM.add(o.material)});
/* how the land looks along each stretch: ground colours a/b, tree cover t, tall-tree share p, hill height h, leaf, grass and hill tints */
const BIO={bay:{a:[.12,.15,.06],b:[.3,.27,.15],t:.3,p:.6,h:.7,l:[1,1,1],g:[1,1,.9],hc:[.2,.22,.08]},gold:{a:[.13,.16,.045],b:[.4,.32,.12],t:.5,p:.15,h:1,l:[1,1,1],g:[1.15,1.05,.8],hc:[.27,.24,.08]},dry:{a:[.15,.14,.06],b:[.4,.33,.19],t:.22,p:.3,h:1.15,l:[.95,.92,.8],g:[1.1,1,.8],hc:[.28,.22,.12]},city:{a:[.13,.14,.08],b:[.3,.28,.22],t:.55,p:.65,h:.45,l:[1,1.05,1],g:[.95,1,.85],hc:[.2,.21,.12]},
farm:{a:[.09,.17,.035],b:[.25,.22,.08],t:.18,p:.4,h:.12,l:[1,1.1,.9],g:[.9,1.05,.7],hc:[.16,.2,.09]},pine:{a:[.05,.085,.03],b:[.13,.115,.06],t:1,p:.95,h:2.3,l:[.5,.68,.55],g:[.8,.9,.7],hc:[.07,.11,.06]},green:{a:[.05,.17,.03],b:[.16,.24,.06],t:.5,p:.35,h:.4,l:[.85,1.1,.8],g:[.75,1.1,.6],hc:[.1,.18,.07]},wet:{a:[.05,.14,.035],b:[.12,.19,.06],t:.95,p:.7,h:.8,l:[.6,.85,.6],g:[.7,1,.6],hc:[.07,.14,.08]},
desert:{a:[.24,.2,.12],b:[.42,.35,.23],t:.02,p:.1,h:1.3,l:[.8,.8,.65],g:[1.25,1.1,.85],hc:[.3,.23,.16]},red:{a:[.34,.19,.1],b:[.48,.29,.16],t:.05,p:.1,h:1.9,l:[.85,.9,.6],g:[1.2,1.05,.7],hc:[.42,.2,.1]},plains:{a:[.2,.19,.07],b:[.42,.35,.16],t:.05,p:.2,h:.08,l:[1,1,.9],g:[1.25,1.1,.75],hc:[.3,.27,.12]}};
let bio='',BT=null;const BC={t:.5,p:.3,h:1,k:0};
/* ================= per-frame state ================= */
const ghostM=new THREE.MeshBasicMaterial({colorWrite:false,depthWrite:false}),solid=new Map();
const ghost=(g,on)=>{if(solid.get(g)===on)return;solid.set(g,on);g.traverse(o=>{if(!o.isMesh)return;o.userData.m??=o.material;if(o.castShadow)o.material=on?ghostM:o.userData.m;else o.visible=!on})};
const ramp=(a,K)=>{let i=1;while(i<K.length-1&&a>K[i][0])i++;return[clamp((a-K[i-1][0])/(K[i][0]-K[i-1][0]),0,1),K[i-1][1],K[i][1]]},rn=(a,K)=>{const[f,p,q]=ramp(a,K);return lerp(p,q,f)},cA=new THREE.Color(),rc=(a,K)=>{const[f,p,q]=ramp(a,K);return cA.set(p).lerp(new THREE.Color(q),f).clone()};
const pos=V(),look=V(),gp=V(),gl=V();let W=4,H=4,lyaw=0,lpit=0,T=0,first=true,fov=60,q=0,slow=0,glare=0,expo=1,lastSign='',settle=0;
const inWin=(x,y)=>y>SILL&&y<TOP&&Math.abs(mod(x-X0+PITCH/2,PITCH)-PITCH/2)<WIN/2&&Math.abs(x)<CL/2;
const goal=(s,x)=>{const sunL=Math.sin(x.rel*R)<0?-1:1,A=W/H;let f;
 if(s.view==='seat'){const mx=X0+s.seat*PITCH,mz=SY[s.col],sd=s.col<2?-1:1,same=sunL===sd&&x.alt>-1,y=sd*(same?clamp(Math.abs(x.rel*R)-.3,.5,1.1):.72)+lyaw,p=-.05+lpit;gp.set(mx+.05,EYE+.05+.004*Math.sin(T*7.3)+.003*Math.sin(T*11.7),mz-sd*.03+.004*Math.sin(T*3.7));gl.set(gp.x+Math.cos(y)*Math.cos(p),gp.y+Math.sin(p),gp.z+Math.sin(y)*Math.cos(p));f=A<1?82:70}
 else if(s.view==='in'){const u=.5-.5*Math.cos(T*.105),y=lyaw+sunL*(.16+.2*Math.sin(T*.13)),p=-.1+lpit+.03*Math.sin(T*.19);gp.set(lerp(-CL/2+.75,.9,u),1.52+.09*Math.sin(T*.17)+.003*Math.sin(T*8),-sunL*(.1+.1*Math.sin(T*.09)));gl.set(gp.x+Math.cos(y)*Math.cos(p),gp.y+Math.sin(p),gp.z+Math.sin(y)*Math.cos(p));f=A<1?80:66}
 else{const y=(s.side||-sunL)*(.95+.38*Math.sin(T*.16))+lyaw,e=.3+lpit+.06*Math.sin(T*.21),d=A>1.5?8.4:A>1?9.6:13;gp.set(-Math.cos(y)*Math.cos(e)*d,1+Math.sin(e)*d,Math.sin(y)*Math.cos(e)*d);gl.set(.3,.75,0);f=50}
 return f};
const api={
 size(){W=canvasEl.clientWidth||4;H=canvasEl.clientHeight||4;const p=[Math.min(devicePixelRatio||1,1.75),1.15,1,.75][q];r.setPixelRatio(p);r.setSize(W,H,false);comp.setPixelRatio(p);comp.setSize(W,H);cam.aspect=W/H;dustM.uniforms.k.value=H*p},
 turn(dx,dy,view){const k=view==='car'?-.006:.0042;lyaw+=dx*(view==='car'?k:-k);lpit=clamp(lpit+dy*.0034,view==='car'?-.22:-.8,.7)},
 reset(){lyaw=lpit=0},snap(){first=true},busy:()=>settle>.004,
 hit(px,py){const c=new THREE.Raycaster();c.setFromCamera(new THREE.Vector2(px/W*2-1,1-py/H*2),cam);const h=c.intersectObjects([parts[0],parts[1],parts[2],parts[3]])[0];return h?h.instanceId:-1},
 info:()=>({q,calls:r.info.render.calls}),
 frame(x,s,dt,msg){T+=dt;VU.t.value=T;const a=x.alt,up=a>-.6,day=smooth(-5,5,a),d=V(Math.cos(x.rel*R)*Math.cos(a*R),Math.sin(a*R),Math.sin(x.rel*R)*Math.cos(a*R));
 /* camera first: everything else depends on where it is */
 const f=goal(s,x),k=first?1:1-Math.exp(-dt*2.4);const before=pos.distanceTo(gp)+look.distanceTo(gl);pos.lerp(gp,k);look.lerp(gl,k);fov=lerp(fov,f,k);settle=first?0:before;first=false;cam.position.copy(pos);cam.fov=fov;cam.lookAt(look);cam.updateProjectionMatrix();cam.updateMatrixWorld();
 const inside=Math.abs(pos.z)<1.34&&pos.y<2.25&&Math.abs(pos.x)<CL/2,out=s.view==='car'&&!inside||!inside;ghost(roof,out);ghost(sides[0],out&&pos.z<0);ghost(sides[1],out&&pos.z>=0);ghost(bulk[0],out&&pos.x<0);ghost(bulk[1],out&&pos.x>=0);if(car.userData.rear)car.userData.rear.visible=true;
 /* sun and sky */
 const col=rc(a,[[-1,'#ff5a1c'],[3,'#ff8638'],[9,'#ffc48c'],[18,'#ffe3c2'],[45,'#fff4e6']]),I0=up?rn(a,[[-.6,0],[1.5,3.2],[8,7],[25,9.5],[60,11]]):0;sun.color.copy(col);sun.intensity=I0;sun.castShadow=up;sun.position.copy(d).multiplyScalar(55).add(sun.target.position);
 SU.sun.value.copy(d);SU.zen.value.copy(rc(a,[[-12,'#020610'],[-4,'#0d2038'],[2,'#3a6f9a'],[15,'#2f7cc0'],[50,'#246fbb']]));SU.hor.value.copy(rc(a,[[-12,'#0a1422'],[-4,'#6a3f3c'],[1,'#e08a52'],[8,'#e6c49c'],[22,'#c9dbe2'],[50,'#c4dcea']]));SU.glow.value.copy(col).multiplyScalar(up?1.1:.6*smooth(-9,0,a));SU.cloud.value.copy(rc(a,[[-10,'#0a0f18'],[-2,'#7c4a45'],[3,'#f0a070'],[14,'#f2e6d6'],[40,'#f6f7f8']]));SU.night.value=1-smooth(-9,-3,a);SU.drift.value=T*.004;
 sc.fog.color.copy(SU.hor.value).multiplyScalar(.92);const skyC=SU.zen.value.clone().lerp(SU.hor.value,.55);
 hemi.color.copy(skyC);hemi.groundColor.set(0x4c4a30).multiplyScalar(.25+.75*day);hemi.intensity=inside?.13:1.1;
 winL.forEach((l,i)=>{const sunny=(i?1:-1)===Math.sign(d.z);l.color.copy(skyC).lerp(col,sunny?.35:.1);l.intensity=lerp(.12,sunny?3.6:3,day)});
 const reach=x.li?clamp(x.li.D/1.4,.12,1):0;bounce.forEach((l,i)=>{l.color.copy(col).multiply(cA.setRGB(1,.93,.82));l.intensity=I0*reach*.05;l.position.z=Math.sign(d.z)*HALF*(1-reach*.7)});
 const nite=1-day;lamps.forEach(l=>l.intensity=.1+nite*3.4);lampM.color.setRGB(1,.9,.74).multiplyScalar(.75+nite*2.2);sides.forEach(g=>g.userData.strip.color.setRGB(1,.85,.62).multiplyScalar(.5+nite*2));
 VU.sun.value.copy(d);VU.col.value.copy(col).multiplyScalar(I0*(inside?.15:.14));dustM.uniforms.gain.value=inside?5:5;
 if(Math.abs(a-envA)>3||Math.abs(mod(x.rel-envR+180,360)-180)>14){envA=a;envR=x.rel;SU.disc.value=0;envG.material.color.set(0x4a5030).multiplyScalar(.08+.8*day);const o=envT;envT=pm.fromScene(envS,.02);SU.disc.value=1;sc.environment=envT.texture;for(const m of outM){const n=!m.envMap;m.envMap=envT.texture;if(n)m.needsUpdate=true}if(o)o.dispose()}
 sc.environmentIntensity=inside?.07:.42;
 /* the world slides past */
 if(x.bio!==bio){const b=BIO[x.bio]||BIO.gold,f=bio===''||!dt;bio=x.bio;BT=b;if(f)BC.k=1;else BC.k=0}
 if(BT){const k=BC.k?1:Math.min(1,dt*1.2);BC.k=0;gA.value.lerp(new THREE.Color(...BT.a),k);gB.value.lerp(new THREE.Color(...BT.b),k);BC.t=lerp(BC.t,BT.t,k);BC.h=lerp(BC.h,BT.h,k);BC.p=lerp(BC.p,BT.p,k);leafM.color.lerp(new THREE.Color(...BT.l),k);bladeM.color.lerp(new THREE.Color(...BT.g),k);hills.forEach(o=>{const i=o.userData.lay;o.visible=!(x.open&&o.userData.side===x.sea);o.scale.y=Math.max(.02,BC.h*(1+i*.12));o.material.color.lerp(new THREE.Color(...BT.hc).multiplyScalar(1-i*.12),k)})}
 run.value+=dt*(x.back?-19:19);const u=run.value;ties.position.x=-(u%TS);for(const g of rep)g.position.x=-(u%60);sea.visible=!!x.sea;if(x.sea)sea.position.z=411*x.sea;groundM.map.offset.x=groundM.normalMap.offset.x=(u/1600*420)%1;waterN.normalMap.offset.set((u/1600*150+T*.01)%1,T*.02%1);
 const dense=BC.t>.8?.34:1;woods.forEach((w,wi)=>{w.a.forEach((t,i)=>{const cut=(i*37%100)/100>=BC.t*(wi?BC.p:1-BC.p)*1.6,X=mod(t.x-u,SPAN)-SPAN/2,y=cut||x.sea&&t.z*x.sea>9||!inside&&t.z*pos.z>0&&Math.abs(t.z)<19?-90:GY;const Z=Math.sign(t.z)*(7+(Math.abs(t.z)-7)*dense),k=t.s*(dense<1&&wi?1.35:1);put(w.l,i,X,y,Z,k,t.r);put(w.t,i,X,y,Z,k,t.r)});w.l.instanceMatrix.needsUpdate=w.t.instanceMatrix.needsUpdate=true})
 const pi=s.seat*4+s.col;if(pi!==picked){if(picked>=0)heads.setColorAt(picked,CREAM);heads.setColorAt(pi,PICK);picked=pi;heads.instanceColor.needsUpdate=true}
 if(msg!==lastSign){lastSign=msg;const g=sign.getContext('2d');g.fillStyle='#0a0705';g.fillRect(0,0,512,96);g.fillStyle='#ff9a2e';g.font='600 46px "Hanken Grotesk",Arial,sans-serif';g.textAlign='center';g.textBaseline='middle';g.fillText(msg,256,51,490);signT.needsUpdate=true}
 /* eye adapts: brighter picture inside, darker outside */
 const e=inside?rn(a,[[-6,1.1],[2,1.55],[12,1.3],[40,1.2]]):rn(a,[[-6,1.3],[2,1.25],[12,.92],[40,.78]]);expo=k===1?e:lerp(expo,e,Math.min(1,dt*2.5));r.toneMappingExposure=expo;
 /* glare when the sun is truly in your eyes */
 let g=0;if(inside&&up&&Math.abs(d.z)>.02){const t=(Math.sign(d.z)*HALF-pos.z)/d.z;if(inWin(pos.x+d.x*t,pos.y+d.y*t))g=1}const v=pos.clone().addScaledVector(d,50).project(cam),front=v.z<1;if(!front||Math.abs(v.x)>1.3||Math.abs(v.y)>1.4)g*=0;glare+=(g-glare)*(dt?Math.min(1,dt*8):1);glareEl.style.opacity=glare*.3;glareEl.style.setProperty('--gx',(v.x+1)*50+'%');glareEl.style.setProperty('--gy',(1-v.y)*50+'%');
 dust.visible=up&&!!x.li;if(dust.visible&&sun.shadow.map)VU.tS.value=sun.shadow.map.texture;
 comp.render(dt||.016);
 if(dt){slow=slow*.94+(dt>.036?1:0)*.06;if(slow>.7&&q<3){q++;slow=0;if(q===1){VU.steps.value=16}if(q===2){sun.shadow.mapSize.set(2048,2048);sun.shadow.map?.dispose();sun.shadow.map=null;VU.tS.value=blank;ao.setQualityMode('Performance')}if(q===3){ao.setQualityMode('Performance');VU.steps.value=11}api.size()}}
 }};
api.size();return api}

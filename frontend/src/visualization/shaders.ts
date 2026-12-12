// GLSL snippets shared by the underwater materials: value noise / fbm and animated caustics.
import * as THREE from "three";

export const NOISE_GLSL = /* glsl */ `
float h21(vec2 p){ p = fract(p*vec2(123.34, 456.21)); p += dot(p, p+45.32); return fract(p.x*p.y); }
float vnoise(vec2 p){ vec2 i=floor(p), f=fract(p); vec2 u=f*f*(3.0-2.0*f);
  return mix(mix(h21(i), h21(i+vec2(1,0)), u.x), mix(h21(i+vec2(0,1)), h21(i+vec2(1,1)), u.x), u.y); }
float fbm(vec2 p){ float a=0.5, s=0.0; for(int i=0;i<5;i++){ s+=a*vnoise(p); p*=2.03; a*=0.5; } return s; }
float h31(vec3 p){ p = fract(p*0.3183099+vec3(0.1,0.2,0.3)); p*=17.0; return fract(p.x*p.y*p.z*(p.x+p.y+p.z)); }
float vnoise3(vec3 x){ vec3 i=floor(x), f=fract(x); f=f*f*(3.0-2.0*f);
  return mix(mix(mix(h31(i+vec3(0,0,0)),h31(i+vec3(1,0,0)),f.x), mix(h31(i+vec3(0,1,0)),h31(i+vec3(1,1,0)),f.x),f.y),
             mix(mix(h31(i+vec3(0,0,1)),h31(i+vec3(1,0,1)),f.x), mix(h31(i+vec3(0,1,1)),h31(i+vec3(1,1,1)),f.x),f.y), f.z); }
float fbm3(vec3 p){ float a=0.5, s=0.0; for(int i=0;i<4;i++){ s+=a*vnoise3(p); p*=2.07; a*=0.5; } return s; }
// animated caustics: two warped voronoi-like layers
float causticLayer(vec2 p, float t){
  vec2 q = p + vec2(sin(t*0.7+p.y*0.9), cos(t*0.6+p.x*0.8))*0.35;
  vec2 i=floor(q), f=fract(q); float md=8.0;
  for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){ vec2 g=vec2(float(x),float(y));
    vec2 o = 0.5+0.5*sin(t*0.9 + 6.2831*vec2(h21(i+g), h21(i+g+17.0)));
    md = min(md, length(g+o-f)); }
  return pow(1.0-smoothstep(0.0, 0.75, md), 3.0) ;
}
float caustics(vec2 p, float t){ return 0.6*causticLayer(p*0.85, t) + 0.6*causticLayer(p*1.3+11.0, t*1.17); }
`;

export interface UnderwaterUniforms { uTime: { value: number }; uSurfaceY: { value: number }; uCaustic: { value: number } }

export function makeUniforms(): UnderwaterUniforms {
  return { uTime: { value: 0 }, uSurfaceY: { value: 0 }, uCaustic: { value: 1.0 } };
}

/** Patch a MeshStandardMaterial: world position varying + caustics light (fading with depth) +
 *  optional procedural albedo (mode 1 = seabed sand/rock by slope, 2 = rock, 3 = concrete/algae, 4 = rust). */
export function underwaterMaterial(params: THREE.MeshStandardMaterialParameters, uniforms: UnderwaterUniforms, mode = 0,
                                   baseA = new THREE.Color("#c2b280"), baseB = new THREE.Color("#5f5a4c")) {
  const m = new THREE.MeshStandardMaterial(params);
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, uniforms, { uMode: { value: mode }, uA: { value: baseA }, uB: { value: baseB } });
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vWPos; varying vec3 vWNorm;")
      .replace("#include <worldpos_vertex>", "#include <worldpos_vertex>\nvWPos = (modelMatrix * vec4(transformed,1.0)).xyz; vWNorm = normalize(mat3(modelMatrix) * objectNormal);");
    sh.fragmentShader = sh.fragmentShader
      .replace("#include <common>", `#include <common>
uniform float uTime; uniform float uSurfaceY; uniform float uCaustic; uniform int uMode; uniform vec3 uA; uniform vec3 uB;
varying vec3 vWPos; varying vec3 vWNorm;
${NOISE_GLSL}`)
      .replace("#include <color_fragment>", `#include <color_fragment>
{
  vec2 p = vWPos.xz;
  if (uMode == 1) {            // seabed: sand on flat ground, rock on slopes, ripples + speckle
    float slope = 1.0 - clamp(vWNorm.y, 0.0, 1.0);
    float n = fbm(p*0.35); float speck = vnoise(p*9.0);
    float rip = 0.5 + 0.5*sin(dot(p, vec2(0.83, 0.55))*5.2 + fbm(p*0.6)*4.0);
    vec3 sand = mix(uA*0.82, uA*1.08, n) * (0.93 + 0.1*rip) * (0.95 + 0.1*speck);
    vec3 rock = mix(uB*0.7, uB*1.2, fbm(p*1.7)) ;
    float r = smoothstep(0.18, 0.42, slope + 0.25*(n-0.5));
    vec3 col = mix(sand, rock, r);
    col = mix(col, col*vec3(0.75,0.95,0.7), smoothstep(0.55, 0.8, fbm(p*0.15+3.0))*0.6*(1.0-r));   // algae patches
    diffuseColor.rgb = col;
  } else if (uMode == 2) {     // rock
    vec3 q = vWPos*1.3; float n = fbm3(q); float m = fbm3(q*3.1);
    vec3 col = mix(uB*0.65, uB*1.25, n) * (0.85 + 0.3*m);
    col = mix(col, vec3(0.32,0.42,0.28), smoothstep(0.55,0.75, vWNorm.y*0.6 + fbm3(q*0.5)*0.6)*0.55);   // algae on top
    diffuseColor.rgb = col;
  } else if (uMode == 3) {     // concrete with marine growth near the seabed / on top
    float n = fbm3(vWPos*2.0);
    vec3 col = mix(uA*0.8, uA*1.1, n);
    float growth = smoothstep(0.45, 0.8, fbm3(vWPos*0.8) + 0.25*vWNorm.y);
    col = mix(col, vec3(0.24,0.34,0.2), growth*0.85);
    float barn = step(0.82, vnoise(vWPos.xz*9.0 + vWPos.y*7.0));                 // barnacle speckles
    col = mix(col, vec3(0.78,0.76,0.68), barn*0.5);
    col *= 0.85 + 0.3*fbm3(vWPos*vec3(0.6, 3.0, 0.6));                            // vertical streaks
    diffuseColor.rgb = col;
  } else if (uMode == 4) {     // rusty wreck steel
    float n = fbm3(vWPos*1.5); float s = fbm3(vWPos*6.0);
    vec3 rust = mix(vec3(0.33,0.16,0.08), vec3(0.55,0.28,0.12), n);
    vec3 col = mix(uB, rust, smoothstep(0.35, 0.65, n + 0.3*s));
    col = mix(col, vec3(0.25,0.33,0.22), smoothstep(0.6, 0.85, fbm3(vWPos*0.7)+0.2*vWNorm.y)*0.6);
    diffuseColor.rgb = col;
  }
}`)
      .replace("#include <emissivemap_fragment>", `#include <emissivemap_fragment>
{
  float depth = max(uSurfaceY - vWPos.y, 0.0);
  float att = exp(-depth*0.075) * clamp(vWNorm.y*0.8+0.35, 0.0, 1.0);
  float c = caustics(vWPos.xz*0.55, uTime*0.9);
  totalEmissiveRadiance += diffuseColor.rgb * c * att * 1.1 * uCaustic * vec3(0.85, 1.0, 0.95);
}`);
  };
  return m;
}

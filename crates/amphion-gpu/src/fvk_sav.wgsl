// Rank-one FvK stretching energy V = k/4 (sum a_i q_i^2)^2.
// SAV midpoint uses g = grad(V)/sqrt(2V+c0), r' = g dot q'.
// A passive Risse servo removes positive auxiliary-energy drift before forcing.
struct Config { dt: f32, k: f32, frames: u32, unused: u32 }
@group(0) @binding(0) var<uniform> cfg: Config;
@group(0) @binding(1) var<storage, read> drive: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<f32>;
@group(0) @binding(3) var<storage, read_write> audio: array<f32>;
var<workgroup> q_curr: array<f32,256>;
var<workgroup> q_next: array<f32,256>;
var<workgroup> sums: array<vec4<f32>,256>;
var<workgroup> auxiliary: f32;
fn reduce(i: u32) {
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        if (i < stride) { sums[i] += sums[i + stride]; }
        workgroupBarrier();
    }
}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) i: u32) {
    q_curr[i] = state[i];
    var p = state[256u+i];
    if (i == 0u) { auxiliary = state[512]; }
    workgroupBarrier();
    let a = 1.0 + f32(i % 7u) / 7.0;
    let w = 6.28318530718 * (55.0 + 17.0 * f32(i));
    let dt = cfg.dt;
    let inv = 1.0 / (1.0 + dt * 3.0 + dt*dt*w*w*0.25);
    for (var frame = 0u; frame < cfg.frames; frame++) {
        let q = q_curr[i];
        sums[i] = vec4<f32>(a*q*q,0.0,0.0,0.0);
        reduce(i);
        let root_energy = sqrt(1.0 + 0.5*cfg.k*sums[0].x*sums[0].x);
        let g = cfg.k*sums[0].x*a*q/root_energy;
        if (i == 0u) { auxiliary = min(auxiliary, root_energy); }
        workgroupBarrier();
        let force = drive[frame] / sqrt(f32(i)+1.0);
        let base = (dt*p + dt*dt*0.5*(force-w*w*q-g*auxiliary))*inv;
        let factor = dt*dt*0.25*g*inv;
        sums[i] = vec4<f32>(g*base,g*factor,0.0,0.0);
        reduce(i);
        let dq = base-factor*sums[0].x/(1.0+sums[0].y);
        q_next[i] = q+dq;
        p = 2.0*dq/dt-p;
        sums[i] = vec4<f32>(g*dq,p*0.125,p*select(-0.125,0.125,i%2u==0u),0.0);
        reduce(i);
        if (i == 0u) {
            auxiliary += sums[0].x;
            audio[frame*2u] = drive[frame]*0.36 + sums[0].y;
            audio[frame*2u+1u] = drive[frame]*0.34 + sums[0].z;
        }
        workgroupBarrier();
        q_curr[i] = q_next[i];
        workgroupBarrier();
    }
    sums[i] = vec4<f32>(0.5*(p*p+w*w*q_curr[i]*q_curr[i]),0.0,0.0,0.0);
    reduce(i);
    if (i == 0u) { audio[512] = sums[0].x+0.5*(auxiliary*auxiliary-1.0); }
    state[i] = q_curr[i];
    state[256u+i] = p;
    if (i == 0u) { state[512] = auxiliary; }
}

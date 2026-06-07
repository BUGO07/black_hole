const TRAIL_SIZE: u32 = 64u;

struct Params {
    width: u32,
    height: u32,
    iTime: f32,
    ray_count: u32,
};

struct Ray {
    pos: vec2<f32>,
    dir: vec2<f32>,
    trail: array<vec2<f32>, 64u>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var outputTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<storage, read> rays: array<Ray>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) global_ix: vec3<u32>) {
    let res = vec2<f32>(f32(params.width), f32(params.height));
    let screen_coord = vec2<f32>(global_ix.xy) + vec2<f32>(0.5);
    let viewport_size = min(res.x, res.y);
    let uv: vec2<f32> = (screen_coord - res * 0.5) / viewport_size;

    var fragColor = vec3<f32>(0.0);
    let blackhole = vec2<f32>(0.0);
    let x = uv.x - blackhole.x;
    let y = uv.y - blackhole.y;
    let r = 0.1;

    if x * x + y * y <= r * r {
        fragColor = vec3<f32>(1.0);
    }

    for (var i = 0u; i < params.ray_count; i++) {
        let ray_pos = rays[i].pos;
        let x = uv.x - ray_pos.x;
        let y = uv.y - ray_pos.y;
        let size = 0.0015;
        if x * x + y * y <= size * size {
            fragColor = vec3<f32>(1.0);
        }
        for (var j = 0u; j < TRAIL_SIZE; j++) {
            let pos = rays[i].trail[j];
            let x = uv.x - pos.x;
            let y = uv.y - pos.y;
            if x * x + y * y <= size * size {
                fragColor = vec3<f32>((f32(j) + 1) / f32(TRAIL_SIZE));
            }
        }
    }

    textureStore(outputTex, vec2<i32>(global_ix.xy), vec4<f32>(fragColor, 1.0));
}

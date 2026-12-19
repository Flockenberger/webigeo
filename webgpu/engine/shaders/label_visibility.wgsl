// Per label, the fraction of its in-place box that is not behind terrain. One thread per probe,
// read back on the CPU a frame or two later: the placement uses it to move a label that cannot be
// read where it stands onto a leader line, which needs the answer on the CPU, not per fragment.

struct Probe {
    box_min : vec2f,
    box_max : vec2f,
    ndc_z   : f32,
    _pad0   : f32,
    _pad1   : f32,
    _pad2   : f32,
}

struct Params {
    count : u32,
    grid  : u32,
    _pad0 : u32,
    _pad1 : u32,
}

@group(0) @binding(0) var<storage, read> probes         : array<Probe>;
@group(0) @binding(1) var<storage, read_write> results  : array<f32>;
@group(0) @binding(2) var<uniform> params               : Params;
@group(1) @binding(0) var depth_texture                 : texture_2d<f32>;

@compute @workgroup_size(64)
fn computeMain(@builtin(global_invocation_id) global_id : vec3u) {
    let index = global_id.x;

    if (index >= params.count) {
        return;
    }

    let probe = probes[index];
    let size = vec2i(textureDimensions(depth_texture, 0));
    let grid = i32(max(params.grid, 1u));

    var visible = 0u;
    var total = 0u;

    for (var y = 0; y < grid; y = y + 1) {
        for (var x = 0; x < grid; x = x + 1) {
            let t = (vec2f(f32(x), f32(y)) + vec2f(0.5)) / f32(grid);
            let pixel = vec2i(mix(probe.box_min, probe.box_max, t));

            if (pixel.x < 0 || pixel.y < 0 || pixel.x >= size.x || pixel.y >= size.y) {
                continue;
            }

            total = total + 1u;

            // The test render_labels.wgsl applies per fragment, asked of the box as a whole.
            let terrain = textureLoad(depth_texture, pixel, 0).r;
            let bias = probe.ndc_z * 0.002;

            if (probe.ndc_z >= terrain - bias) {
                visible = visible + 1u;
            }
        }
    }

    // A box entirely off screen is not being hidden by terrain.
    if (total == 0u) {
        results[index] = 1.0;
        return;
    }

    results[index] = f32(visible) / f32(total);
}

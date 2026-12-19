///use util/camera_config

@group(0) @binding(0) var<uniform> camera: camera_config;

struct LeaderLineInstance {
    start_screen     : vec2f,
    end_screen       : vec2f,
    color            : vec4f,
    ndc_z            : f32,
    line_width_px    : f32,
    depth_tested     : f32,
    leader_check     : f32,
    outline_color    : vec4f,
    outline_width_px : f32,
    _pad3            : f32,
    leader_start     : vec2f,
    leader_end       : vec2f,
    _pad4            : f32,
    _pad5            : f32,
}

@group(1) @binding(0) var<storage, read> lines : array<LeaderLineInstance>;
@group(2) @binding(0) var depth_texture         : texture_2d<f32>;

struct VertexOut {
    @builtin(position) position : vec4f,
    @location(0)       color    : vec4f,
    @location(1)       ndc_z    : f32,
    @location(2)       depth_tested : f32,
    @location(3)       outline_color : vec4f,
    // Signed position across the quad, -1 and 1 on the outer edges.
    @location(4)       edge     : f32,
    @location(5)       half_extent_px : f32,
    @location(6)       half_line_px   : f32,
    @location(7)       leader_check : f32,
    @location(8)       leader_start : vec2f,
    @location(9)       leader_end   : vec2f,
}

// True only when terrain stands in front of every point of the leader; returns as soon as one
// sample is visible. Same test as the fragment path below, asked of the segment as a whole.
fn leader_fully_occluded(start_px: vec2f, end_px: vec2f, ndc_z: f32) -> bool {
    let bounds = vec2i(textureDimensions(depth_texture, 0)) - vec2i(1);
    let bias = ndc_z * 0.002;

    for (var i = 0u; i < 16u; i = i + 1u) {
        let t = (f32(i) + 0.5) / 16.0;
        let px = clamp(vec2i(mix(start_px, end_px, t)), vec2i(0), bounds);

        if (ndc_z >= textureLoad(depth_texture, px, 0).r - bias) {
            return false;
        }
    }

    return true;
}

@vertex
fn vertexMain(@builtin(vertex_index) vid: u32) -> VertexOut {
    let line_idx   = vid / 6u;
    let corner_idx = vid % 6u;
    let l          = lines[line_idx];

    let dir = l.end_screen - l.start_screen;
    let len = max(length(dir), 0.0001);
    let tangent = dir / len;

    let half_line   = l.line_width_px * 0.5;
    let half_extent = half_line + max(l.outline_width_px, 0.0);
    let normal      = vec2f(-tangent.y, tangent.x) * half_extent;

    // 0,1: along the line (0 = start, 1 = end); 2: which side of the line (-0.5 / 0.5)
    var corners = array<vec2f, 6>(
        vec2f(0.0, -0.5), vec2f(1.0, -0.5), vec2f(0.0, 0.5),
        vec2f(1.0, -0.5), vec2f(1.0, 0.5),  vec2f(0.0, 0.5),
    );
    let c = corners[corner_idx];

    // Extend the ends by the outline so the cap is outlined too, not cut flat.
    let along = mix(l.start_screen, l.end_screen, c.x) + tangent * (c.x * 2.0 - 1.0) * max(l.outline_width_px, 0.0);
    let px = along + normal * (c.y * 2.0);
    let ndc = (px / camera.viewport_size) * 2.0 - vec2f(1.0);

    var out: VertexOut;
    out.position = vec4f(ndc.x, -ndc.y, l.ndc_z, 1.0);
    out.color    = l.color;
    out.ndc_z    = l.ndc_z;
    out.depth_tested = l.depth_tested;
    out.outline_color = l.outline_color;
    out.edge = c.y * 2.0;
    out.half_extent_px = half_extent;
    out.half_line_px = half_line;
    out.leader_check = l.leader_check;
    out.leader_start = l.leader_start;
    out.leader_end = l.leader_end;
    return out;
}

struct FragOut { @location(0) color: vec4f }

@fragment
fn fragmentMain(in: VertexOut) -> FragOut {
    let terrain_d = textureLoad(depth_texture, vec2i(in.position.xy), 0).r;

    let bias = in.ndc_z * 0.002;
    if (in.depth_tested > 0.5 && in.ndc_z < terrain_d - bias) {
        discard;
    }

    // Plates and brackets are drawn at the label, not along the leader, so they need the leader's
    // own visibility rather than their own to disappear together with the text they decorate.
    if (in.leader_check > 0.5 && leader_fully_occluded(in.leader_start, in.leader_end, in.ndc_z)) {
        discard;
    }

    let distance_px = abs(in.edge) * in.half_extent_px;

    // Core of the line, then the outline band, then a soft outer edge for antialiasing.
    let core  = 1.0 - smoothstep(in.half_line_px - 0.5, in.half_line_px + 0.5, distance_px);
    let inside = 1.0 - smoothstep(in.half_extent_px - 0.5, in.half_extent_px + 0.5, distance_px);

    let rgb   = mix(in.outline_color.rgb, in.color.rgb, core);
    let alpha = mix(in.outline_color.a, in.color.a, core) * inside;

    if (alpha < 0.01) {
        discard;
    }

    var out: FragOut;
    out.color = vec4f(rgb * alpha, alpha);
    return out;
}

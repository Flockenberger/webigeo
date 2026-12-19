///use util/camera_config

@group(0) @binding(0) var<uniform> camera: camera_config;

struct LabelParams 
{
    px_range             : f32,
    outline_width_px     : f32,
    terrain_fade_range_m : f32,
    terrain_bias_m       : f32,
    outline_color        : vec4f,
}

struct GlyphInstance
 {
    screen_pos : vec2f,
    size       : vec2f,
    uv_min     : vec2f,
    uv_max     : vec2f,
    color        : vec4f,
    ndc_z        : f32,
    view_dist    : f32,
    depth_tested : f32,
    leader_check : f32,
    leader_start : vec2f,
    leader_end   : vec2f,
    is_icon      : f32,
    _pad0        : f32,
    _pad1        : f32,
    _pad2        : f32,
}

@group(1) @binding(0) var<storage, read> glyphs : array<GlyphInstance>;
@group(1) @binding(1) var msdf_atlas             : texture_2d<f32>;
@group(1) @binding(2) var msdf_sampler           : sampler;
@group(1) @binding(3) var<uniform> params        : LabelParams;
@group(1) @binding(4) var icon_atlas             : texture_2d<f32>;
@group(2) @binding(0) var depth_texture          : texture_2d<f32>;

struct VertexOut {
    @builtin(position) position : vec4f,
    @location(0)       uv      : vec2f,
    @location(1)       color   : vec4f,
    @location(2)       ndc_z   : f32,
	@location(3)       view_dist : f32,
	@location(4)       depth_tested : f32,
	@location(5)       leader_check : f32,
	@location(6)       leader_start : vec2f,
	@location(7)       leader_end   : vec2f,
	@location(8)       is_icon      : f32,
}

// True only when terrain stands in front of every point of the leader; returns as soon as one
// sample is visible. The whole leader sits at the anchor's depth, so this is the test the leader
// shader applies per fragment, asked of the segment as a whole. It fires because a mountain close
// enough to the camera rises above the true horizon: the band above the horizon is then not sky
// but rock, and a label placed there is drawn over the mountain that hides the peak it names.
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
    let glyph_idx  = vid / 6u;
    let corner_idx = vid % 6u;
    let g          = glyphs[glyph_idx];

    var corners = array<vec2f, 6>(
        vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0),
        vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0),
    );
    let corner = corners[corner_idx];
    let px     = g.screen_pos + corner * g.size;
    let ndc    = (px / camera.viewport_size) * 2.0 - vec2f(1.0);

    var out: VertexOut;
    out.position = vec4f(ndc.x, -ndc.y, g.ndc_z, 1.0);
    out.uv       = mix(g.uv_min, g.uv_max, corner);
    out.color    = g.color;
    out.ndc_z    = g.ndc_z;
	out.view_dist = g.view_dist;
	out.depth_tested = g.depth_tested;
	out.leader_check = g.leader_check;
	out.leader_start = g.leader_start;
	out.leader_end = g.leader_end;
	out.is_icon = g.is_icon;
    return out;
}

fn sample_msdf(texcoord: vec2f) -> f32 {
    let c = textureSample(msdf_atlas, msdf_sampler, texcoord);
    return max(min(c.r, c.g), min(max(c.r, c.g), c.b));
}

struct FragOut { @location(0) color: vec4f }

@fragment
fn fragmentMain(in: VertexOut) -> FragOut {
    
	//Terrain depth occlusion
    let terrain_d = textureLoad(depth_texture, vec2i(in.position.xy), 0).r;

    //let ndc_xy = (in.position.xy / camera.viewport_size) * 2.0 - vec2f(1.0);
    //let recon_ndc = vec3f(ndc_xy.x, ndc_xy.y, 1-terrain_d);

    //let local4    = camera.inv_view_proj_matrix * vec4f(recon_ndc, 1.0);
    //let local_pos = local4.xyz / local4.w;
    //let terrain_dist = -length(local_pos);

    //let occlusion_diff = terrain_dist - in.view_dist; // positive => terrain is closer = occluding
    //let eased_diff   = max(occlusion_diff - params.terrain_bias_m, 0.0);
    //let terrain_alpha = 1.0 - smoothstep(0.0, max(params.terrain_fade_range_m, 0.001), eased_diff);
	let terrain_alpha = 1.0;
	
	//fade is nice, but kill the label when its behind a mountian regardless
	let bias = in.ndc_z * 0.002;
    if (in.depth_tested > 0.5 && in.ndc_z < terrain_d - bias) {
        discard;
    }

    // A displaced label whose leader is culled along its whole length points at a feature that is
    // completely behind terrain, so the text is dropped with it.
    if (in.leader_check > 0.5 && leader_fully_occluded(in.leader_start, in.leader_end, in.ndc_z)) {
        discard;
    }

    //MSDF antialiasing
	//as per the webgpu example: https://webgpu.github.io/webgpu-samples/?sample=textRenderingMsdf#msdfText.wgsl
    let sz = vec2f(textureDimensions(msdf_atlas, 0));
	let dx = sz.x * length(vec2f(dpdx(in.uv.x), dpdy(in.uv.x)));
	let dy = sz.y * length(vec2f(dpdx(in.uv.y), dpdy(in.uv.y)));

	let denom = max(dx * dx + dy * dy, 1e-5);
	let toPixels = params.px_range * inverseSqrt(denom);

    let sigDist = sample_msdf(in.uv) - 0.5;
    let pxDist  = sigDist * toPixels;

    let fill_alpha    = smoothstep(-0.5, 0.5, pxDist);
    let outline_alpha = smoothstep(-0.5, 0.5, pxDist + params.outline_width_px);

    var rgb   = mix(params.outline_color.rgb, in.color.rgb, fill_alpha);
    var alpha = outline_alpha * in.color.a * terrain_alpha;

    // Sampled with an explicit level: textureSample and the derivatives above are only legal in
    // uniform control flow, which an is_icon branch is not.
    if (in.is_icon > 0.5) {
        let icon = textureSampleLevel(icon_atlas, msdf_sampler, in.uv, 0.0);
        rgb = icon.rgb;
        alpha = icon.a * in.color.a * terrain_alpha;
    }

    if (alpha < 0.01) {
        discard;
    }

    var out: FragOut;
    out.color = vec4f(rgb * alpha, alpha);
    return out;
}
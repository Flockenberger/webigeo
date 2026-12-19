#include "HybridPlacementStrategy.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

namespace webgpu_engine {

std::array<LabelTypeSettings, label_type_count> default_label_type_settings()
{
    using Type = nucleus::vector_tile::PointOfInterest::Type;
    std::array<LabelTypeSettings, label_type_count> settings {};

    settings[size_t(Type::Unknown)] = { 0.5f, 0.0f, false, LabelModePreference::Automatic };
    settings[size_t(Type::Peak)] = { 1.0f, 0.0f, false, LabelModePreference::Automatic };
    settings[size_t(Type::Settlement)] = { 1.0f, 0.35f, false, LabelModePreference::Automatic };
    settings[size_t(Type::AlpineHut)] = { 0.8f, 0.05f, false, LabelModePreference::Automatic };
    settings[size_t(Type::Webcam)] = { 0.6f, 0.0f, false, LabelModePreference::Automatic };

    return settings;
}

online_temporal::Weights default_hybrid_weights()
{
    online_temporal::Weights weights;
    weights.w_offset = 0.35f;

    return weights;
}

namespace {

    constexpr float anchor_velocity_smoothing_s = 0.1f;

    inline float move_towards(float current, float target, float max_delta)
    {
        if (std::abs(target - current) <= max_delta) {
            return target;
        }

        return current + (target > current ? max_delta : -max_delta);
    }

    inline float unity_normalize(float value, float minimum, float maximum)
    {
        const float range = maximum - minimum;
        return range > 1.0e-6f ? (value - minimum) / range : 0.0f;
    }

    inline float measure_width(const std::vector<uint32_t>& codepoints, const FontAtlasMetrics& atlas, float scale)
    {
        float width = 0.0f;

        for (uint32_t codepoint : codepoints) {
            auto it = atlas.glyphs.find(codepoint);
            width += (it == atlas.glyphs.end() ? 8.0f : it->second.advance) * scale;
        }

        return width;
    }

    inline bool rectangles_overlap(const LabelScreenRect& a, const LabelScreenRect& b)
    {
        return a.min.x < b.max.x && b.min.x < a.max.x && a.min.y < b.max.y && b.min.y < a.max.y;
    }

    inline uint64_t hash_bits(uint64_t hash, uint32_t bits) { return (hash ^ uint64_t(bits)) * 1099511628211ull; }

    inline uint64_t hash_float(uint64_t hash, float value)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));

        return hash_bits(hash, bits);
    }

    inline uint64_t hash_int(uint64_t hash, int value) { return hash_bits(hash, uint32_t(value)); }

    // Everything besides the camera and the label set that changes what the solve means. Without
    // it, editing a weight while the camera sits still left the cached layout on screen until the
    // camera moved again.
    inline uint64_t solve_parameter_signature(
        const HybridPlacementStrategy::Parameters& params, const LabelAppearanceParameters& appearance, int row_count, float region_width)
    {
        uint64_t hash = 1469598103934665603ull;
        const auto& weights = params.weights;

        for (float value : { weights.w_row, weights.w_dist, weights.w_row_delta, weights.w_offset, weights.w_center, weights.delta_w1, weights.delta_w2,
                 weights.delta_w3, weights.reward_visible, weights.reward_invisible }) {
            hash = hash_float(hash, value);
        }

        for (float value : { params.boundary_label_gap_px, params.max_solve_ms, params.prominence_elevation_weight, params.prominence_distance_weight,
                 params.prominence_score_weight, appearance.label_scale, region_width, params.band_hysteresis, params.min_row_s, params.band_range_smoothing_s,
                 params.band_look_ahead_s }) {
            hash = hash_float(hash, value);
        }

        for (int value : { params.visible_frames, params.invisible_frames, row_count, weights.visibility_optimization ? 1 : 0 }) {
            hash = hash_int(hash, value);
        }

        for (const auto& type : params.types) {
            hash = hash_float(hash, type.prominence_weight);
            hash = hash_float(hash, type.prominence_bias);
        }

        return hash;
    }

    // Shortens a label to fit `max_width`, ending it with an ellipsis, initially that sounded like a nice idea
    // but absolutely unusable for maps
    // inline std::vector<uint32_t> truncate_to_width(const std::vector<uint32_t>& codepoints, const FontAtlasMetrics& atlas, float scale, float max_width)
    //{
    //    const auto advance_of = [&](uint32_t codepoint) {
    //        auto it = atlas.glyphs.find(codepoint);
    //        return (it == atlas.glyphs.end() ? 8.0f : it->second.advance) * scale;
    //    };
    //
    //    std::vector<uint32_t> suffix;
    //    if (atlas.glyphs.count(0x2026)) {
    //        suffix = { 0x2026 }; // horizontal ellipsis
    //
    //    } else {
    //        suffix = { '.', '.', '.' };
    //    }
    //
    //    float suffix_width = 0.0f;
    //
    //    for (uint32_t codepoint : suffix) {
    //        suffix_width += advance_of(codepoint);
    //    }
    //
    //    std::vector<uint32_t> result;
    //    result.reserve(codepoints.size());
    //    float width = 0.0f;
    //
    //    for (uint32_t codepoint : codepoints) {
    //        const float advance = advance_of(codepoint);
    //
    //        if (width + advance + suffix_width > max_width) {
    //            break;
    //        }
    //
    //        result.push_back(codepoint);
    //        width += advance;
    //    }
    //
    //    if (result.size() == codepoints.size()) {
    //        return result;
    //    }
    //
    //    result.insert(result.end(), suffix.begin(), suffix.end());
    //    return result;
    //}

    inline void emit_glyphs(const std::vector<uint32_t>& codepoints,
        glm::vec2 origin,
        float ndc_z,
        float view_dist,
        bool depth_tested,
        const FontAtlasMetrics& atlas,
        const LabelAppearanceParameters& appearance,
        bool icon,
        glm::vec4 icon_uv,
        glm::vec4 color,
        float alpha,
        PlacementOutput& out)
    {
        if (icon) {
            const float extent = label_icon_extent(atlas, appearance);

            out.glyph_instances.push_back({
                .screen_pos = origin,
                .size = { extent, extent },
                .uv_min = { icon_uv.x, icon_uv.y },
                .uv_max = { icon_uv.z, icon_uv.w },
                .color = { color.x, color.y, color.z, alpha },
                .ndc_z = ndc_z,
                .view_dist = view_dist,
                .depth_tested = depth_tested ? 1.0f : 0.0f,
                .is_icon = 1.0f,
            });

            return;
        }

        float pen_x = origin.x;

        for (uint32_t codepoint : codepoints) {
            auto it = atlas.glyphs.find(codepoint);

            if (it == atlas.glyphs.end()) {
                pen_x += 8.0f * appearance.label_scale;
                continue;
            }

            const auto& metrics = it->second;

            out.glyph_instances.push_back({
                .screen_pos = { pen_x + metrics.offset.x * appearance.label_scale, origin.y + metrics.offset.y * appearance.label_scale },
                .size = metrics.size * appearance.label_scale,
                .uv_min = metrics.uv_min,
                .uv_max = metrics.uv_max,
                .color = { color.x, color.y, color.z, alpha },
                .ndc_z = ndc_z,
                .view_dist = view_dist,
                .depth_tested = depth_tested ? 1.0f : 0.0f,
            });

            pen_x += metrics.advance * appearance.label_scale;
        }
    }

} // namespace

void HybridPlacementStrategy::place(const std::vector<const LabelData*>& labels, const PlacementContext& context, PlacementOutput& out)
{
    const uboCameraConfig& cam = context.camera;
    const FontAtlasMetrics& atlas = context.atlas;
    const LabelAppearanceParameters& appearance = context.appearance;
    const auto& params = m_params;

    out.glyph_instances.clear();
    out.leader_lines.clear();
    out.visibility_probes.clear();

    ++m_frame;

    const float dt = std::max(context.dt, 0.0f);
    m_time_s += double(dt);

    const glm::mat4 view_projection = cam.view_proj_matrix;
    const glm::vec2 viewport = cam.viewport_size;

    if (viewport.x <= 0.0f || viewport.y <= 0.0f) {
        return;
    }

    const bool camera_still = update_camera_still(cam);

    // The tracker derives appearances, mode switches and residual movement itself from what the
    // drawing loop records; only the row changes are this algorithm's to count.
    m_temporal.begin_frame(camera_still, std::max(0.5f * atlas.line_height * appearance.label_scale, 1.0f));
    m_placement_stats.row_changes = 0;
    m_placement_stats.forced_row_changes = 0;
    m_depth_cue.begin_frame();

    float line_height = atlas.line_height * appearance.label_scale;

    if (line_height <= 0.0f) {
        float tallest = 0.0f;

        for (const auto& [codepoint, metrics] : atlas.glyphs) {
            tallest = std::max(tallest, metrics.size.y);
        }

        line_height = tallest * appearance.label_scale;
    }

    if (line_height <= 0.0f) {
        return;
    }

    // Every pixel parameter is authored at the reference presentation and converted to the current
    // one here, so the settings describe a layout rather than a pixel count. Spacing that separates
    // text tracks the glyphs; distances that carve up the screen track the viewport. The crowding
    // radius is the one that matters most: left in raw pixels it covers a different visual angle on
    // every monitor, and it decides which labels get displaced.
    const float view_scale = viewport.y / reference_viewport_height_px;
    const float text_scale = std::max(appearance.label_scale, 0.01f) / reference_label_scale;

    const float row_spacing = params.row_spacing_px * text_scale;
    const float label_padding = params.label_padding_px * text_scale;
    const float label_vertical_offset = params.label_vertical_offset_px * text_scale;
    const float boundary_label_gap = params.boundary_label_gap_px * text_scale;
    const float min_label_width = params.min_label_width_px * text_scale;

    const float horizon_margin = params.horizon_margin_px * view_scale;
    const float min_usable_region_height = params.min_usable_region_height_px * view_scale;
    const float region_follow_rate = params.region_follow_rate_px_per_s * view_scale * dt;
    const float min_leader_length = params.min_leader_length_px * view_scale;
    const float crowding_radius = params.crowding_radius_px * view_scale;

    const float row_height = line_height + row_spacing;

    // The probe measures the band the glyphs actually occupy - roughly cap height down to the
    // baseline - not the whole line box, most of which is empty and would dilute the fraction.
    const float text_band_bottom = atlas.base > 0.0f ? atlas.base * appearance.label_scale : line_height;
    const float text_band_top = text_band_bottom * 0.3f;

    // AboveHorizon keeps the region in the sky above the terrain silhouette; FixedStrip is the
    // paper's constant strip at the top of the screen, which is allowed to lie over terrain.
    const bool fixed_region = params.region_mode == LabelingRegionMode::FixedStrip;

    // Where the horizon lands on screen, from exact geometry rather than from the camera basis.
    // The world is a planar mercator space with z up, so every horizontal direction is a point
    // at infinity on the horizon line: projecting the direction vector (w = 0) gives its
    // vanishing point directly. This only uses view_proj_matrix, the same matrix the anchors are
    // projected with, so it cannot disagree with them about handedness or depth range.
    float horizon_y = std::numeric_limits<float>::max();
    bool horizon_visible = false;

    for (int i = 0; i < 16; ++i) {
        const float azimuth = float(i) * (2.0f * M_PI / 16.0f);
        const glm::vec4 clip = view_projection * glm::vec4(std::cos(azimuth), std::sin(azimuth), 0.0f, 0.0f);

        if (clip.w <= 0.0f) {
            continue; // that azimuth points behind the camera
        }

        const glm::vec2 ndc = glm::vec2(clip) / clip.w;

        if (ndc.x < -1.5f || ndc.x > 1.5f) {
            continue; // off to the side, not part of the visible horizon
        }

        horizon_y = std::min(horizon_y, (1.0f - (ndc.y * 0.5f + 0.5f)) * viewport.y);
        horizon_visible = true;
    }

    // horizon_y *is* the camera pitch, expressed in screen space: the horizon sits at the vertical
    // centre when the camera looks along the horizontal and climbs towards the top of the frame as
    // it tilts down. Reading the angle off it rather than out of the camera basis keeps this
    // consistent with the rest of the region geometry, which comes from the same projection, and
    // it accounts for the field of view for free.
    //
    // The strip follows that angle rather than sitting at a fixed depth. Grazing along the terrain
    // puts the horizon low in the frame, and the stack goes deep with it so the leaders stay short
    // and the labels sit near the peaks they name. Tilting down carries the horizon up, and a deep
    // strip would then be buried in the terrain being looked at and would pin everything near the
    // skyline in place, so the stack rises with it.
    const float pitch_factor = horizon_visible ? std::clamp(horizon_y / (viewport.y * 0.5f), 0.0f, 1.0f) : 0.0f;
    const float fixed_region_floor = glm::mix(params.fixed_region_min_floor_px, params.fixed_region_max_floor_px, pitch_factor);

    const float region_height_limit = (fixed_region ? fixed_region_floor : params.max_region_height_px) * view_scale;
    const float region_ceiling = std::min(region_height_limit, viewport.y * 0.5f);

    float region_target = region_ceiling;
    bool region_available = true;

    if (!fixed_region) {
        region_target = std::min(horizon_y - horizon_margin, region_ceiling);
    }

    // Everything below this line is near ground the user is looking across and is always placed
    // in place. It is measured as a fraction of the *visible terrain* rather than of the screen,
    // so the zone follows the viewing angle instead of sitting at a fixed height: tilting the
    // camera up moves the horizon down and the zone with it. It is independent of the region
    // mode - the near ground is worth keeping in place either way.
    const float terrain_top = horizon_visible ? std::clamp(horizon_y, 0.0f, viewport.y) : 0.0f;
    const float inplace_below_y
        = horizon_visible ? terrain_top + (viewport.y - terrain_top) * params.inplace_below_fraction : viewport.y * params.inplace_below_fraction;

    std::vector<Candidate> candidates;
    candidates.reserve(labels.size());

    for (const LabelData* label_ptr : labels) {
        const auto& label = *label_ptr;

        const glm::dvec3 lifted_world = label.world_pos_base + label.up * (double)params.anchor_height_offset_m;
        const glm::dvec3 local_position = lifted_world - glm::dvec3(cam.position);
        const glm::vec4 clip = view_projection * glm::vec4(glm::vec3(local_position), 1.0f);

        if (clip.w <= 0.0f) {
            continue;
        }

        const glm::vec3 ndc = glm::vec3(clip) / clip.w;

        if (ndc.x < -1.0f || ndc.x > 1.0f || ndc.y < -1.0f || ndc.y > 1.0f) {
            continue;
        }

        Candidate candidate;
        glm::vec4 candidate_icon_uv { 0.0f };
        candidate.width = label_icon(atlas, appearance, label.type, candidate_icon_uv)
            ? label_icon_extent(atlas, appearance)
            : measure_width(label.codepoints, atlas, appearance.label_scale);

        if (candidate.width <= min_label_width || candidate.width > viewport.x) {
            continue;
        }

        candidate.label = label_ptr;
        candidate.id = label.stable_id;

        if (context.label_visibility) {
            const auto visibility_it = context.label_visibility->find(label.stable_id);

            if (visibility_it != context.label_visibility->end()) {
                candidate.visibility = visibility_it->second;
            }
        }
        candidate.type = std::min(size_t(label.type), label_type_count - 1);
        candidate.anchor = { (ndc.x * 0.5f + 0.5f) * viewport.x, (1.0f - (ndc.y * 0.5f + 0.5f)) * viewport.y };
        candidate.ndc_z = ndc.z;
        candidate.view_dist = float(glm::length(local_position));
        candidate.distance = clip.w;
        candidate.elevation = float(label.altitude);
        candidate.score = label.importance;

        // Probed whether or not the label ends up drawn: a measurement that stops when the label
        // stops being drawn makes the label reappear, be measured again and vanish again.
        const glm::vec2 inplace_top_left { candidate.anchor.x - candidate.width * 0.5f, candidate.anchor.y - label_vertical_offset - line_height };
        out.visibility_probes.push_back({
            .id = candidate.id,
            .box_min = { inplace_top_left.x, inplace_top_left.y + text_band_top },
            .box_max = { inplace_top_left.x + candidate.width, inplace_top_left.y + text_band_bottom },
            .ndc_z = candidate.ndc_z,
        });

        candidates.push_back(candidate);
    }

    // The region can only be settled once the anchors are known. No anchor may lie inside it: a
    // vertical leader points downwards, so a label above the region could never be displaced and
    // would have to be drawn in place *above* the leader-line stack - which is exactly the split
    // layout (leaders in the middle, plain labels above them) that a fixed region height causes.
    // In FixedStrip mode the strip keeps its height instead and anchors inside it simply stay in
    // place, as in the paper, since shrinking it away from every high anchor would defeat the
    // point of a region that is allowed to cover terrain.
    if (!fixed_region) {
        for (const auto& candidate : candidates) {
            region_target = std::min(region_target, candidate.anchor.y - min_leader_length);
        }
    }

    // Looking down far enough that the horizon has left the frame makes the view a 2D map: there
    // is no sky to hang labels from, and a leader pointing up out of a top-down view is
    // meaningless. Both modes give the region up at the same camera angles - the fixed strip is
    // free to lie over terrain, but it is not free to survive a view that has no horizon at all.
    // Its own height is constant, so the angle has to be judged from the headroom above the
    // horizon rather than from the strip.
    const float horizon_headroom = horizon_visible ? horizon_y - horizon_margin : 0.0f;

    region_available = horizon_visible && horizon_headroom >= min_usable_region_height
        && region_target >= min_usable_region_height;

    // The floor is rate limited only while the region stays available, which is the case the limit
    // exists for: a horizon that shifts with every camera nudge would otherwise drag the whole
    // stack along with it. Gaining or losing the region snaps instead.
    //
    // Easing the floor to zero to give the region up gently was wrong, and visibly so. A row is
    // drawn at `floor - row * row_height`, so winding the floor down to zero walks every displaced
    // label to the top of the screen and off it, and only then are they placed in place - which is
    // far below, where they belonged the whole time. The way back in did the same in reverse.
    // Snapping the floor hands the motion to the per-label transition offset instead, which slides
    // each label from where it was last drawn to where it now belongs: towards its own anchor,
    // rather than the whole stack marching to y = 0 first.
    const float effective_target = region_available ? region_target : 0.0f;

    if (!m_region_initialised || region_available != m_region_was_available) {
        m_region_floor = effective_target;
        m_region_initialised = true;

    } else {
        m_region_floor = move_towards(m_region_floor, effective_target, region_follow_rate);
    }

    m_region_was_available = region_available;

    int rows_that_fit = row_height > 0.0f ? int(m_region_floor / row_height) : 0;
    rows_that_fit = std::min(rows_that_fit, std::max(params.max_rows, 1));

    if (m_region_floor < min_leader_length) {
        rows_that_fit = 0;
    }

    // Eccentricity is needed before the cull, so the selection can protect the centre of view.
    const glm::vec2 screen_centre = viewport * 0.5f;

    for (auto& candidate : candidates) {
        const glm::vec2 relative = (candidate.anchor - screen_centre) / screen_centre;
        const float horizontal = std::abs(relative.x) / std::max(params.focus_half_width, 0.01f);
        const float vertical
            = relative.y < 0.0f ? -relative.y / std::max(params.focus_half_height_above, 0.01f) : relative.y / std::max(params.focus_half_height_below, 0.01f);

        // Chebyshev rather than Euclidean: the focus area is a box, which makes it far easier
        // to predict which labels stay in place than a radius that varies with the aspect ratio.
        candidate.focus_distance = std::max(horizontal, vertical);
    }

    if (!candidates.empty()) {

        float min_distance = candidates.front().distance, max_distance = min_distance;
        float min_elevation = candidates.front().elevation, max_elevation = min_elevation;
        float min_score = candidates.front().score, max_score = min_score;

        for (const auto& candidate : candidates) {
            min_distance = std::min(min_distance, candidate.distance);
            max_distance = std::max(max_distance, candidate.distance);
            min_elevation = std::min(min_elevation, candidate.elevation);
            max_elevation = std::max(max_elevation, candidate.elevation);
            min_score = std::min(min_score, candidate.score);
            max_score = std::max(max_score, candidate.score);
        }

        // Proximity is normalized on a logarithmic scale rather than linearly. What reads as "much
        // closer" is a ratio of distances, not a difference, and a single summit on the far horizon
        // would otherwise compress every label in the valley into the same value. Normalizing the
        // logarithm also makes the measure invariant to the overall scale of the scene: multiply
        // every distance by a constant and nothing changes.
        const float log_min_distance = std::log(std::max(min_distance, 1.0f));
        const float log_max_distance = std::log(std::max(max_distance, 1.0f));

        // Eq. (14), then scaled per type so a webcam never outranks a summit on elevation alone.
        for (auto& candidate : candidates) {
            candidate.distance01 = unity_normalize(candidate.distance, min_distance, max_distance);
            candidate.proximity01 = 1.0f - unity_normalize(std::log(std::max(candidate.distance, 1.0f)), log_min_distance, log_max_distance);
            const float base = params.prominence_elevation_weight * unity_normalize(candidate.elevation, min_elevation, max_elevation)
                + params.prominence_distance_weight * (1.0f - candidate.distance01)
                + params.prominence_score_weight * unity_normalize(candidate.score, min_score, max_score);

            const auto& type = params.types[candidate.type];
            candidate.prominence = base * type.prominence_weight + type.prominence_bias;
        }

        float min_prominence = candidates.front().prominence, max_prominence = min_prominence;

        for (const auto& candidate : candidates) {

            min_prominence = std::min(min_prominence, candidate.prominence);
            max_prominence = std::max(max_prominence, candidate.prominence);
        }

        for (auto& candidate : candidates) {
            candidate.prominence01 = unity_normalize(candidate.prominence, min_prominence, max_prominence);
        }

        if (int(candidates.size()) > params.max_labels) {

            // Selection is prominence plus a bonus for sitting in the focus box, so the centre
            // of the view keeps labels even when the most prominent summits are off to the side.

            const auto selection_score = [&params](const Candidate& candidate) {
                return candidate.prominence01 + params.centre_selection_bonus * (1.0f - std::clamp(candidate.focus_distance, 0.0f, 1.0f));
            };

            std::stable_sort(candidates.begin(), candidates.end(), [&](const Candidate& a, const Candidate& b) {
                const bool a_protected = params.types[a.type].never_cull;
                const bool b_protected = params.types[b.type].never_cull;

                if (a_protected != b_protected) {
                    return a_protected;
                }

                return selection_score(a) > selection_score(b);
            });
            candidates.resize(params.max_labels);
        }
    }

    // Local crowding through a uniform grid over the anchors
    if (!candidates.empty() && crowding_radius > 0.0f) {
        const float cell = crowding_radius;
        std::unordered_map<uint64_t, std::vector<size_t>> grid;

        const auto key_of = [cell](glm::vec2 p) {
            const int64_t cx = int64_t(std::floor(p.x / cell));
            const int64_t cy = int64_t(std::floor(p.y / cell));
            return (uint64_t(uint32_t(int32_t(cx))) << 32) | uint64_t(uint32_t(int32_t(cy)));
        };

        for (size_t i = 0; i < candidates.size(); ++i) {
            grid[key_of(candidates[i].anchor)].push_back(i);
        }

        for (size_t i = 0; i < candidates.size(); ++i) {

            const glm::vec2 anchor = candidates[i].anchor;
            const int64_t cx = int64_t(std::floor(anchor.x / cell));
            const int64_t cy = int64_t(std::floor(anchor.y / cell));
            float weighted_neighbours = 0.0f;

            for (int64_t dy = -1; dy <= 1; ++dy) {
                for (int64_t dx = -1; dx <= 1; ++dx) {
                    const uint64_t key = (uint64_t(uint32_t(int32_t(cx + dx))) << 32) | uint64_t(uint32_t(int32_t(cy + dy)));
                    auto bucket = grid.find(key);

                    if (bucket == grid.end()) {
                        continue;
                    }

                    for (size_t j : bucket->second) {

                        if (j == i) {
                            continue;
                        }

                        const float distance = glm::length(candidates[j].anchor - anchor);

                        if (distance < crowding_radius) {
                            weighted_neighbours += 1.0f - distance / crowding_radius;
                        }
                    }
                }
            }

            candidates[i].crowding = std::clamp(weighted_neighbours / std::max(params.crowding_saturation, 0.01f), 0.0f, 1.0f);
        }
    }

    // Mode decision (ie. in place or leader line) Two thresholds plus a minimum dwell time keep a label from oscillating
    // between in place and boundary while the camera drifts across the decision boundary.
    for (auto& candidate : candidates) {
        const auto& type = params.types[candidate.type];
        auto state_it = m_state.find(candidate.id);
        const bool was_boundary = state_it != m_state.end() && state_it->second.boundary;
        const double mode_age_s
            = state_it != m_state.end() && state_it->second.mode_since_s >= 0.0 ? m_time_s - state_it->second.mode_since_s : double(params.min_mode_s);

        // Being off center is not itself a reason to displace a label - only crowding and, for
        // distant summits, the wish to keep them usable as orientation points.
        float pressure = params.crowding_weight * candidate.crowding + params.distant_prominence_weight * candidate.prominence01 * candidate.distance01;

        const float unreadable_limit
            = was_boundary ? params.occlusion_unreadable_below + params.occlusion_hysteresis : params.occlusion_unreadable_below;
        const bool unreadable = params.occlusion_promotion && candidate.visibility < unreadable_limit;

        if (params.occlusion_promotion) {
            pressure += params.occlusion_weight * (1.0f - candidate.visibility);
        }

        bool boundary = was_boundary;
        if (mode_age_s >= double(params.min_mode_s)) {

            if (!was_boundary && pressure > params.displace_enter_threshold) {
                boundary = true;
            } else if (was_boundary && pressure < params.displace_exit_threshold) {

                boundary = false;
            }

            // Pressure alone is not enough: a label cut exactly in half contributes 0.5, just under
            // the enter threshold, and would stay in place unreadable. Below the limit it goes.
            if (unreadable) {
                boundary = true;
            }
        }

        // The focus box is a guarantee: whatever the pressure says, a label the user is looking
        // straight at keeps its place on the terrain.
        const float box_limit = was_boundary ? 1.0f : 1.0f + std::max(params.focus_hysteresis, 0.0f);

        if (candidate.focus_distance <= box_limit && !unreadable) {
            boundary = false;
        }

        if (type.preference == LabelModePreference::AlwaysInPlace) {
            boundary = false;

        } else if (type.preference == LabelModePreference::AlwaysBoundary) {
            boundary = true;
        }

        // Near ground the user is looking across has room for in-place labels, and a leader
        // running from there all the way up to the horizon would cross the whole scene for
        // nothing.
        if (candidate.anchor.y > inplace_below_y && !unreadable) {
            boundary = false;
        }

        // A vertical leader can only be drawn downwards, so an anchor inside the labeling
        // region - which is exactly the case for anything above the terrain horizon - has to
        // stay in place.

        if (candidate.anchor.y <= m_region_floor + min_leader_length || rows_that_fit <= 0) {
            boundary = false;
        }

        candidate.boundary = boundary;

        // Only a label the decision actually sent to the region for being unreadable skips the
        // fallback; one held in place by its type or by the geometry is placed as usual.
        candidate.unreadable = unreadable && boundary;
    }

    // In-place pass: greedy by prominence, with a bonus for labels that already held a slot so
    // a marginally more prominent newcomer cannot evict them every other frame.
    std::vector<size_t> inplace_order;
    inplace_order.reserve(candidates.size());

    for (size_t i = 0; i < candidates.size(); ++i) {

        if (!candidates[i].boundary) {
            inplace_order.push_back(i);
        }
    }

    // Precomputed rather than evaluated inside the comparator: a sort calls it O(n log n) times,
    // and it costs a hash lookup and a pow each.
    std::vector<float> inplace_key(candidates.size(), 0.0f);
    const float proximity_falloff = std::max(params.inplace_proximity_falloff, 0.01f);

    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto& candidate = candidates[i];
        auto state_it = m_state.find(candidate.id);
        const bool held = state_it != m_state.end() && state_it->second.visible && !state_it->second.boundary;

        inplace_key[i] = candidate.prominence + (held ? params.inplace_keep_bonus : 0.0f)
            + params.inplace_proximity_weight * std::pow(candidate.proximity01, proximity_falloff);
    }

    std::sort(inplace_order.begin(), inplace_order.end(), [&](size_t a, size_t b) { return inplace_key[a] > inplace_key[b]; });

    std::vector<LabelScreenRect> occupied;
    occupied.reserve(inplace_order.size() + 1);

    // Above the horizon the whole band above the region floor is reserved, not merely the rows
    // currently in use. Two reasons: an in-place label there would be stacked on top of a
    // displaced one, ruining legibility and wasting the displacement; and leaving the space above
    // the stack open is what produces a split layout, with leader-line labels in a band and plain
    // ones floating above them. Colliding with the reservation promotes a label rather than
    // dropping it, and because the floor was clamped above every anchor, promotion is possible.
    //
    // A strip lying over terrain is a different case: what sits above the stack is scenery like
    // any other and its labels belong on it, so only the rows the stack can actually reach are
    // kept clear. The bound is rows_that_fit rather than the number displaced so far, because the
    // in-place pass below can still promote labels into the stack while it runs.
    // It is a stand-in, though: it reserves every row the stack *could* reach across the whole
    // width, and the solve that decides which rows and which x ranges are actually used has not
    // run yet. It is replaced with the real boxes once it has, below.
    const bool has_reservation = rows_that_fit > 0;

    if (has_reservation) {
        const float reserved_top
            = fixed_region ? m_region_floor - float(rows_that_fit - 1) * row_height - line_height - label_padding : -viewport.y;

        occupied.push_back({ .min = { -viewport.x, reserved_top }, .max = { viewport.x * 2.0f, m_region_floor } });
    }

    const auto inplace_rect = [&](const Candidate& candidate, int slot) {
        const float box_left = candidate.anchor.x - candidate.width * 0.5f;
        const float box_bottom = candidate.anchor.y - label_vertical_offset - float(slot) * row_height;
        const float box_top = box_bottom - line_height;

        return LabelScreenRect { .min = { box_left - label_padding, box_top - label_padding },
            .max = { box_left + candidate.width + label_padding, box_bottom + label_padding } };
    };

    // A collision at the preferred height is not a reason to just drop the label outright.
    // "Stacking" the labela line higher may resolves the collisions, which keeps far more labels on screen than dropping
    // them outright. First we try the row from the last frame and then move up from there
    const auto try_place_in_place = [&](Candidate& candidate) {
        auto state_it = m_state.find(candidate.id);
        const int preferred_slot = state_it != m_state.end() && state_it->second.visible && !state_it->second.boundary ? state_it->second.inplace_slot : 0;
        const int attempts = std::max(params.inplace_stack_attempts, 1);

        for (int attempt = 0; attempt < attempts; ++attempt) {
            const int slot = attempt == 0 ? preferred_slot : (attempt <= preferred_slot ? attempt - 1 : attempt);
            const LabelScreenRect rect = inplace_rect(candidate, slot);

            bool free = true;

            for (const auto& placed : occupied) {

                if (rectangles_overlap(rect, placed)) {
                    free = false;
                    break;
                }
            }

            if (free) {
                occupied.push_back(rect);
                candidate.placed = true;
                candidate.boundary = false;
                m_state[candidate.id].inplace_slot = slot;

                return true;
            }
        }

        return false;
    };

    for (size_t index : inplace_order) {
        auto& candidate = candidates[index];

        if (try_place_in_place(candidate)) {
            continue;
        }

        // Similarly to above, just because we didnt get a place without collision,
        // we can still (maybe) use the label by pushing it to the leader line/displaced ones.
        // The boundary region is there precisely to take the overflow. Only labels that cannot reach it are dropped,
        // and protected types are drawn in place regardless.
        const bool can_displace = rows_that_fit > 0 && candidate.anchor.y > m_region_floor + min_leader_length
            && candidate.anchor.y <= inplace_below_y && params.types[candidate.type].preference != LabelModePreference::AlwaysInPlace;

        if (can_displace) {
            candidate.boundary = true;

        } else if (params.types[candidate.type].never_cull) {
            occupied.push_back(inplace_rect(candidate, 0));
            candidate.placed = true;
        }
    }

    // Boundary pass: the single stage position assignment of Bobak et al., solved over the
    // labels that were displaced this frame.
    std::vector<size_t> boundary_order;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i].boundary)
            boundary_order.push_back(i);
    }
    std::sort(boundary_order.begin(), boundary_order.end(), [&](size_t a, size_t b) { return candidates[a].prominence > candidates[b].prominence; });
    if (int(boundary_order.size()) > params.max_boundary_labels)
        boundary_order.resize(params.max_boundary_labels);

    // Label shortening if the text is too lo...
    // if (params.max_boundary_label_width_px > 0.0f) {
    //    for (size_t index : boundary_order) {
    //        auto& candidate = candidates[index];
    //        if (candidate.width <= params.max_boundary_label_width_px) {
    //            continue;
    //        }
    //        candidate.display_codepoints = truncate_to_width(candidate.label->codepoints, atlas, appearance.label_scale, params.max_boundary_label_width_px);
    //        candidate.width = measure_width(candidate.display_codepoints, atlas, appearance.label_scale);
    //    }
    //}

    auto& problem = m_boundary_problem;
    problem.labels.clear();
    problem.row_count = 0;

    if (!boundary_order.empty() && rows_that_fit > 0) {
        float min_distance = candidates[boundary_order.front()].distance;
        float max_distance = min_distance;

        for (size_t index : boundary_order) {
            min_distance = std::min(min_distance, candidates[index].distance);
            max_distance = std::max(max_distance, candidates[index].distance);
        }

        problem.row_count = rows_that_fit;
        problem.region_width = viewport.x;
        problem.weights = params.weights;
        problem.max_time_s = double(std::max(params.max_solve_ms, 0.1f)) / 1000.0;
        problem.dt = dt;
        problem.camera_still = camera_still;
        problem.input_signature = solve_parameter_signature(params, appearance, problem.row_count, viewport.x);

        for (size_t k = 0; k < boundary_order.size(); ++k) {
            auto& candidate = candidates[boundary_order[k]];
            candidate.solver_index = int(k);

            auto& label = problem.labels.emplace_back();
            label.id = candidate.id;
            label.distance = candidate.distance;

            auto& solver_label = label.solver;
            solver_label.anchor_x = candidate.anchor.x;
            solver_label.width = candidate.width;
            solver_label.gap = std::max(boundary_label_gap, 0.0f);
            solver_label.normalized_distance = unity_normalize(candidate.distance, min_distance, max_distance);
            solver_label.prominence = candidate.prominence;

            auto state_it = m_state.find(candidate.id);

            if (state_it != m_state.end()) {
                const auto& state = state_it->second;

                if (state.visible && state.boundary && state.row >= 0 && state.row < problem.row_count) {
                    solver_label.previous_row = state.row;
                    solver_label.previous_offset = state.offset;
                }

                solver_label.keep_visible = state.visible && state.last_appeared_frame >= 0 && (m_frame - state.last_appeared_frame) < params.visible_frames;
                solver_label.keep_invisible
                    = !state.visible && state.last_disappeared_frame >= 0 && (m_frame - state.last_disappeared_frame) < params.invisible_frames;
                label.seconds_in_row = state.row_since_s >= 0.0 ? float(m_time_s - state.row_since_s) : 0.0f;
                label.anchor_velocity_x = state.anchor_velocity_x;
            }
        }
    }

    if (params.boundary_solver != m_active_solver) {
        m_active_solver = params.boundary_solver;

        if (m_active_solver == BoundarySolverKind::DepthBands) {
            m_band_solver.reset();
        } else {
            m_miqp_solver.reset();
        }
    }

    m_band_solver.settings() = { params.band_hysteresis, params.min_row_s, params.band_range_smoothing_s, params.band_look_ahead_s };

    BoundarySolver& boundary_solver
        = m_active_solver == BoundarySolverKind::DepthBands ? static_cast<BoundarySolver&>(m_band_solver) : static_cast<BoundarySolver&>(m_miqp_solver);

    const auto solve_started = std::chrono::steady_clock::now();
    const BoundarySolution& solution = boundary_solver.solve(problem);
    const float solve_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - solve_started).count();

    if (!problem.labels.empty()) {
        m_placement_stats.solve_ms = solution.reused_previous ? 0.0f : solve_ms;
        m_placement_stats.solver_hit_time_limit = solution.hit_time_limit;
        m_stats.rows = solution.row_count;

        for (size_t k = 0; k < boundary_order.size(); ++k) {
            auto& candidate = candidates[boundary_order[k]];

            if (solution.rows[k] < 0) {
                candidate.boundary = false;
                candidate.placed = false;
                continue;
            }

            candidate.placed = true;
            auto& state = m_state[candidate.id];

            // state.visible and state.boundary still hold last frame's values here.
            const bool had_row = state.visible && state.boundary && state.row >= 0;

            if (had_row && state.row != solution.rows[k]) {
                ++m_placement_stats.row_changes;

                if (k < solution.forced.size() && solution.forced[k] != 0) {
                    ++m_placement_stats.forced_row_changes;
                }
            }

            if (!had_row || state.row != solution.rows[k]) {
                state.row_since_s = m_time_s;
            }

            state.row = solution.rows[k];
            state.offset = solution.offsets[k];
        }
    }

    // The rows and offsets now exist, so the blanket band can be swapped for the boxes the stack
    // actually occupies. This matters most where the region is deep: the band spans the full width
    // and every reachable row, so a label whose anchor sits inside the region - which can never be
    // displaced, a vertical leader only pointing downwards - collided with reserved space that
    // nothing used and was dropped. That is a hole in the layout right where the horizon is.
    if (has_reservation) {
        occupied.erase(occupied.begin());

        for (const auto& candidate : candidates) {

            if (!candidate.placed || !candidate.boundary) {
                continue;
            }

            auto state_it = m_state.find(candidate.id);

            if (state_it == m_state.end() || state_it->second.row < 0) {
                continue;
            }

            const float box_bottom = m_region_floor - float(state_it->second.row) * row_height;
            const float box_left = candidate.anchor.x - state_it->second.offset;

            occupied.push_back({ .min = { box_left - label_padding, box_bottom - line_height - label_padding },
                .max = { box_left + candidate.width + label_padding, box_bottom + label_padding } });
        }
    }

    // Every label still unplaced gets another go. Two kinds end up here: one the mode decision sent
    // straight to the region and the boundary pass could not take - cut by max_boundary_labels, or
    // left unplaced because the solver ran out of rows or out of time - which was never offered a
    // slot at all; and one the greedy pass refused earlier only because of the band that has just
    // been removed. Retrying is not wasted work, because the occupancy it is tested against has
    // genuinely shrunk.
    std::vector<size_t> fallback_order;

    for (size_t i = 0; i < candidates.size(); ++i) {

        if (!candidates[i].placed) {
            fallback_order.push_back(i);
        }
    }

    std::sort(fallback_order.begin(), fallback_order.end(), [&](size_t a, size_t b) { return inplace_key[a] > inplace_key[b]; });

    for (size_t index : fallback_order) {
        auto& candidate = candidates[index];

        // Putting an unreadable label back in place is what makes it oscillate: it is displaced
        // again on the next decision, and nothing was gained in between - it is unreadable there.
        if (candidate.unreadable && !params.types[candidate.type].never_cull) {
            continue;
        }

        if (!try_place_in_place(candidate) && params.types[candidate.type].never_cull) {
            occupied.push_back(inplace_rect(candidate, 0));
            candidate.placed = true;
            candidate.boundary = false;
        }
    }


    for (auto& candidate : candidates) {
        auto& state = m_state[candidate.id];

        if (candidate.placed && !state.visible) {
            state.last_appeared_frame = m_frame;
        }

        if (!candidate.placed && state.visible) {
            state.last_disappeared_frame = m_frame;
        }

        const bool boundary_now = candidate.placed && candidate.boundary;

        if (state.mode_since_s < 0.0 || (boundary_now != state.boundary && candidate.placed)) {
            state.mode_since_s = m_time_s;
        }

        state.boundary = boundary_now;
        state.visible = candidate.placed;
        if (state.last_seen_frame == m_frame - 1 && dt > 0.0f) {
            const float instantaneous = (candidate.anchor.x - state.anchor.x) / dt;
            state.anchor_velocity_x += (instantaneous - state.anchor_velocity_x) * (1.0f - std::exp(-dt / anchor_velocity_smoothing_s));
        } else {
            state.anchor_velocity_x = 0.0f;
        }

        state.previous_anchor = state.last_seen_frame == m_frame - 1 ? state.anchor : candidate.anchor;
        state.has_previous_anchor = state.last_seen_frame == m_frame - 1;
        state.anchor = candidate.anchor;
        state.width = candidate.width;
        state.ndc_z = candidate.ndc_z;
        state.view_dist = candidate.view_dist;
        state.codepoints = candidate.display_codepoints.empty() ? candidate.label->codepoints : candidate.display_codepoints;
        state.distance = candidate.distance;
        state.icon = label_icon(atlas, appearance, candidate.label->type, state.icon_uv);

        // Only the labels that get the cue set its range.
        if (boundary_now) {
            m_depth_cue.note(candidate.distance);
        }
        state.last_seen_frame = m_frame;
    }

    m_depth_cue.commit(dt);
    m_placement_stats.candidates = int(candidates.size());
    m_stats.occluded = 0;
    m_stats.occluded_in_place = 0;
    m_stats.occluded_displaced = 0;
    m_stats.occluded_dropped = 0;

    if (region_available) {
        for (const auto& candidate : candidates) {
            if (candidate.visibility >= params.occlusion_unreadable_below) {
                continue;
            }

            ++m_stats.occluded;
            ++(!candidate.placed ? m_stats.occluded_dropped : candidate.boundary ? m_stats.occluded_displaced : m_stats.occluded_in_place);
        }
    }

    m_stats.region_available = region_available;
    m_stats.region_floor = m_region_floor;
    m_stats.horizon_y = horizon_visible ? horizon_y : -1.0f;
    m_placement_stats.in_place = 0;
    m_placement_stats.boundary = 0;
   
    if (boundary_order.empty()) {
        m_placement_stats.solve_ms = 0.0f;
        m_placement_stats.solver_hit_time_limit = false;
        m_stats.rows = 0;
    }

    std::vector<LeaderLineInstance> plates;
    std::vector<LeaderLineInstance> brackets;

    for (auto it = m_state.begin(); it != m_state.end();) {

        auto& state = it->second;
        const bool present_this_frame = state.last_seen_frame == m_frame;

        if (!present_this_frame && state.visible) {
            state.visible = false;
            state.last_disappeared_frame = m_frame;
        }

        const float target_alpha = state.visible ? 1.0f : 0.0f;
        if (params.alpha_blending) {
            const float fade_s = std::max(state.visible ? params.fade_in_s : params.fade_out_s, 1.0e-3f);
            state.alpha = move_towards(state.alpha, target_alpha, dt / fade_s);
        } else {
            state.alpha = target_alpha;
        }

        state.leader_alpha = move_towards(state.leader_alpha, state.boundary ? 1.0f : 0.0f, params.layout_ease_s > 0.0f ? dt / params.layout_ease_s : 1.0f);

        if (state.alpha <= 0.0f) {
            state.transition_offset = { 0.0f, 0.0f };
            state.has_drawn_layout = false;
            if (!present_this_frame && m_frame - state.last_seen_frame > params.invisible_frames) {
                it = m_state.erase(it);
                continue;
            }

            ++it;
            continue;
        }

        glm::vec2 anchor = state.anchor;
        if (!present_this_frame) {
            // Eq. (22): predict where the anchor went so a fading label keeps moving with the
            // scene instead of freezing in place.
            //Same TODO as above
            if (state.has_previous_anchor) { 
                anchor = state.anchor + 2.0f * (state.anchor - state.previous_anchor);
            }

            state.previous_anchor = state.anchor;
            state.anchor = anchor;
            state.has_previous_anchor = true;
        }

        const auto layout_origin = [&](bool boundary, int row, float offset, int slot, float floor_y) {
            if (boundary && row >= 0) {
                return glm::vec2(anchor.x - offset, floor_y - float(row) * row_height - line_height);
            }

            return glm::vec2(anchor.x - state.width * 0.5f, anchor.y - label_vertical_offset - float(slot) * row_height - line_height);
        };

        const bool on_row = state.boundary && state.row >= 0;
        const float port_in_box = on_row ? state.offset : state.width * 0.5f;
        const glm::vec2 target = layout_origin(state.boundary, state.row, state.offset, state.inplace_slot, m_region_floor);

        // TODO: Maybe teleporting is better, need to check since the moving can actually get a bit annoying.
        if (state.has_drawn_layout) {
            const float previous_floor = state.drawn_boundary != state.boundary ? state.drawn_floor : m_region_floor;
            state.transition_offset += layout_origin(state.drawn_boundary, state.drawn_row, state.drawn_offset, state.drawn_slot, previous_floor) - target;
        }

        state.transition_offset *= params.layout_ease_s > 0.0f ? std::exp(-dt / params.layout_ease_s) : 0.0f;

        if (glm::length(state.transition_offset) < 0.5f) {
            state.transition_offset = { 0.0f, 0.0f };
        }

        const glm::vec2 origin = target + state.transition_offset;

        if (present_this_frame) {
            m_temporal.record(it->first, anchor, origin, state.boundary, { state.width, line_height }, state.alpha);
        }

        state.drawn_boundary = state.boundary;
        state.drawn_row = state.row;
        state.drawn_offset = state.offset;
        state.drawn_slot = state.inplace_slot;
        state.drawn_floor = m_region_floor;
        state.has_drawn_layout = true;

        const glm::vec4 color = state.boundary ? appearance.boundary_label_color : appearance.label_color;
        const float alpha = color.w * state.alpha;
        const glm::vec2 text_origin = origin;

        // Depth tested only once the label has actually arrived on its feature. Mid-transition it
        // is still somewhere between the region and its anchor, so testing it against the terrain
        // under wherever it happens to be would blink it out on the way down.
        // Also dropped once the labeling region is gone, which is the top-down view: there the
        // terrain in front of a label is the ground the label is standing on, and testing against it
        // only clips labels that have nothing in front of them.
        const bool depth_tested = !state.boundary && state.leader_alpha <= 0.01f && region_available;

        const size_t first_glyph = out.glyph_instances.size();
        emit_glyphs(state.codepoints, text_origin, state.ndc_z, state.view_dist, depth_tested, atlas, appearance, state.icon, state.icon_uv, color, alpha, out);

        if (state.visible) { 
            (state.boundary ? m_placement_stats.boundary : m_placement_stats.in_place) += 1;
        }

        const float fade = state.alpha * state.leader_alpha;
        
        const DepthCue cue = depth_cue(appearance, m_depth_cue.depth01(state.distance));
        const glm::vec4 line_color = cue.hazed(appearance.leader_line_color);
        const glm::vec4 outline_color = cue.hazed(appearance.leader_outline_color);
        const float leader_width = appearance.leader_line_width_px * cue.width_scale;
        const float outline_width = appearance.leader_outline_width_px * cue.width_scale;

        const glm::vec4 leader_rgba { line_color.x, line_color.y, line_color.z, line_color.w * fade };
        const glm::vec4 leader_outline { outline_color.x, outline_color.y, outline_color.z, outline_color.w * fade };

        // Plate, bracket and leader all end on the same box - the text line grown by the plate
        // padding - so the bracket bounds the plate instead of being drawn inside it.
        const bool decorated = appearance.draw_boundary_plate || appearance.draw_boundary_bracket;
        const float box_pad = decorated ? appearance.boundary_plate_padding_px : 0.0f;
        const float box_left = text_origin.x - box_pad;
        const float box_right = text_origin.x + state.width + box_pad;
        const float box_top = text_origin.y - box_pad;
        const float box_bottom = text_origin.y + line_height + box_pad;

        const glm::vec2 leader_start { anchor.x, anchor.y };
        const glm::vec2 leader_end { origin.x + port_in_box, box_bottom };

        // Only meaningful for a leader that is culled in the first place, and only for a displaced
        // label - an in-place label has no leader to judge it by.
        const bool leader_check
            = state.boundary && state.leader_alpha > 0.01f && appearance.leader_lines_depth_tested && appearance.hide_labels_with_occluded_leaders;

        if (leader_check) {
            for (size_t i = first_glyph; i < out.glyph_instances.size(); ++i) {
                out.glyph_instances[i].leader_check = 1.0f;
                out.glyph_instances[i].leader_start = leader_start;
                out.glyph_instances[i].leader_end = leader_end;
            }
        }

        if (state.leader_alpha > 0.01f) {
            out.leader_lines.push_back({
                .start_screen = leader_start,
                .end_screen = leader_end,
                .color = leader_rgba,
                .ndc_z = state.ndc_z,
                .line_width_px = leader_width,
                .depth_tested = appearance.leader_lines_depth_tested ? 1.0f : 0.0f,
                .outline_color = leader_outline,
                .outline_width_px = outline_width,
            });
        }

        // The plate is a thick horizontal segment on the leader line/behind the text
        // Originally I made this since at first it seemed difficult to spot where the leader lines went
        // since they had the same color (white) as the text/outline.
        // I kept the code here for now, but realistically the bracket around the displaced text is a better solution imo.
        // Gated on leader_alpha rather than on the mode, like the leader and the bracket: the three
        // are one piece of decoration and have to leave together as a label slides back in place,
        // instead of the plate and bracket popping off while the leader fades.
        if (state.leader_alpha > 0.01f && appearance.draw_boundary_plate && appearance.boundary_plate_opacity > 0.0f) {
            const float centre_y = (box_top + box_bottom) * 0.5f;
            plates.push_back({
                .start_screen = { box_left, centre_y },
                .end_screen = { box_right, centre_y },
                .color = { line_color.x, line_color.y, line_color.z, appearance.boundary_plate_opacity * fade * cue.plate_alpha_scale },
                .ndc_z = state.ndc_z,
                .line_width_px = box_bottom - box_top,
                .depth_tested = 0.0f,
                .leader_check = leader_check ? 1.0f : 0.0f,
                .leader_start = leader_start,
                .leader_end = leader_end,
            });
        }

        // /he bottom edge of the label box plus short stubs up its sides, in the leader line
        // color. The leader line ends on that edge, so it reads as a claw holding the label it
        // belongs to instead of a line vanishing into a column of text.
        if (appearance.draw_boundary_bracket && state.leader_alpha > 0.01f) {
            const float left = box_left;
            const float right = box_right;
            const float bottom = box_bottom;
            const float stub = (box_bottom - box_top) * std::clamp(appearance.boundary_bracket_side_fraction, 0.0f, 1.0f);
            const float half_width = leader_width * 0.5f;

            const auto add_segment = [&](glm::vec2 from, glm::vec2 to) {
                brackets.push_back({
                    .start_screen = from,
                    .end_screen = to,
                    .color = leader_rgba,
                    .ndc_z = state.ndc_z,
                    .line_width_px = leader_width,
                    .depth_tested = 0.0f,
                    .leader_check = leader_check ? 1.0f : 0.0f,
                    .outline_color = leader_outline,
                    .outline_width_px = outline_width,
                    .leader_start = leader_start,
                    .leader_end = leader_end,
                });
            };

            add_segment({ left, bottom }, { right, bottom });
            
            if (stub > 0.0f) {
                add_segment({ left + half_width, bottom }, { left + half_width, bottom - stub });
                add_segment({ right - half_width, bottom }, { right - half_width, bottom - stub });
            }
        }

        ++it;
    }

    // Leader lines first, then the plates (though they arent really used anymore) and finally the claws around the text
    out.leader_lines.insert(out.leader_lines.end(), plates.begin(), plates.end());
    out.leader_lines.insert(out.leader_lines.end(), brackets.begin(), brackets.end());

    m_placement_stats.placed = m_placement_stats.in_place + m_placement_stats.boundary;
    m_temporal.end_frame(m_placement_stats);
}

} // namespace webgpu_engine

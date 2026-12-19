#include "OnlineTemporalPlacementStrategy.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace webgpu_engine {
namespace {

    inline float measure_width(const std::vector<uint32_t>& codepoints, const FontAtlasMetrics& atlas, float scale)
    {
        float width = 0.0f;

        for (uint32_t codepoint : codepoints) {
            auto it = atlas.glyphs.find(codepoint);
            width += (it == atlas.glyphs.end() ? 8.0f : it->second.advance) * scale;
        }

        return width;
    }

    inline float unity_normalize(float value, float minimum, float maximum)
    {
        const float range = maximum - minimum;
        return range > 1.0e-6f ? (value - minimum) / range : 0.0f;
    }

    inline void emit_glyphs(const std::vector<uint32_t>& codepoints,
        float pen_x,
        float line_top_y,
        float ndc_z,
        float view_dist,
        const FontAtlasMetrics& atlas,
        const LabelAppearanceParameters& appearance,
        bool icon,
        glm::vec4 icon_uv,
        float alpha,
        PlacementOutput& out)
    {
        if (icon) {
            const float extent = label_icon_extent(atlas, appearance);

            out.glyph_instances.push_back({
                .screen_pos = { pen_x, line_top_y },
                .size = { extent, extent },
                .uv_min = { icon_uv.x, icon_uv.y },
                .uv_max = { icon_uv.z, icon_uv.w },
                .color = { appearance.label_color.x, appearance.label_color.y, appearance.label_color.z, alpha },
                .ndc_z = ndc_z,
                .view_dist = view_dist,
                .depth_tested = 0.0f,
                .is_icon = 1.0f,
            });

            return;
        }

        for (uint32_t codepoint : codepoints) {

            auto it = atlas.glyphs.find(codepoint);
            if (it == atlas.glyphs.end()) {
                pen_x += 8.0f * appearance.label_scale;
                continue;
            }

            const auto& metrics = it->second;
            out.glyph_instances.push_back({
                .screen_pos = { pen_x + metrics.offset.x * appearance.label_scale, line_top_y + metrics.offset.y * appearance.label_scale },
                .size = metrics.size * appearance.label_scale,
                .uv_min = metrics.uv_min,
                .uv_max = metrics.uv_max,
                .color = { appearance.label_color.x, appearance.label_color.y, appearance.label_color.z, alpha },
                .ndc_z = ndc_z,
                .view_dist = view_dist,
                .depth_tested = 0.0f,
            });

            pen_x += metrics.advance * appearance.label_scale;
        }
    }

} // namespace

void OnlineTemporalPlacementStrategy::place(const std::vector<const LabelData*>& labels, const PlacementContext& context, PlacementOutput& out)
{
    const uboCameraConfig& cam = context.camera;
    const float dt = context.dt;
    const FontAtlasMetrics& atlas = context.atlas;
    const LabelAppearanceParameters& appearance = context.appearance;

    out.glyph_instances.clear();
    out.leader_lines.clear();
    out.visibility_probes.clear();

    ++m_frame;

    const glm::mat4 view_projection = cam.view_proj_matrix;
    const glm::vec2 viewport = cam.viewport_size;

    // Measurements
    m_temporal.begin_frame(update_camera_still(context.camera), std::max(0.5f * atlas.line_height * appearance.label_scale, 1.0f));
    m_depth_cue.begin_frame();

    m_placement_stats.row_changes = 0;
    m_placement_stats.in_place = 0;
    m_placement_stats.placed = 0;

    const float view_scale = viewport.y / reference_viewport_height_px;
    const float text_scale = std::max(appearance.label_scale, 0.01f) / reference_label_scale;

    const float region_height = std::min(m_params.labeling_region_height_px * view_scale, viewport.y);

    float line_height = atlas.line_height * appearance.label_scale;

    if (line_height <= 0.0f) {
        float tallest = 0.0f;

        for (const auto& [codepoint, metrics] : atlas.glyphs) {
            tallest = std::max(tallest, metrics.size.y);
        }

        line_height = tallest * appearance.label_scale;
    }

    const float row_height = line_height + m_params.row_spacing_px * text_scale;
    const int rows_that_fit = row_height > 0.0f ? int(region_height / row_height) : 0;

    if (rows_that_fit <= 0) {
        m_placement_stats.candidates = 0;
        m_placement_stats.boundary = 0;
        m_placement_stats.placed = 0;
        m_placement_stats.solve_ms = 0.0f;
        m_temporal.end_frame(m_placement_stats);

        return;
    }

    std::vector<Candidate> candidates;
    candidates.reserve(labels.size());

    for (const LabelData* label_ptr : labels) {
        const auto& label = *label_ptr;

        const glm::dvec3 lifted_world = label.world_pos_base + label.up * (double)m_params.anchor_height_offset_m;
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
        candidate.anchor = { (ndc.x * 0.5f + 0.5f) * viewport.x, (1.0f - (ndc.y * 0.5f + 0.5f)) * viewport.y };

        // Anchors belong to the image region I, the labels to the labeling region L = D \ I.
        if (candidate.anchor.y <= region_height) {
            continue;
        }

        glm::vec4 candidate_icon_uv { 0.0f };
        candidate.width = label_icon(atlas, appearance, label.type, candidate_icon_uv)
            ? label_icon_extent(atlas, appearance)
            : measure_width(label.codepoints, atlas, appearance.label_scale);

        if (candidate.width <= 0.0f || candidate.width > viewport.x) {
            continue;
        }

        candidate.label = label_ptr;
        candidate.id = label.stable_id;
        candidate.ndc_z = ndc.z;
        candidate.view_dist = float(glm::length(local_position));
        candidate.distance = candidate.view_dist;
        candidate.elevation = float(label.altitude);
        candidate.score = label.importance;
        candidates.push_back(candidate);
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

        for (auto& candidate : candidates) {
            const float normalized_distance = unity_normalize(candidate.distance, min_distance, max_distance);
            candidate.prominence = m_params.prominence_elevation_weight * unity_normalize(candidate.elevation, min_elevation, max_elevation)
                + m_params.prominence_distance_weight * (1.0f - normalized_distance)
                + m_params.prominence_score_weight * unity_normalize(candidate.score, min_score, max_score);
        }

        if (int(candidates.size()) > m_params.max_labels) {
            std::partial_sort(candidates.begin(), candidates.begin() + m_params.max_labels, candidates.end(), [](const Candidate& a, const Candidate& b) {
                return a.prominence > b.prominence;
            });

            candidates.resize(m_params.max_labels);
        }

        // \hat{d} is normalized over the labels the solver actually sees.
        min_distance = candidates.front().distance;
        max_distance = min_distance;

        for (const auto& candidate : candidates) {
            min_distance = std::min(min_distance, candidate.distance);
            max_distance = std::max(max_distance, candidate.distance);
        }

        m_placement_stats.candidates = int(candidates.size());
        const int row_count = std::max(1, std::min(int(candidates.size()) + 1, rows_that_fit));

        std::vector<online_temporal::SolverLabel> solver_labels(candidates.size());
        bool any_previous_row = false;

        for (size_t i = 0; i < candidates.size(); ++i) {

            const auto& candidate = candidates[i];
            auto& solver_label = solver_labels[i];
            solver_label.anchor_x = candidate.anchor.x;
            solver_label.width = candidate.width;
            solver_label.normalized_distance = unity_normalize(candidate.distance, min_distance, max_distance);
            solver_label.prominence = candidate.prominence;

            auto state_it = m_state.find(candidate.id);

            if (state_it != m_state.end()) {

                const auto& state = state_it->second;

                if (state.visible && state.row >= 0 && state.row < row_count) {
                    solver_label.previous_row = state.row;
                    solver_label.previous_offset = state.offset;
                    any_previous_row = true;
                }

                solver_label.keep_visible = state.visible && state.last_appeared_frame >= 0 && (m_frame - state.last_appeared_frame) < m_params.visible_frames;
                solver_label.keep_invisible
                    = !state.visible && state.last_disappeared_frame >= 0 && (m_frame - state.last_disappeared_frame) < m_params.invisible_frames;
            }
        }

        online_temporal::Weights weights = m_params.weights;

        // Eq. (24) for the initial frame, Eq. (25) for the regular ones.
        const double label_count = double(solver_labels.size());
        const double time_limit = (any_previous_row && m_solved_any_frame) ? std::log(1.0 + 0.005 * label_count) : std::exp(0.05 * label_count);

        const auto solve_started = std::chrono::steady_clock::now();
        const auto solution = online_temporal::solve(solver_labels, row_count, viewport.x, weights, time_limit);
        m_placement_stats.solve_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - solve_started).count();
        m_placement_stats.solver_hit_time_limit = solution.hit_time_limit;
        m_solved_any_frame = true;

        for (size_t i = 0; i < candidates.size(); ++i) {
            const auto& candidate = candidates[i];
            auto& state = m_state[candidate.id];

            const bool placed = solution.rows[i] >= 0;

            if (placed && state.visible && state.row >= 0 && state.row != solution.rows[i]) {
                ++m_placement_stats.row_changes;
            }

            if (placed && !state.visible) {
                state.last_appeared_frame = m_frame;
            }

            if (!placed && state.visible) {
                state.last_disappeared_frame = m_frame;
            }

            state.visible = placed;
            state.row = placed ? solution.rows[i] : state.row;
            state.offset = placed ? solution.offsets[i] : state.offset;
            state.previous_anchor = state.last_seen_frame == m_frame - 1 ? state.anchor : candidate.anchor;
            state.has_previous_anchor = state.last_seen_frame == m_frame - 1;
            state.anchor = candidate.anchor;
            state.width = candidate.width;
            state.ndc_z = candidate.ndc_z;
            state.view_dist = candidate.view_dist;
            state.codepoints = candidate.label->codepoints;
            state.distance = candidate.distance;

            if (placed) {
                m_depth_cue.note(candidate.distance);
            }
            state.icon = label_icon(atlas, appearance, candidate.label->type, state.icon_uv);
            state.last_seen_frame = m_frame;
        }
    }

    m_depth_cue.commit(dt);

    for (auto it = m_state.begin(); it != m_state.end();) {
        auto& state = it->second;
        const bool present_this_frame = state.last_seen_frame == m_frame;

        if (!present_this_frame && state.visible) {
            state.visible = false;
            state.last_disappeared_frame = m_frame;
        }

        if (m_params.alpha_blending) {

            state.alpha = state.visible ? std::min(state.alpha + m_params.fade_in_per_frame, 1.0f) : std::max(0.0f, state.alpha - m_params.fade_out_per_frame);

        } else {

            state.alpha = state.visible ? 1.0f : 0.0f;
        }

        if (state.alpha <= 0.0f && !state.visible) {

            if (!present_this_frame && m_frame - state.last_seen_frame > m_params.invisible_frames) {
                it = m_state.erase(it);
                continue;
            }

            ++it;
            continue;
        }

        if (state.row < 0 || state.row >= rows_that_fit) {
            ++it;
            continue;
        }

        glm::vec2 anchor = state.anchor;

        if (!present_this_frame) {
            // Eq. (22): the anchor of a label that already left the frame is linearly
            // extrapolated so the leader keeps moving smoothly while the label fades out.
            if (state.has_previous_anchor) {
                anchor = state.anchor + 2.0f * (state.anchor - state.previous_anchor);
            }

            state.previous_anchor = state.anchor;
            state.anchor = anchor;
            state.has_previous_anchor = true;
        }

        const float box_bottom_y = region_height - float(state.row) * row_height;
        const float box_top_y = box_bottom_y - line_height;
        const float label_x = anchor.x - state.offset;
        const float alpha = appearance.label_color.w * state.alpha;

        if (present_this_frame) {
            m_temporal.record(it->first, anchor, { label_x, box_top_y }, true, { state.width, line_height }, state.alpha);
        }

        const size_t first_glyph = out.glyph_instances.size();
        const DepthCue cue = depth_cue(appearance, m_depth_cue.depth01(state.distance));
        const glm::vec4 leader_color = cue.hazed(appearance.leader_line_color);
        const glm::vec4 leader_outline = cue.hazed(appearance.leader_outline_color);
        const float leader_width = appearance.leader_line_width_px * cue.width_scale;

        emit_glyphs(state.codepoints, label_x, box_top_y, state.ndc_z, state.view_dist, atlas, appearance, state.icon, state.icon_uv, alpha, out);

        const glm::vec2 leader_start { anchor.x, anchor.y };
        const glm::vec2 leader_end { anchor.x, box_bottom_y };

        // Terrain occlusion of the leader, and dropping a label whose leader is culled along its
        // whole length. The paper draws leaders over the image unconditionally, which is what turning
        // both off restores.
        const bool leader_check = appearance.leader_lines_depth_tested && appearance.hide_labels_with_occluded_leaders;

        if (leader_check) {
            for (size_t i = first_glyph; i < out.glyph_instances.size(); ++i) {
                out.glyph_instances[i].leader_check = 1.0f;
                out.glyph_instances[i].leader_start = leader_start;
                out.glyph_instances[i].leader_end = leader_end;
            }
        }

        out.leader_lines.push_back({
            .start_screen = leader_start,
            .end_screen = leader_end,
            .color
            = { leader_color.x, leader_color.y, leader_color.z, leader_color.w * state.alpha },
            .ndc_z = state.ndc_z,
            .line_width_px = leader_width,
            .depth_tested = appearance.leader_lines_depth_tested ? 1.0f : 0.0f,
            .outline_color = { leader_outline.x, leader_outline.y, leader_outline.z, leader_outline.w * state.alpha },
            .outline_width_px = appearance.leader_outline_width_px * cue.width_scale,
        });

        m_placement_stats.placed += state.visible ? 1 : 0;
        ++it;
    }

    m_placement_stats.boundary = m_placement_stats.placed;
    m_temporal.end_frame(m_placement_stats);
}

} // namespace webgpu_engine

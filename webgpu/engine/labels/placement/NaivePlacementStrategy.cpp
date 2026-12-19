#include "NaivePlacementStrategy.h"

#include <algorithm>

namespace webgpu_engine {

void NaivePlacementStrategy::place(const std::vector<const LabelData*>& labels,
    const PlacementContext& context,
    PlacementOutput& out)
{
    const uboCameraConfig& cam = context.camera;
    const float dt = context.dt;
    const FontAtlasMetrics& atlas = context.atlas;
    const LabelAppearanceParameters& appearance = context.appearance;

    out.glyph_instances.clear();
    out.leader_lines.clear();
    out.visibility_probes.clear();

    const auto& params = m_params;

    const glm::mat4 vp = cam.view_proj_matrix;
    const glm::vec2 vp_size = cam.viewport_size;

    m_temporal.begin_frame(update_camera_still(cam), std::max(0.5f * atlas.line_height * appearance.label_scale, 1.0f));

    m_placement_stats.solve_ms = 0.0f; // no optimiser here - that is the point of the baseline
    m_placement_stats.row_changes = 0;

    struct ProjectedLabel {
        const LabelData* data;
        glm::vec2 anchor;
        float depth;
        float sort_depth;
        float ndc_z;
        float total_w;
        float max_h;
        float distance_fade;
        bool icon;
        glm::vec4 icon_uv;
    };

    std::vector<ProjectedLabel> projected;
    projected.reserve(labels.size());

    for (const LabelData* label_ptr : labels) {
        const auto& label = *label_ptr;
        glm::dvec3 lifted_world = label.world_pos_base + label.up * (double)params.anchor_height_offset_m;
        glm::dvec3 local_pos_d = lifted_world - glm::dvec3(cam.position);
        glm::vec4 clip = vp * glm::vec4(glm::vec3(local_pos_d), 1.0f);

        if (clip.w <= 0.0f)
            continue;

        glm::vec3 ndc = glm::vec3(clip) / clip.w;

        if (ndc.x < -1.1f || ndc.x > 1.1f || ndc.y < -1.1f || ndc.y > 1.1f)
            continue;

        float total_w = 0.0f, max_h = 0.0f;
        glm::vec4 icon_uv { 0.0f };
        const bool icon = label_icon(atlas, appearance, label.type, icon_uv);

        if (icon) {
            total_w = label_icon_extent(atlas, appearance);
            max_h = total_w;

        } else {
            for (uint32_t cp : label.codepoints) {
                auto it = atlas.glyphs.find(cp);
                if (it == atlas.glyphs.end()) {
                    total_w += 8.0f * appearance.label_scale;
                    continue;
                }

                total_w += it->second.advance * appearance.label_scale;
                max_h = std::max(max_h, it->second.size.y * appearance.label_scale);
            }
        }

        if (total_w <= 0.0f || max_h <= 0.0f)
            continue;

        if (total_w < params.min_label_width_px)
            continue;

        float depth = clip.w;
        float sort_depth = depth;

        if (depth >= params.distance_fade_end_m)
            continue;

        float distance_fade = 1.0f;
        if (depth > params.distance_fade_start_m) {
            float t = (depth - params.distance_fade_start_m) / std::max(1.0f, params.distance_fade_end_m - params.distance_fade_start_m);
            distance_fade = 1.0f - glm::clamp(t, 0.0f, 1.0f);
        }

        if (params.temporal_coherence_enabled && m_visible_last_frame.count(label.stable_id)) {
            sort_depth -= params.temporal_bias;
        }

        glm::vec2 anchor { (ndc.x * 0.5f + 0.5f) * vp_size.x, (1.0f - (ndc.y * 0.5f + 0.5f)) * vp_size.y - params.label_vertical_offset_px };
        projected.push_back({ &label, anchor, depth, sort_depth, clip.z / clip.w, total_w, max_h, distance_fade, icon, icon_uv });
    }

    std::sort(projected.begin(), projected.end(), [](const ProjectedLabel& a, const ProjectedLabel& b) { return a.sort_depth < b.sort_depth; });

    std::vector<LabelScreenRect> placed_rects;
    placed_rects.reserve(projected.size());

    std::unordered_set<uint64_t> visible_this_frame;

    std::unordered_map<uint64_t, float> target_alpha;
    target_alpha.reserve(projected.size());

    for (const auto& proj : projected)
        target_alpha[proj.data->stable_id] = 0.0f;

    for (const auto& proj : projected) {
        const auto& label = *proj.data;

        float pen_x = proj.anchor.x - proj.total_w * 0.5f;
        float pen_y = proj.anchor.y;

        LabelScreenRect rect { .min = { pen_x - params.label_padding_px, pen_y - proj.max_h - params.label_padding_px },
            .max = { pen_x + proj.total_w + params.label_padding_px, pen_y + params.label_padding_px } };

        float label_area = (rect.max.x - rect.min.x) * (rect.max.y - rect.min.y);

        float occluded_area = 0.0f;

        for (const auto& placed : placed_rects) {
            float ix = std::max(0.0f, std::min(rect.max.x, placed.max.x) - std::max(rect.min.x, placed.min.x));
            float iy = std::max(0.0f, std::min(rect.max.y, placed.max.y) - std::max(rect.min.y, placed.min.y));

            occluded_area += ix * iy;
        }

        float occlusion = std::min(1.0f, occluded_area / label_area);
        if (occlusion >= params.occlusion_drop_threshold)
            continue;

        placed_rects.push_back(rect);
        visible_this_frame.insert(label.stable_id);
        target_alpha[label.stable_id] = proj.distance_fade;
    }

    float fade_rate = (params.fade_duration_s > 0.001f) ? (1.0f / params.fade_duration_s) : 1000.0f;
    float max_delta = fade_rate * dt;

    for (const auto& proj : projected) {
        const auto& label = *proj.data;
        float current_alpha = 0.0f;

        auto alpha_it = m_label_alpha.find(label.stable_id);
        if (alpha_it != m_label_alpha.end())
            current_alpha = alpha_it->second;

        float target = target_alpha[label.stable_id];
        current_alpha = move_towards(current_alpha, target, max_delta);

        if (current_alpha <= 0.001f && target <= 0.001f) {
            m_label_alpha.erase(label.stable_id);
            continue;
        }
        m_label_alpha[label.stable_id] = current_alpha;

        float pen_x = proj.anchor.x - proj.total_w * 0.5f;
        float pen_y = proj.anchor.y;

        glm::dvec3 lifted_world = label.world_pos_base + label.up * (double)params.anchor_height_offset_m;
        glm::dvec3 local_pos_d = lifted_world - glm::dvec3(cam.position);
        glm::vec4 clip2 = vp * glm::vec4(glm::vec3(local_pos_d), 1.0f);

        float ndc_z = (clip2.w > 0.0f) ? clip2.z / clip2.w : proj.ndc_z;
        float view_dist = (float)glm::length(local_pos_d);

        float alpha = appearance.label_color.w * current_alpha;

        // Every label this algorithm draws is in place, so the mode never changes and the residual
        // is pure layout churn: the greedy pass reordering, or a label losing and regaining a slot.
        m_temporal.record(label.stable_id, proj.anchor, { pen_x, pen_y }, false, { proj.total_w, atlas.line_height * appearance.label_scale }, current_alpha);

        if (proj.icon) {
            out.glyph_instances.push_back({
                .screen_pos = { pen_x, pen_y },
                .size = { proj.total_w, proj.total_w },
                .uv_min = { proj.icon_uv.x, proj.icon_uv.y },
                .uv_max = { proj.icon_uv.z, proj.icon_uv.w },
                .color = { appearance.label_color.x, appearance.label_color.y, appearance.label_color.z, alpha },
                .ndc_z = ndc_z,
                .view_dist = view_dist,
                .is_icon = 1.0f,
            });

            continue;
        }

        for (uint32_t cp : label.codepoints) {
            auto it = atlas.glyphs.find(cp);
            if (it == atlas.glyphs.end()) {
                pen_x += 8.0f * appearance.label_scale;
                continue;
            }
            const auto& gm = it->second;

            out.glyph_instances.push_back({
                .screen_pos = { pen_x + gm.offset.x * appearance.label_scale, pen_y + gm.offset.y * appearance.label_scale },
                .size = gm.size * appearance.label_scale,
                .uv_min = gm.uv_min,
                .uv_max = gm.uv_max,
                .color = { appearance.label_color.x, appearance.label_color.y, appearance.label_color.z, alpha },
                .ndc_z = ndc_z,
                .view_dist = view_dist,
            });
            pen_x += gm.advance * appearance.label_scale;
        }
    }

    m_visible_last_frame = std::move(visible_this_frame);

    m_placement_stats.candidates = int(projected.size());
    m_placement_stats.in_place = int(m_visible_last_frame.size());
    m_placement_stats.boundary = 0;
    m_placement_stats.placed = m_placement_stats.in_place;
    m_temporal.end_frame(m_placement_stats);
}

} // namespace webgpu_engine

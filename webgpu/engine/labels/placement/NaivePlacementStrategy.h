#pragma once

#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>

#include "LabelPlacementStrategy.h"

namespace webgpu_engine {

class NaivePlacementStrategy : public LabelPlacementStrategy {
public:
    struct Parameters {
        float anchor_height_offset_m = 0.0f;
        float label_vertical_offset_px = 25.0f;
        float label_padding_px = 16.0f;
        float occlusion_drop_threshold = 0.15f;
        float min_label_width_px = 18.0f;

        bool temporal_coherence_enabled = false;
        float temporal_bias = 2000.0f;

        float distance_fade_start_m = 15000.0f;
        float distance_fade_end_m = 30000.0f;
        float fade_duration_s = 0.35f;

     //   LabelRenderMode render_mode = NAIVE_CPU;
    };

    void place(const std::vector<const LabelData*>& labels, const PlacementContext& context, PlacementOutput& out) override;

    void invalidate() override
    {
        m_visible_last_frame.clear();
        m_label_alpha.clear();
        m_temporal.reset();
        reset_camera_still();
    }

    Parameters& parameters() { return m_params; }

private:
    Parameters m_params;

    // Keyed by stable_id, not by LabelData address. A tile that is refetched replaces its label
    // storage, so every pointer into it dies and the fade memory would have to be thrown away with
    // it - which restarts the fade of every label on screen, not just the ones in that tile.
    std::unordered_set<uint64_t> m_visible_last_frame;
    std::unordered_map<uint64_t, float> m_label_alpha;

    // Only used to report whether the camera moved, so the temporal numbers can be read against a
    // still view. This algorithm has nothing to cache on it.

    static float move_towards(float current, float target, float max_delta)
    {
        if (std::abs(target - current) <= max_delta)
            return target;
        return current + (target > current ? max_delta : -max_delta);
    }
};

} // namespace webgpu_engine

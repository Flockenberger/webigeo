#pragma once

#include <vector>

#include "PlacementStats.h"
#include "webgpu/engine/UniformBufferObjects.h"
#include "webgpu/engine/labels/LabelTypes.h"

namespace webgpu_engine {

// Everything a placement algorithm needs about the current frame, apart from the labels.
struct PlacementContext {
    const uboCameraConfig& camera;
    float dt = 0.0f;
    const FontAtlasMetrics& atlas;
    const LabelAppearanceParameters& appearance;

    // Per label, the fraction of its in-place box not behind terrain, measured by the GPU probe one
    // or two frames ago. Missing entries mean "not measured", which is read as fully visible.
    const std::unordered_map<uint64_t, float>* label_visibility = nullptr;
};

class LabelPlacementStrategy {
public:
    virtual ~LabelPlacementStrategy() = default;

    virtual void place(const std::vector<const LabelData*>& labels, const PlacementContext& context, PlacementOutput& out) = 0;

    // Called whenever the backing label storage is rebuilt, so state keyed by
    // `const LabelData*` doesn't end up pointing at freed memory.
    virtual void invalidate() { }

    const PlacementStats& placement_stats() const { return m_placement_stats; }

    // Timed by the renderer around place(), since measuring it there covers all three algorithms
    // identically instead of each one timing itself.
    void set_place_ms(float ms) { m_placement_stats.place_ms = ms; }

    void set_keep_layout(bool keep) { m_temporal.set_keep_layout(keep); }
    const std::vector<TrackedLabel>& drawn_layout() const { return m_temporal.layout(); }

protected:
    // view_proj_matrix is relative to the camera, so a camera that only translates leaves it
    // unchanged. Its position has to be compared as well.
    bool update_camera_still(const uboCameraConfig& camera)
    {
        const bool still = m_has_last_camera && m_last_view_projection == camera.view_proj_matrix && m_last_camera_position == camera.position;

        m_last_view_projection = camera.view_proj_matrix;
        m_last_camera_position = camera.position;
        m_has_last_camera = true;

        return still;
    }

    void reset_camera_still() { m_has_last_camera = false; }

    PlacementStats m_placement_stats;
    TemporalTracker m_temporal;

    // Shared for the same reason as the tracker: the depth cue has to look identical under every
    // algorithm that displaces labels, or a comparison between them compares the cues too.
    DepthCueRange m_depth_cue;

private:
    glm::mat4 m_last_view_projection { 0.0f };
    glm::vec4 m_last_camera_position { 0.0f };
    bool m_has_last_camera = false;
};

} // namespace webgpu_engine

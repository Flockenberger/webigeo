#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>

#include "nucleus/tile/types.h"
#include "nucleus/vector_tile/types.h"

namespace webgpu_engine {

struct LabelScreenRect {
    glm::vec2 min, max;
};

// This simple char lookup approach didnt work because we have
//"umlaute" which means they are not simply chars but wide chars (2byte)
// so for the glyph lookup we need the actual codepoint instead
struct LabelData {
    std::string text;
    std::vector<uint32_t> codepoints;

    double lat = 0.0;
    double lon = 0.0;
    double altitude = 0.0;

    glm::dvec3 world_pos_base; // ECEF position at csv_alt (no offset applied)
    glm::dvec3 up;
    float importance = 0.0f;
    nucleus::tile::Id tile_id;

    // Derived from the point of interest itself, not from its tile, so per-label state
    // survives tile eviction and zoom level changes. Temporal coherence depends on it.
    uint64_t stable_id = 0;
    nucleus::vector_tile::PointOfInterest::Type type = nucleus::vector_tile::PointOfInterest::Type::Unknown;
};

constexpr size_t label_type_count = size_t(nucleus::vector_tile::PointOfInterest::Type::NumberOfElements);

// Because in the bobak paper everything is described in pixel offsets/heights I assumed
// a default size for which the UI settings then get normalized against in regards to the actual
// viewport since I didnt want pixel offsets/values in UI just to need to change them on different screens (thinking of phones,
// landscape mode and the like)
constexpr float reference_viewport_height_px = 1080.0f;
constexpr float reference_label_scale = 0.5f;

struct GlyphMetrics {
    glm::vec2 uv_min;
    glm::vec2 uv_max;
    glm::vec2 offset; // pixel offset from pen origin
    glm::vec2 size; // glyph size in px at base size
    float advance; // horizontal advance in px at base size
};

struct FontAtlasMetrics {
    std::unordered_map<uint32_t, GlyphMetrics> glyphs;
    float line_height = 0.0f; // full line box height at base size
    float base = 0.0f; // baseline distance from the top of the line box

    // Per point-of-interest type: umin, vmin, umax, vmax in the icon atlas. umax <= umin = no icon.
    std::array<glm::vec4, label_type_count> icon_uv {};
};

// A displaced label sits outside the scene and is not depth tested itself, so terrain standing in
// front of the feature hides the leader but leaves the text floating. leader_check turns on a
// second test in the shader: the leader segment is sampled against the depth buffer and the
// primitive is dropped when every sample is behind terrain.
struct alignas(16) GlyphInstance {
    // Writing down the offsets because man that has cost me time before
    glm::vec2 screen_pos; // offset  0, 8 bytes
    glm::vec2 size; // offset  8, 8 bytes
    glm::vec2 uv_min; // offset 16, 8 bytes
    glm::vec2 uv_max; // offset 24, 8 bytes
    glm::vec4 color; // offset 32, 16 bytes
    float ndc_z; // offset 48, 4 bytes
    float view_dist = 0; // offset 52
    float depth_tested = 1.0f; // offset 56 - boundary labels sit outside the scene, so they skip it
    float leader_check = 0.0f; // offset 60
    glm::vec2 leader_start { 0.0f }; // offset 64, 8 bytes
    glm::vec2 leader_end { 0.0f }; // offset 72, 8 bytes
    float is_icon = 0.0f; // offset 80
    float _pad0 = 0; // offset 84
    float _pad1 = 0; // offset 88
    float _pad2 = 0; // offset 92, total 96
};

struct alignas(16) LeaderLineInstance {
    glm::vec2 start_screen; // offset  0, 8 bytes
    glm::vec2 end_screen; // offset  8, 8 bytes
    glm::vec4 color; // offset 16, 16 bytes
    float ndc_z; // offset 32, 4 bytes
    float line_width_px; // offset 36, 4 bytes
    float depth_tested = 1.0f; // offset 40
    float leader_check = 0.0f; // offset 44
    glm::vec4 outline_color = { 0.0f, 0.0f, 0.0f, 0.0f }; // offset 48, 16 bytes
    float outline_width_px = 0.0f; // offset 64
    float _pad3 = 0; // offset 68
    glm::vec2 leader_start { 0.0f }; // offset 72, 8 bytes
    glm::vec2 leader_end { 0.0f }; // offset 80, 8 bytes
    float _pad4 = 0; // offset 88
    float _pad5 = 0; // offset 92, total 96
};

static_assert(sizeof(GlyphInstance) == 96);
static_assert(offsetof(GlyphInstance, leader_start) == 64);
static_assert(offsetof(GlyphInstance, leader_end) == 72);
static_assert(offsetof(GlyphInstance, is_icon) == 80);
static_assert(sizeof(LeaderLineInstance) == 96);
static_assert(offsetof(LeaderLineInstance, outline_color) == 48);
static_assert(offsetof(LeaderLineInstance, leader_start) == 72);
static_assert(offsetof(LeaderLineInstance, leader_end) == 80);

struct alignas(16) LabelParams {
    float px_range = 4.0f;
    float outline_width_px = 1.25f;
    float terrain_fade_range_m = 50.0f;
    float terrain_bias_m = 2.0f;
    glm::vec4 outline_color = { 0.0f, 0.0f, 0.0f, 1.0f };
};

// Removed for now, used the already existing PoiType form nucleus and
// Label the render mode got replaced by the PlacementAlgorithm.

// enum LabelRenderMode : uint8_t { NAIVE_CPU = 0, NAIVE_GPU };
// enum LabelType : uint8_t { PEAK = 0, PLACE };

enum class PlacementAlgorithm : uint8_t {
    NAIVE_IN_PLACE = 0,

    ONLINE_TEMPORAL,

    HYBRID_CUSTOM,
};

// Drawing/appearance settings shared by every placement algorithm.
struct LabelAppearanceParameters {
    float label_scale = 0.5f;

    // Not an independent setting: MsdfFontAtlas writes the distance range it generated with here,
    // and the shader needs the two to agree or the glyph antialiasing is wrong.
    float px_range = 4.0f;
    float outline_width_px = 0.3f;
    glm::vec4 outline_color = { 0.0f, 0.0f, 0.0f, 1.0f };
    glm::vec4 label_color = { 1.0f, 1.0f, 1.0f, 1.0f };

    // Displaced labels are tinted so the two kinds are distinguishable at a glance - without it
    // a mixed layout reads as one undifferentiated field of text.
    glm::vec4 boundary_label_color = { 1.0f, 1.0f, 1.0f, 1.0f };
    float terrain_fade_range_m = 50.0f;
    float terrain_bias_m = 2.0f;
    float leader_line_width_px = 2.0f;
    glm::vec4 leader_line_color = { 0.0f, 0.0f, 0.0f, 1.0f };

    // Aerial perspective: with distance the whole decoration of a displaced label converges
    // towards the haze colour, its lines thin out and its plate loses opacity, so depth is read off
    // the label rather than guessed from its row. The near end is the leader colour and width
    // above, so a cue that touches everything needs no second set of near settings.
    bool depth_cue_enabled = true;
    glm::vec4 depth_haze_color = { 0.80f, 0.88f, 0.97f, 1.0f };
    float depth_cue_strength = 0.9f;
    float depth_far_width_scale = 0.45f;
    float depth_far_plate_alpha = 0.4f;

    // A leader belongs to a point in the scene, so it should disappear behind terrain standing
    // in front of that point rather than being painted over the mountain.
    bool leader_lines_depth_tested = true;

    // Once the leader is culled along its whole length the feature is entirely behind terrain,
    // and the text left hanging in the region points at nothing the user can see. Needs the
    // leader to be depth tested to mean anything.
    bool hide_labels_with_occluded_leaders = true;

    // A thin bright line vanishes against snow or rock; an outline keeps it readable on any
    // background, the same reason the glyphs have one.
    glm::vec4 leader_outline_color = { 0.0f, 0.0f, 0.0f, 0.85f };
    float leader_outline_width_px = 0.5f;

    // Bracket under a displaced label: the bottom edge of its box plus short stubs up the sides,
    // drawn in the leader colour. The leader terminates on that line, so which label a leader
    // belongs to stops being guesswork in a stacked column.
    bool draw_boundary_bracket = true;
    float boundary_bracket_side_fraction = 0.5f;

    // Plate drawn behind a displaced label. A column of stacked labels is very hard to read
    // without one: there is nothing to show where one label ends and the next begins, and
    // leaders passing through from higher rows add to the confusion.
    // Takes the leader's colour rather than one of its own, so the plate, the leader and the
    // bracket are one object and haze together under the depth cue.
    bool draw_boundary_plate = true;
    float boundary_plate_opacity = 1.0f;
    float boundary_plate_padding_px = 3.0f;

    // Draw these types as their nucleus icon instead of their name.
    std::array<bool, label_type_count> icon_labels {};
    float icon_scale = 1.0f; // of the line box height
};

// Normalised depth for the visual cue. The question it answers is "which of these displaced
// labels is further?", so it is normalised over the displaced labels **alone**: in a hybrid layout
// they are a narrow slice of the candidate set, and normalising over everything - including the
// in-place labels right in front of the camera - leaves the whole stack looking equally distant,
// which is the failure this replaces.
//
// Logarithmic, because the set can span a factor of a hundred in distance. Eased, because a label
// entering or leaving would otherwise recolour every other label in one frame. Floored at a minimum
// span, because a set that genuinely sits at one depth should look that way instead of being
// stretched across the full contrast range.
class DepthCueRange {
public:
    void begin_frame()
    {
        m_frame_min = std::numeric_limits<float>::max();
        m_frame_max = std::numeric_limits<float>::lowest();
    }

    void note(float distance_m)
    {
        const float log_distance = std::log(std::max(distance_m, 1.0f));
        m_frame_min = std::min(m_frame_min, log_distance);
        m_frame_max = std::max(m_frame_max, log_distance);
    }

    void commit(float dt)
    {
        if (m_frame_min > m_frame_max) {
            return; // nothing displaced this frame; hold the range for the ones fading out
        }

        if (!m_has_range) {
            m_min = m_frame_min;
            m_max = m_frame_max;
            m_has_range = true;
            return;
        }

        const float follow = 1.0f - std::exp(-dt / smoothing_s);
        m_min += (m_frame_min - m_min) * follow;
        m_max += (m_frame_max - m_max) * follow;
    }

    // 0 at the nearest displaced label, 1 at the furthest.
    float depth01(float distance_m) const
    {
        if (!m_has_range) {
            return 0.0f;
        }

        const float span = std::max(m_max - m_min, min_log_span);
        return std::clamp((std::log(std::max(distance_m, 1.0f)) - m_min) / span, 0.0f, 1.0f);
    }

    void reset() { *this = DepthCueRange {}; }

private:
    static constexpr float smoothing_s = 0.5f;
    static constexpr float min_log_span = 0.9f; // full contrast needs a factor of ~2.5 in distance

    float m_min = 0.0f;
    float m_max = 0.0f;
    bool m_has_range = false;
    float m_frame_min = std::numeric_limits<float>::max();
    float m_frame_max = std::numeric_limits<float>::lowest();
};

// Everything the cue does to one label, so that leader, outline, bracket and plate cannot drift
// apart between the algorithms that draw them.
struct DepthCue {
    float depth01 = 0.0f;
    float haze_amount = 0.0f;
    float width_scale = 1.0f;
    float plate_alpha_scale = 1.0f;
    glm::vec4 haze { 0.0f };

    glm::vec4 hazed(glm::vec4 color) const { return glm::vec4(glm::mix(glm::vec3(color), glm::vec3(haze), haze_amount), color.w); }
};

inline DepthCue depth_cue(const LabelAppearanceParameters& appearance, float depth01)
{
    DepthCue cue;

    if (!appearance.depth_cue_enabled) {
        return cue;
    }

    cue.depth01 = std::clamp(depth01, 0.0f, 1.0f);
    cue.haze_amount = cue.depth01 * appearance.depth_cue_strength;
    cue.width_scale = glm::mix(1.0f, appearance.depth_far_width_scale, cue.depth01);
    cue.plate_alpha_scale = glm::mix(1.0f, appearance.depth_far_plate_alpha, cue.depth01);
    cue.haze = appearance.depth_haze_color;
    return cue;
}

inline bool label_icon(
    const FontAtlasMetrics& atlas, const LabelAppearanceParameters& appearance, nucleus::vector_tile::PointOfInterest::Type type, glm::vec4& uv)
{
    const size_t index = std::min(size_t(type), label_type_count - 1);

    if (!appearance.icon_labels[index] || atlas.icon_uv[index].z <= atlas.icon_uv[index].x) {
        return false;
    }

    uv = atlas.icon_uv[index];
    return true;
}

inline float label_icon_extent(const FontAtlasMetrics& atlas, const LabelAppearanceParameters& appearance)
{
    return std::max(atlas.line_height * appearance.label_scale, 1.0f) * std::max(appearance.icon_scale, 0.1f);
}

// One label box the GPU is asked to measure terrain occlusion over. Always the box the label would
// occupy *in place*, whichever mode it is currently in, so the measurement that promoted a label to
// a leader line keeps being refreshed and can bring it back down again.
struct VisibilityProbe {
    uint64_t id = 0;
    glm::vec2 box_min { 0.0f };
    glm::vec2 box_max { 0.0f };
    float ndc_z = 0.0f;
};

struct PlacementOutput {
    std::vector<GlyphInstance> glyph_instances;
    std::vector<LeaderLineInstance> leader_lines;
    std::vector<VisibilityProbe> visibility_probes;
};

} // namespace webgpu_engine

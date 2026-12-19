#pragma once

#include <cstdint>
#include <unordered_map>

#include "LabelPlacementStrategy.h"
#include "OnlineTemporalSolver.h"

namespace webgpu_engine {

// One-sided boundary labeling after the OnlineTemporal method of Bobak, Cmolik and Cadik,
// "Temporally Stable Boundary Labeling for Interactive and Non-Interactive Dynamic Scenes"
// (Computers & Graphics, 2021). Labels are placed into discrete rows of a labeling region at
// the top of the screen and connected to their anchors by vertical leaders; every frame the
// single stage position assignment of Sec. 5.1 is solved as a MIQP over the current frame and
// its immediate predecessor. The feature prominence / visibility optimization of Sec. 6.1 and
// the alpha blending of Sec. 6.2 are implemented as described in Sec. 6.
class OnlineTemporalPlacementStrategy : public LabelPlacementStrategy {
public:
    struct Parameters {
        float anchor_height_offset_m = 0.0f;
        float labeling_region_height_px = 250.0f;
        float row_spacing_px = 4.0f;

        // The MIQP is NP-hard and the paper reports its timings up to 40 labels, so the least
        // prominent candidates beyond this count are not handed to the solver at all.
        int max_labels = 40;

        online_temporal::Weights weights;

        // Compound prominence (Eq. 14). The tile data has no Google score, so the point of
        // interest's own importance attribute takes that role.
        float prominence_elevation_weight = 1.0f;
        float prominence_distance_weight = 0.2f;
        float prominence_score_weight = 0.8f;

        int visible_frames = 20; // n of V (Eq. 17)
        int invisible_frames = 10; // n of N (Eq. 19)

        bool alpha_blending = true; // OnlineTemporalAlpha (Sec. 6.2)
        float fade_in_per_frame = 0.1f; // kappa^v_delta
        float fade_out_per_frame = 0.2f; // kappa^n_delta
    };


private:
    struct LabelState {
        int row = -1;
        float offset = 0.0f;
        float alpha = 0.0f;
        bool visible = false;

        int last_appeared_frame = -1; // f^{n->v}
        int last_disappeared_frame = -1; // f^{v->n}
        int last_seen_frame = -1;

        glm::vec2 anchor { 0.0f };
        glm::vec2 previous_anchor { 0.0f };
        bool has_previous_anchor = false;

        float width = 0.0f;
        float ndc_z = 0.0f;
        float view_dist = 0.0f;
        float distance = 0.0f; // metres, for the depth cue
        bool icon = false;
        glm::vec4 icon_uv { 0.0f };

        std::vector<uint32_t> codepoints;
    };

    struct Candidate {
        const LabelData* label = nullptr;
        uint64_t id = 0;
        glm::vec2 anchor { 0.0f };
        float width = 0.0f;
        float ndc_z = 0.0f;
        float view_dist = 0.0f;
        float distance = 0.0f;
        float elevation = 0.0f;
        float score = 0.0f;
        float prominence = 0.0f;
    };

    Parameters m_params;
    std::unordered_map<uint64_t, LabelState> m_state;
    int m_frame = 0;
    bool m_solved_any_frame = false;

    // Reported so the temporal numbers can be read against a still view. Purely observational: the
    // method itself does not cache on it.


public:

    void place(const std::vector<const LabelData*>& labels, const PlacementContext& context, PlacementOutput& out) override;

    void invalidate() override
    {
        m_state.clear();
        m_temporal.reset();
        m_depth_cue.reset();
        reset_camera_still();
        m_solved_any_frame = false;
    }

    Parameters& parameters() { return m_params; }
};

} // namespace webgpu_engine

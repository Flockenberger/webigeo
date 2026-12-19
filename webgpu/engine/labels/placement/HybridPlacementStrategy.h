#pragma once

#include <array>
#include <cstdint>
#include <unordered_map>

#include "DepthBandBoundarySolver.h"
#include "LabelPlacementStrategy.h"
#include "MiqpBoundarySolver.h"
#include "OnlineTemporalSolver.h"

namespace webgpu_engine {

enum class LabelModePreference : uint8_t 
{
    //Automatic lets the solver decide
    Automatic = 0,

    //Always forces them to be rendered in place (so no leader line)
    AlwaysInPlace,

    //The other way around from InPlace, always forces it to be rendered with leader line
    AlwaysBoundary 
};

// Where the labeling region is allowed to sit.
enum class LabelingRegionMode : uint8_t {
    // The band of sky above the terrain silhouette. Displaced labels never cover the scene, at
    // the cost of the region collapsing when the horizon leaves the frame.
    AboveHorizon = 0,

    // The paper's arrangement: a strip of constant height at the top of the screen, which may lie
    // over terrain. Always available, including in a top-down view.
    FixedStrip,
};

enum class BoundarySolverKind : uint8_t {
    Miqp = 0, // Bobak et al. Sec. 5.1
    DepthBands,
};

// Per point-of-interest-type tuning. Settlements read badly on a leader line and should not
// silently disappear, webcams are the least interesting - that kind of distinction lives here
// rather than being hardcoded in the placement logic.
struct LabelTypeSettings {

    float prominence_weight = 1.0f;
    float prominence_bias = 0.0f;

    bool never_cull = false;

    LabelModePreference preference = LabelModePreference::Automatic;
};

struct Candidate {
    const LabelData* label = nullptr;
    uint64_t id = 0;
    size_t type = 0;

    glm::vec2 anchor { 0.0f };
    float width = 0.0f;
    float ndc_z = 0.0f;
    float view_dist = 0.0f;
    float distance = 0.0f;
    float elevation = 0.0f;
    float score = 0.0f;

    float prominence = 0.0f;
    float prominence01 = 0.0f;
    float distance01 = 0.0f;

    // 1 at the nearest label, 0 at the furthest, on a logarithmic scale.
    float proximity01 = 0.0f;
    std::vector<uint32_t> display_codepoints; // empty means "use the label's own"

    // Distance from the screen centre in focus-box units: <= 1 means inside the box.
    float focus_distance = 0.0f;
    float crowding = 0.0f;

    // Fraction of the label's in-place box the GPU probe found in front of terrain, 1 when it has
    // not been measured yet.
    float visibility = 1.0f;
    bool unreadable = false;

    bool boundary = false;
    bool placed = false;
    int solver_index = -1;
};

std::array<LabelTypeSettings, label_type_count> default_label_type_settings();

// Bobak's weights, except that the horizontal coherence term (10c) is weighted far higher. The
// paper lets a label track its anchor almost rigidly, which is fine for a layout that is only
// ever read as a whole; here a displaced label that holds still while the camera pans is much
// easier to actually read.
online_temporal::Weights default_hybrid_weights();

// Hybrid focus-and-boundary labeling. Labels near the centre of the screen, where the user is
// looking, are drawn in place with no leader line. Labels out at the periphery, and labels in
// screen regions that are crowded because the view grazes a ridge, are displaced into a
// labeling region that tracks the terrain skyline and are connected by vertical leaders,
// placed with the MIQP of Bobak et al. Sec. 5.1.
class HybridPlacementStrategy : public LabelPlacementStrategy {
public:
    struct Parameters {
        float anchor_height_offset_m = 0.0f;
        float label_vertical_offset_px = 10.f;
        float label_padding_px = 4.0f;

        // Which labels are shown is decided by prominence and by screen space alone. There is
        // deliberately no draw distance here: a distant summit that is prominent enough is
        // exactly the one worth a leader line, and cutting it at an arbitrary metric radius -
        // which is what the naive baseline does - would throw away the orientation cues this
        // algorithm exists to provide.
        int max_labels = 300;
        
        // The MIQP is the expensive half of this design, so the whole point of the hybrid is to
        // hand it as few labels as possible and let the cheap in-place pass carry the rest.
        int max_boundary_labels = 15;
        
        // Hard ceiling on solver time. Eq. (24) alone asks for exp(0.05 * n) seconds on a fresh
        // frame, which is seconds of stall at interactive rates; the incumbent found so far is
        // used instead.
        float max_solve_ms = 6.0f;
        
        // Fraction of the *visible terrain* - the band between the horizon and the bottom of the
        // frame - whose lower part is always placed in place. Measuring against the horizon
        // rather than against the screen makes the zone follow the viewing angle: it is the near
        // ground the user is looking across, which moves down the screen as the camera tilts up.
        // Falls back to a plain fraction of the viewport when no horizon is in frame.
        float inplace_below_fraction = 0.9f;
        
        // Alternative slots, stacked a line apart, tried before an in-place label is given up on.
        int inplace_stack_attempts = 1;
        
        // Empty space reserved between neighbouring labels in a row. Constraint (11) only stops
        // them from overlapping, so without a gap two labels sitting side by side in the same
        // row read as one run of text.
        float boundary_label_gap_px = 22.0f;
       
        // Truncate displaced labels to this width with an ellipsis, 0 disables. Long names in a
        // stack of rows are most of the visual clutter a boundary layout produces.
        float max_boundary_label_width_px = 0.0f;
        float min_label_width_px = 0.0f;

        // Focus region: an axis aligned box around the screen centre, given as fractions of the
        // half viewport. It is deliberately tighter above the centre than below, because a peak
        // sitting high in the frame is one the user is looking past rather than at.
        
        
        // The box is a guarantee, not a pressure term: a label inside it is always drawn in
        // place. It says nothing about labels outside, which are decided on crowding as usual -
        // being off centre is not by itself a reason to displace a label, let alone drop it.
        float focus_half_width = 0.5f;
        float focus_half_height_above = 0.5f;
        float focus_half_height_below = 0.5f;
        
        // A label already in place keeps the guarantee until it is this far past the box edge, so
        // one sitting exactly on the boundary does not flip modes as the camera drifts.
        float focus_hysteresis = 0.65f;

        // Added to the selection score of labels inside the focus box, so the centre of the view
        // is never left empty just because the most prominent summits happen to be off to the
        // side. Without it the global prominence cull is blind to where the user is looking.
        float centre_selection_bonus = 0.35f;

        float crowding_weight = 1.0f;
        float crowding_radius_px = 90.0f;
        float crowding_saturation = 4.0f;
        
        // Pushes far away but important summits out to the boundary instead of losing them in
        // the clutter, so they keep working as orientation points.
        float distant_prominence_weight = 0.6f;
        float displace_enter_threshold = 0.55f;
        float displace_exit_threshold = 0.35f;
        float min_mode_s = 1.25f;

        // Occlusion feedback: a label whose in-place box is mostly behind terrain cannot be read
        // where it stands, so the measured visible fraction enters the displacement pressure, and
        // below the unreadable limit it also waives the rules that would otherwise pin the label in
        // place - an unreadable label in the middle of the screen is still unreadable.
        bool occlusion_promotion = true;
        float occlusion_weight = 1.0f;
        float occlusion_unreadable_below = 0.55f;
        float occlusion_hysteresis = 0.15f;

        LabelingRegionMode region_mode = LabelingRegionMode::AboveHorizon;

        // Floor of the strip in FixedStrip mode - the y the bottom row sits at, with rows stacking
        // upward from it. Interpolated on the camera pitch between the two: the maximum when the
        // view grazes along the terrain and the horizon is low in the frame, the minimum when the
        // camera looks down and the horizon has climbed to the top. Unlike max_region_height_px
        // these are targets rather than a ceiling; the strip does not shrink to clear the terrain.
        float fixed_region_min_floor_px = 150.0f;
        float fixed_region_max_floor_px = 400.0f;

        // Labeling region: the band of sky above the horizon
        float horizon_margin_px = 20.0f;
        
        // Below this much free sky the boundary region is abandoned entirely and everything is
        // placed in place - looking down at the ground has no horizon to hang labels from.
        float min_usable_region_height_px = 50.0f;
        float max_region_height_px = 500.0f;
        float region_follow_rate_px_per_s = 2100.0f;
        float row_spacing_px = 20.0f;
        
        // Rows stack upwards from the skyline, and criterion C4 sends the most distant label to
        // the highest row, so an unbounded row count throws far labels at the top of the screen.
        // Keeping the stack shallow holds the whole layout close to the horizon.
        int max_rows = 4;
        
        // Shorter than this a leader is not worth drawing, and the label is kept in place.
        float min_leader_length_px = 10.0f;

        BoundarySolverKind boundary_solver = BoundarySolverKind::Miqp;
        float band_hysteresis = 0.7f; // fraction of a band
        float min_row_s = 5.0f;
        float band_range_smoothing_s = 5.0f;
        float band_look_ahead_s = 0.0f;

        // Boundary solver, Bobak et al. Sec. 5.1 and 6.1
        online_temporal::Weights weights = default_hybrid_weights();
        int visible_frames = 20;
        int invisible_frames = 10;

        // Compound prominence, Eq. (14)
        float prominence_elevation_weight = 0.70f;
        float prominence_distance_weight = 0.2f;
        float prominence_score_weight = 1.10f;

        // Ordering the in-place pass by prominence alone lets a prominent summit far up the valley
        // take the slot a peak right in front of the camera needed. Proximity is measured on a
        // logarithmic scale, which makes it invariant to how far away the scene as a whole happens
        // to be, and raised to a power so that only labels genuinely close to the camera gain much
        // - a mid-distance label should still lose to a more prominent one.
        float inplace_proximity_weight = 0.6f;
        float inplace_proximity_falloff = 3.0f;

        // Temporal coherence
        float inplace_keep_bonus = 1.5f;
        bool alpha_blending = true;
        float fade_in_s = 0.17f;
        float fade_out_s = 0.08f;
        float layout_ease_s = 0.1f; // time constant; 0 = layout changes snap

        std::array<LabelTypeSettings, label_type_count> types = default_label_type_settings();
    };

    // What is specific to this algorithm; everything shared with the other two - counts, timings
    // and the temporal metrics - lives in PlacementStats, so the three stay comparable.
    struct Stats {
        int rows = 0;

        int occluded = 0; // candidates unreadable in place, whatever became of them
        int occluded_in_place = 0;
        int occluded_displaced = 0;
        int occluded_dropped = 0;

        bool region_available = false;
        float region_floor = 0.0f;
        float horizon_y = 0.0f;
    };

    void place(const std::vector<const LabelData*>& labels, const PlacementContext& context, PlacementOutput& out) override;

    void invalidate() override
    {
        m_state.clear();
        m_temporal.reset();
        m_frame = 0;
        m_time_s = 0.0;
        reset_camera_still();
        m_miqp_solver.reset();
        m_band_solver.reset();
        m_depth_cue.reset();
        m_region_initialised = false;
    }

    Parameters& parameters() { return m_params; }
    const Stats& stats() const { return m_stats; }

private:
    struct LabelState {
        bool boundary = false;
        double mode_since_s = -1.0;
        double row_since_s = -1.0;
        float anchor_velocity_x = 0.0f; // px/s

        bool visible = false;
        float alpha = 0.0f;
        float leader_alpha = 0.0f;

        int last_appeared_frame = -1; // f^{n->v}
        int last_disappeared_frame = -1; // f^{v->n}
        int last_seen_frame = -1;

        int row = -1;
        float offset = 0.0f;
        int inplace_slot = 0; // which stacked in-place slot the label held, for coherence

        glm::vec2 transition_offset { 0.0f };

        glm::vec2 anchor { 0.0f };
        glm::vec2 previous_anchor { 0.0f };
        bool has_previous_anchor = false;

        bool drawn_boundary = false;
        int drawn_row = -1;
        float drawn_offset = 0.0f;
        int drawn_slot = 0;
        float drawn_floor = 0.0f;
        bool has_drawn_layout = false;


        float width = 0.0f;
        float ndc_z = 0.0f;
        float view_dist = 0.0f;
        float distance = 0.0f; // metres, for the depth cue
        bool icon = false;
        glm::vec4 icon_uv { 0.0f };
        std::vector<uint32_t> codepoints;
    };

    Parameters m_params;
    Stats m_stats;
    std::unordered_map<uint64_t, LabelState> m_state;
    int m_frame = 0;
    double m_time_s = 0.0;
    float m_region_floor = 0.0f;
    bool m_region_initialised = false;
    bool m_region_was_available = false;

    MiqpBoundarySolver m_miqp_solver;
    DepthBandBoundarySolver m_band_solver;
    BoundarySolverKind m_active_solver = BoundarySolverKind::Miqp;
    BoundaryProblem m_boundary_problem;
};

} // namespace webgpu_engine

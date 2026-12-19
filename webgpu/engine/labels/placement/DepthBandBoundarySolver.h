#pragma once

#include "BoundarySolver.h"

namespace webgpu_engine {

// Rows by depth band (C4) with hysteresis and a dwell; offsets per row are (10c)+(10d) s.t. (11).
class DepthBandBoundarySolver : public BoundarySolver {
public:
    struct Settings {
        float band_hysteresis = 0.15f; // fraction of a band
        float min_row_s = 1.5f;
        float range_smoothing_s = 1.0f;
        float look_ahead_s = 0.4f;
    };

    const BoundarySolution& solve(const BoundaryProblem& problem) override;
    void reset() override;

    Settings& settings() { return m_settings; }

private:
    bool fits(const std::vector<int>& members, int candidate, float region_width, bool look_ahead) const;

    Settings m_settings;
    BoundarySolution m_solution;
    HeldLayout m_held;

    std::vector<online_temporal::SolverLabel> m_labels;
    std::vector<float> m_band;
    std::vector<float> m_anchor_ahead;
    std::vector<int> m_desired_row;
    std::vector<size_t> m_order;
    std::vector<std::vector<int>> m_rows;

    float m_log_min = 0.0f;
    float m_log_max = 0.0f;
    bool m_has_range = false;
};

} // namespace webgpu_engine

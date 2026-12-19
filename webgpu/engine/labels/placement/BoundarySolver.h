#pragma once

#include <algorithm>

#include <cstdint>
#include <vector>

#include "OnlineTemporalSolver.h"

namespace webgpu_engine {

struct BoundaryLabel {
    online_temporal::SolverLabel solver;
    uint64_t id = 0;
    float distance = 0.0f;
    float seconds_in_row = 0.0f;
    float anchor_velocity_x = 0.0f; // px/s
};

struct BoundaryProblem {
    std::vector<BoundaryLabel> labels;
    int row_count = 0; // rows available
    float region_width = 0.0f;
    online_temporal::Weights weights;
    double max_time_s = 0.0; // 0 = no cap beyond the solver's own
    float dt = 0.0f;

    bool camera_still = false;
    uint64_t input_signature = 0;
};

struct BoundarySolution {
    std::vector<int> rows; // -1 = not placed
    std::vector<float> offsets;
    std::vector<uint8_t> forced; // row a full region left no choice about; empty = not reported
    int row_count = 0; // rows the solver actually used
    bool hit_time_limit = false;
    bool reused_previous = false;
};

// The last layout, kept so that a camera at rest gets the same layout back. Nothing a viewer is
// reading should move while the view does not.
class HeldLayout {
public:
    bool restore(const BoundaryProblem& problem, BoundarySolution& solution) const
    {
        const size_t count = problem.labels.size();

        if (!problem.camera_still || problem.input_signature != m_signature || m_entries.size() != count || count == 0) {
            return false;
        }

        solution.rows.resize(count);
        solution.offsets.resize(count);

        for (size_t k = 0; k < count; ++k) {
            const uint64_t id = problem.labels[k].id;
            const auto it = std::lower_bound(m_entries.begin(), m_entries.end(), id, [](const Entry& entry, uint64_t value) { return entry.id < value; });

            if (it == m_entries.end() || it->id != id) {
                return false;
            }

            solution.rows[k] = it->row;
            solution.offsets[k] = it->offset;
        }

        return true;
    }

    void store(const BoundaryProblem& problem, const BoundarySolution& solution)
    {
        m_entries.clear();

        for (size_t k = 0; k < problem.labels.size(); ++k) {
            m_entries.push_back({ problem.labels[k].id, solution.rows[k], solution.offsets[k] });
        }

        std::sort(m_entries.begin(), m_entries.end(), [](const Entry& a, const Entry& b) { return a.id < b.id; });
        m_signature = problem.input_signature;
    }

    void clear()
    {
        m_entries.clear();
        m_signature = 0;
    }

private:
    struct Entry {
        uint64_t id = 0;
        int row = -1;
        float offset = 0.0f;
    };

    std::vector<Entry> m_entries;
    uint64_t m_signature = 0;
};

class BoundarySolver {
public:
    virtual ~BoundarySolver() = default;

    // The result stays valid until the next call.
    virtual const BoundarySolution& solve(const BoundaryProblem& problem) = 0;

    virtual void reset() { }
};

} // namespace webgpu_engine

#include "DepthBandBoundarySolver.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace webgpu_engine {

const BoundarySolution& DepthBandBoundarySolver::solve(const BoundaryProblem& problem)
{
    const size_t count = problem.labels.size();
    const int row_count = problem.row_count;

    if (m_held.restore(problem, m_solution)) {
        m_solution.forced.assign(count, 0);
        m_solution.reused_previous = true;
        return m_solution;
    }

    m_solution.rows.assign(count, -1);
    m_solution.offsets.assign(count, 0.0f);
    m_solution.forced.assign(count, 0);
    m_solution.row_count = std::max(row_count, 0);
    m_solution.hit_time_limit = false;
    m_solution.reused_previous = false;

    if (count == 0 || row_count <= 0) {
        m_held.clear();
        return m_solution;
    }

    m_labels.clear();
    m_band.resize(count);
    m_anchor_ahead.resize(count);

    const float look_ahead_s = std::max(m_settings.look_ahead_s, 0.0f);
    const bool look_ahead = look_ahead_s > 0.0f;

    float frame_min = std::numeric_limits<float>::max();
    float frame_max = std::numeric_limits<float>::lowest();

    for (size_t i = 0; i < count; ++i) {
        const auto& label = problem.labels[i];
        m_labels.push_back(label.solver);

        const float shift = std::clamp(label.anchor_velocity_x * look_ahead_s, -problem.region_width, problem.region_width);
        m_anchor_ahead[i] = label.solver.anchor_x + shift;

        m_band[i] = std::log(std::max(label.distance, 1.0f));
        frame_min = std::min(frame_min, m_band[i]);
        frame_max = std::max(frame_max, m_band[i]);
    }

    if (!m_has_range) {
        m_log_min = frame_min;
        m_log_max = frame_max;
        m_has_range = true;

    } else {
        const float follow = m_settings.range_smoothing_s > 0.0f ? 1.0f - std::exp(-problem.dt / m_settings.range_smoothing_s) : 1.0f;
        m_log_min += (frame_min - m_log_min) * follow;
        m_log_max += (frame_max - m_log_max) * follow;
    }

    const float span = std::max(m_log_max - m_log_min, 1.0e-3f);
    const float margin = std::max(m_settings.band_hysteresis, 0.0f);

    m_desired_row.resize(count);

    for (size_t i = 0; i < count; ++i) {
        m_band[i] = std::clamp((m_band[i] - m_log_min) / span, 0.0f, 1.0f) * float(row_count);

        const int target = std::min(int(m_band[i]), row_count - 1);
        const int previous = m_labels[i].previous_row;

        if (previous < 0 || previous >= row_count) {
            m_desired_row[i] = target;
            continue;
        }

        const bool within_band = m_band[i] >= float(previous) - margin && m_band[i] <= float(previous + 1) + margin;
        const bool dwelling = problem.labels[i].seconds_in_row < m_settings.min_row_s;

        // (12): at most one row per frame
        m_desired_row[i] = within_band || dwelling ? previous : previous + (target > previous ? 1 : -1);
    }

    m_order.resize(count);
    std::iota(m_order.begin(), m_order.end(), size_t(0));
    std::sort(m_order.begin(), m_order.end(), [&](size_t a, size_t b) {
        if (m_labels[a].prominence != m_labels[b].prominence) {
            return m_labels[a].prominence > m_labels[b].prominence;
        }

        return problem.labels[a].id < problem.labels[b].id;
    });

    m_rows.resize(size_t(row_count));

    for (auto& members : m_rows) {
        members.clear();
    }

    const auto by_anchor = [this](int a, int b) { return m_labels[size_t(a)].anchor_x < m_labels[size_t(b)].anchor_x; };

    for (size_t index : m_order) {
        const int desired = m_desired_row[index];
        const int toward = m_band[index] - float(desired) >= 0.5f ? 1 : -1;

        const auto place_in_nearest_row = [&](bool check_ahead) {
            for (int step = 0; step < 2 * row_count; ++step) {
                const int distance = (step + 1) / 2;
                const int row = desired + (step % 2 == 1 ? toward : -toward) * distance;

                if (row < 0 || row >= row_count) {
                    continue;
                }

                auto& members = m_rows[size_t(row)];

                if (fits(members, int(index), problem.region_width, check_ahead)) {
                    members.insert(std::upper_bound(members.begin(), members.end(), int(index), by_anchor), int(index));
                    m_solution.forced[index] = row != desired ? 1 : 0;
                    return true;
                }
            }

            return false;
        };

        if (!(look_ahead && place_in_nearest_row(true))) {
            place_in_nearest_row(false);
        }
    }

    for (int row = 0; row < row_count; ++row) {
        const auto& members = m_rows[size_t(row)];

        if (members.empty()) {
            continue;
        }

        const auto placement = online_temporal::solve_row_offsets(members, m_labels, problem.region_width, problem.weights);

        if (!placement.feasible) {
            continue;
        }

        for (size_t k = 0; k < members.size(); ++k) {
            m_solution.rows[size_t(members[k])] = row;
            m_solution.offsets[size_t(members[k])] = float(placement.offsets[k]);
        }
    }

    m_held.store(problem, m_solution);

    return m_solution;
}

// (11), 0 <= l_o <= l_w and (9a)/(9b) for the current anchors, and optionally after look_ahead_s.
bool DepthBandBoundarySolver::fits(const std::vector<int>& members, int candidate, float region_width, bool look_ahead) const
{
    const auto sweep = [region_width](double anchor, double width, double gap, double& cursor) {
        const double lower = std::max(anchor - width, 0.0);
        const double upper = std::min(anchor, double(region_width) - width);
        const double x = std::max(lower, cursor);

        if (x > upper + 1.0e-3) {
            return false;
        }

        cursor = x + width + gap;
        return true;
    };

    const auto& inserted = m_labels[size_t(candidate)];
    double cursor_now = std::numeric_limits<double>::lowest();
    double cursor_ahead = cursor_now;
    double previous_ahead = cursor_now;
    bool candidate_done = false;
    size_t k = 0;

    while (k < members.size() || !candidate_done) {
        int index = candidate;

        if (!candidate_done && (k == members.size() || inserted.anchor_x < m_labels[size_t(members[k])].anchor_x)) {
            candidate_done = true;
        } else {
            index = members[k++];
        }

        const auto& label = m_labels[size_t(index)];
        const double width = std::max(double(label.width), 1.0e-3);
        const double gap = std::max(double(label.gap), 0.0);

        if (!sweep(double(label.anchor_x), width, gap, cursor_now)) {
            return false;
        }

        if (look_ahead) {
            const double anchor_ahead = double(m_anchor_ahead[size_t(index)]);

            // Off screen by then, so it constrains nobody. It would fail the sweep in every row.
            if (anchor_ahead < 0.0 || anchor_ahead > double(region_width)) {
                continue;
            }

            // A change of order means two anchors pass each other, which (11) forbids.
            if (anchor_ahead < previous_ahead) {
                return false;
            }

            previous_ahead = anchor_ahead;

            if (!sweep(anchor_ahead, width, gap, cursor_ahead)) {
                return false;
            }
        }
    }

    return true;
}

void DepthBandBoundarySolver::reset()
{
    m_solution = {};
    m_held.clear();
    m_log_min = 0.0f;
    m_log_max = 0.0f;
    m_has_range = false;
}

} // namespace webgpu_engine

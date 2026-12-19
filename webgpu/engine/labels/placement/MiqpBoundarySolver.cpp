#include "MiqpBoundarySolver.h"

#include <algorithm>
#include <cmath>

namespace webgpu_engine {

const BoundarySolution& MiqpBoundarySolver::solve(const BoundaryProblem& problem)
{
    m_solution.reused_previous = false;

    if (problem.labels.empty() || problem.row_count <= 0) {
        m_held.clear();
        m_solution.rows.clear();
        m_solution.offsets.clear();
        m_solution.forced.clear();
        m_solution.row_count = 0;
        m_solution.hit_time_limit = false;
        return m_solution;
    }

    const size_t count = problem.labels.size();

    // R = {r <= |A^F|}
    const int row_count = std::max(1, std::min(int(count) + 1, problem.row_count));
    m_solution.row_count = row_count;

    if (m_held.restore(problem, m_solution)) {
        m_solution.reused_previous = true;
        return m_solution;
    }

    m_labels.clear();
    bool any_previous_row = false;

    for (const auto& label : problem.labels) {
        auto& solver_label = m_labels.emplace_back(label.solver);

        if (solver_label.previous_row >= row_count) {
            solver_label.previous_row = -1;
        }

        any_previous_row |= solver_label.previous_row >= 0;
    }

    // Eq. (24) on a fresh frame, Eq. (25) once a previous layout exists.
    const double n = double(count);
    const double paper_limit = (any_previous_row && m_solved_any) ? std::log(1.0 + 0.005 * n) : std::exp(0.05 * n);
    const double time_limit = problem.max_time_s > 0.0 ? std::min(paper_limit, problem.max_time_s) : paper_limit;

    auto result = online_temporal::solve(m_labels, row_count, problem.region_width, problem.weights, time_limit);

    m_solution.rows = std::move(result.rows);
    m_solution.offsets = std::move(result.offsets);
    m_solution.forced.clear();
    m_solution.hit_time_limit = result.hit_time_limit;
    m_solved_any = true;

    m_held.store(problem, m_solution);

    return m_solution;
}

void MiqpBoundarySolver::reset()
{
    m_solution = {};
    m_labels.clear();
    m_held.clear();
    m_solved_any = false;
}

} // namespace webgpu_engine

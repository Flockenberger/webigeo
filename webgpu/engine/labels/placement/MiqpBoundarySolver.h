#pragma once

#include "BoundarySolver.h"

namespace webgpu_engine {

// Bobak et al. Sec. 5.1 via online_temporal::solve.
class MiqpBoundarySolver : public BoundarySolver {
public:
    const BoundarySolution& solve(const BoundaryProblem& problem) override;
    void reset() override;

private:
    BoundarySolution m_solution;
    std::vector<online_temporal::SolverLabel> m_labels;
    HeldLayout m_held;
    bool m_solved_any = false;
};

} // namespace webgpu_engine

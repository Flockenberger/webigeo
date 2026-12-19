#pragma once
#pragma once

#include <vector>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>

namespace webgpu_engine::online_temporal {

// Weights of the cost function c3 (Eq. 10), of the delta function (Eq. 2) and of the
// visibility optimization extension (Sec. 6.1), with the values recommended by the paper.
struct Weights {
    float w_row = 0.5f;
    float w_dist = 0.8f;
    float w_row_delta = 1.0f;
    float w_offset = 0.1f;
    float w_center = 0.3f;

    float delta_w1 = 0.1f;
    float delta_w2 = 0.8f;
    float delta_w3 = 0.5f;

    bool visibility_optimization = true;
    float reward_visible = 0.9f; // rho_v
    float reward_invisible = 0.1f; // rho_n
};

// One label of L^F as seen by the solver, in the screen space of the current frame.
struct SolverLabel {
    float anchor_x = 0.0f; // a_x(l)
    float width = 0.0f; // l_w

    // Empty space kept to the right of this label by constraint (11). It is deliberately not
    // part of l_w: widening the label would also widen the range the port may sit in, letting a
    // leader point at blank space beside the text instead of at the text itself.
    float gap = 0.0f; // Gap by itself is/was not a part of Bobak solver
    float normalized_distance = 0.0f; // \hat{d}
    float prominence = 0.0f; // l_phi (Eq. 14)

    int previous_row = -1; // l_r^{F-1}, -1 if the label was not placed in F-1
    float previous_offset = 0.0f; // l_o^{F-1}

    bool keep_visible = false; // V(l, n) == 1 (Eq. 17)
    bool keep_invisible = false; // N(l, n) == 1 (Eq. 19)
};

struct SolverResult {
    std::vector<int> rows; // -1 means the label is not placed
    std::vector<float> offsets; // l_o
    bool hit_time_limit = false;
};

struct OffsetObjective {
    double weight = 0.0; // quadratic weight in l_x space
    double target = 0.0; // unconstrained optimum of l_x
    double coefficient_previous = 0.0; // w_offset, or 0 for a label without a previous position
    double coefficient_center = 0.0; // w_center
};

struct PavaBlock {
    double weighted_target_sum = 0.0;
    double weight_sum = 0.0;
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();
    int first = 0;
    int count = 0;
    double value = 0.0;
};

struct RowSolution {
    bool feasible = false;
    double cost = 0.0;
    std::vector<double> offsets;
};

struct Search {
    const std::vector<SolverLabel>* labels = nullptr;
    const Weights* weights = nullptr;
    int row_count = 1;
    float region_width = 0.0f;

    std::vector<int> order;
    std::vector<std::vector<int>> candidate_rows;
    std::vector<std::vector<double>> candidate_cost;
    std::vector<double> unplaced_cost;
    std::vector<double> offset_bound;
    std::vector<double> suffix_bound;

    std::vector<std::vector<int>> row_members;
    std::vector<double> row_cost;
    std::vector<int> assignment;
    double decided_terms = 0.0;
    double row_cost_total = 0.0;

    std::vector<int> best_assignment;
    double best_cost = std::numeric_limits<double>::infinity();

    std::chrono::steady_clock::time_point deadline;
    uint64_t nodes = 0;
    bool timed_out = false;
};

// Solves the single stage position assignment of Sec. 5.1: a MIQP minimizing c3 over the
// row indicator variables I^r_l and the continuous offsets l_o.
SolverResult solve(const std::vector<SolverLabel>& labels, int row_count, float region_width, const Weights& weights, double time_limit_seconds);

// (10c)+(10d) subject to (11) for a single row. Offsets come back in the order of `members`.
RowSolution solve_row_offsets(const std::vector<int>& members, const std::vector<SolverLabel>& labels, float region_width, const Weights& weights);

// c3 (Eq. 10) of a complete assignment; infinity if it violates (9a)/(9b), (11) or 0 <= l_o <= l_w.
double evaluate(const std::vector<SolverLabel>& labels, int row_count, float region_width, const Weights& weights, const std::vector<int>& rows,
    const std::vector<float>& offsets);

} // namespace webgpu_engine::online_temporal

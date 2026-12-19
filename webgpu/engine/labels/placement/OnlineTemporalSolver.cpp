#include "OnlineTemporalSolver.h"

namespace webgpu_engine::online_temporal {

namespace {
 
    // Cost charged for leaving a label out when the visibility optimization extension is
    // disabled. Constraint (13) demands sum_r I^r_l = 1 in that case, but an instance can be
    // infeasible (too many labels whose anchors are closer together than their widths allow),
    // and a renderer cannot fail a frame - so dropping stays possible but never competitive.
    constexpr double forced_placement_penalty = 1.0e6;

    // Eq. (2). Relates the normalized camera distance of a label to the normalized index of
    // the row it occupies, which is what pulls closer anchors into lower rows (criterion C4).
    inline double delta(double d_hat, double r_hat, const Weights& w)
    {
        const double denominator = (d_hat + w.delta_w2) * (d_hat + w.delta_w2);
        return std::abs(r_hat - w.delta_w1 * d_hat) + std::abs(w.delta_w2 * r_hat - d_hat) + w.delta_w3 * std::abs(r_hat - d_hat) / denominator;
    }

    inline double normalized_row(int row, int row_count) { return row_count > 1 ? double(row) / double(row_count - 1) : 0.0; }

    // Terms (10a), (10b) and the visible part e1 (Eq. 16) for placing `label` in `row`.
    inline double row_term(const SolverLabel& label, int row, int row_count, const Weights& w)
    {
        const double r_hat = normalized_row(row, row_count);
        double cost = w.w_row * r_hat + w.w_dist * delta(label.normalized_distance, r_hat, w);

        // (10b) has no meaning for a label that had no position in F-1.
        if (label.previous_row >= 0) {
            const double d = double(row - label.previous_row);
            cost += w.w_row_delta * d * d;
        }

        if (w.visibility_optimization) {
            cost -= w.reward_visible * (double(label.prominence) + (label.keep_visible ? 1.0 : 0.0));
        }

        return cost;
    }

    // e2 (Eq. 18) for leaving `label` out of the layout.
    inline double unplaced_term(const SolverLabel& label, const Weights& w)
    {
        if (!w.visibility_optimization) {
            return forced_placement_penalty;
        }

        return -w.reward_invisible * ((1.0 - double(label.prominence)) + (label.keep_invisible ? 1.0 : 0.0));
    }

    inline OffsetObjective offset_objective(const SolverLabel& label, const Weights& w)
    {
        const double width = std::max(double(label.width), 1.0e-3);

        // (10c) only applies once the label has a previous horizontal position to stay near.
        const double a = label.previous_row >= 0 ? double(w.w_offset) : 0.0;
        const double b = double(w.w_center);

        OffsetObjective objective;
        objective.coefficient_previous = a;
        objective.coefficient_center = b;
        objective.weight = (a + b) / (width * width);

        const double target_offset = (a * double(label.previous_offset) + b * width * 0.5) / (a + b);
        objective.target = double(label.anchor_x) - target_offset;

        return objective;
    }

    inline double offset_cost(const SolverLabel& label, double offset, const Weights& w)
    {
        const double width = std::max(double(label.width), 1.0e-3);
        const auto objective = offset_objective(label, w);

        const double horizontal_change = (offset - double(label.previous_offset)) / width;
        const double from_center = (offset - width * 0.5) / width;

        return objective.coefficient_previous * horizontal_change * horizontal_change + objective.coefficient_center * from_center * from_center;
    }

    // Cheapest (10c)+(10d) a label can ever reach, ignoring its neighbours. Valid lower bound
    // because constraint (11) can only push the offset away from this optimum.
    inline double offset_lower_bound(const SolverLabel& label, const Weights& w)
    {
        const double width = std::max(double(label.width), 1.0e-3);
        const auto objective = offset_objective(label, w);
        const double unconstrained_offset = double(label.anchor_x) - objective.target;

        return offset_cost(label, std::clamp(unconstrained_offset, 0.0, width), w);
    }

    inline bool resolve_block(PavaBlock& block)
    {
        if (block.lower > block.upper) {
            return false;
        }

        const double unconstrained = block.weight_sum > 0.0 ? block.weighted_target_sum / block.weight_sum : block.lower;

        block.value = std::clamp(unconstrained, block.lower, block.upper);
        return true;
    }

    // Minimizes sum_i weight_i (u_i - target_i)^2 subject to u_i <= u_{i+1} and
    // lower_i <= u_i <= upper_i.
    // Pool adjacent violators generalizes to any separable convex
    // objective as long as every pooled block is minimized over the intersection of its
    // members' domains, so intersecting the boxes per block keeps this exact rather than
    // approximate. Returns false when a block's box intersection is empty, i.e. the row cannot
    // hold these labels at all.
    inline bool solve_isotonic(const std::vector<double>& target,
        const std::vector<double>& weight,
        const std::vector<double>& lower,
        const std::vector<double>& upper,
        std::vector<double>& out)
    {
        std::vector<PavaBlock> stack;
        stack.reserve(target.size());

        for (size_t i = 0; i < target.size(); ++i) {

            PavaBlock block;
            block.weighted_target_sum = weight[i] * target[i];
            block.weight_sum = weight[i];
            block.lower = lower[i];
            block.upper = upper[i];
            block.first = int(i);
            block.count = 1;

            if (!resolve_block(block)) {
                return false;
            }

            while (!stack.empty() && stack.back().value > block.value) {

                const PavaBlock& previous = stack.back();
                block.weighted_target_sum += previous.weighted_target_sum;
                block.weight_sum += previous.weight_sum;
                block.lower = std::max(block.lower, previous.lower);
                block.upper = std::min(block.upper, previous.upper);
                block.first = previous.first;
                block.count += previous.count;
                stack.pop_back();

                if (!resolve_block(block)) {
                    return false;
                }
            }
            stack.push_back(block);
        }

        out.assign(target.size(), 0.0);

        for (const auto& block : stack) {

            for (int k = 0; k < block.count; ++k) {

                out[block.first + k] = block.value;
            }
        }
        return true;
    }

    // Optimal within-row placement: minimizes (10c)+(10d) for the row's labels subject to the
    // non-overlap constraint (11), the port constraint 0 <= l_o <= l_w and the drawing region
    // bounds. `members` must be ordered by anchor x, which is the order constraint (11) assumes.
    inline RowSolution solve_row(const std::vector<int>& members, const std::vector<SolverLabel>& labels, float region_width, const Weights& w)
    {
        RowSolution solution;

        if (members.empty()) {
            solution.feasible = true;
            return solution;
        }

        const size_t count = members.size();
        std::vector<double> target(count), weight(count), lower(count), upper(count);

        // Constraint (11) reads l_x(i) + l_w(i) <= l_x(j) for consecutive labels. Subtracting the
        // prefix of widths turns that chain into a plain constraint u_i <= u_{i+1}.
        double width_prefix = 0.0;
        for (size_t k = 0; k < count; ++k) {
            const SolverLabel& label = labels[members[k]];
            const double width = std::max(double(label.width), 1.0e-3);
            const auto objective = offset_objective(label, w);

            // 0 <= l_o <= l_w keeps the vertical leader inside the label,
            // and the drawing region bounds are Eq. (9a)/(9b).
            const double box_lower = std::max(double(label.anchor_x) - width, 0.0);
            const double box_upper = std::min(double(label.anchor_x), double(region_width) - width);

            if (box_lower > box_upper) {
                return solution;
            }

            target[k] = objective.target - width_prefix;
            weight[k] = objective.weight;
            lower[k] = box_lower - width_prefix;
            upper[k] = box_upper - width_prefix;

            // The gap enters only through the chain, so neighbours are pushed apart while the
            // port stays constrained to the label itself.
            width_prefix += width + std::max(double(label.gap), 0.0);
        }

        std::vector<double> positions;

        if (!solve_isotonic(target, weight, lower, upper, positions)) {
            return solution;
        }

        solution.offsets.resize(count);
        width_prefix = 0.0;

        for (size_t k = 0; k < count; ++k) {

            const SolverLabel& label = labels[members[k]];
            const double width = std::max(double(label.width), 1.0e-3);
            const double label_x = positions[k] + width_prefix;
            const double offset = double(label.anchor_x) - label_x;
            solution.offsets[k] = offset;
            solution.cost += offset_cost(label, offset, w);

            // Must advance exactly as the constraint pass above did, gap included, or the
            // positions read back do not correspond to the solution that was solved for.
            width_prefix += width + std::max(double(label.gap), 0.0);
        }

        solution.feasible = true;
        return solution;
    }

    inline void insert_sorted(std::vector<int>& members, int label_index, const std::vector<SolverLabel>& labels)
    {
        const auto position
            = std::upper_bound(members.begin(), members.end(), label_index, [&labels](int a, int b) { return labels[a].anchor_x < labels[b].anchor_x; });

        members.insert(position, label_index);
    }

    inline void branch(Search& search, size_t depth)
    {
        // Custom change for my hybrid solution is to also force a hard upper bound on time
        // playes a big role and (at least visually - needs to be tested/verified properly!)
        // having this early return does not drastically change visual cleaness
        {
            if (search.timed_out) {
                return;
            }

            if ((++search.nodes & 0xff) == 0 && std::chrono::steady_clock::now() >= search.deadline) {
                search.timed_out = true;
                return;
            }
        }

        if (depth == search.order.size()) {
            
            const double cost = search.decided_terms + search.row_cost_total;
            
            if (cost < search.best_cost) {
                search.best_cost = cost;
                search.best_assignment = search.assignment;
            }

            return;
        }

        const int index = search.order[depth];
        const auto& labels = *search.labels;

        for (size_t c = 0; c < search.candidate_rows[index].size(); ++c) {
           
            const int row = search.candidate_rows[index][c];

            // A row's optimum can only get worse as labels are added to it, so evaluating the
            // partially filled row already yields a valid lower bound.
            const double previous_row_cost = search.row_cost[row];
            insert_sorted(search.row_members[row], index, labels);

            const RowSolution solution = solve_row(search.row_members[row], labels, search.region_width, *search.weights);

            if (solution.feasible) {

                search.row_cost[row] = solution.cost;
                search.row_cost_total += solution.cost - previous_row_cost;
                search.decided_terms += search.candidate_cost[index][c];
                search.assignment[index] = row;

                const double bound = search.decided_terms + search.row_cost_total + search.suffix_bound[depth + 1];

                if (bound < search.best_cost) {
                    branch(search, depth + 1);
                }

                search.assignment[index] = -1;
                search.decided_terms -= search.candidate_cost[index][c];
                search.row_cost_total -= solution.cost - previous_row_cost;
                search.row_cost[row] = previous_row_cost;
            }

            search.row_members[row].erase(std::find(search.row_members[row].begin(), search.row_members[row].end(), index));

            if (search.timed_out) {
                return;
            }
        }

        search.decided_terms += search.unplaced_cost[index];
        search.assignment[index] = -1;

        if (search.decided_terms + search.row_cost_total + search.suffix_bound[depth + 1] < search.best_cost) {
            branch(search, depth + 1);
        }

        search.decided_terms -= search.unplaced_cost[index];
    }

} // namespace

SolverResult solve(const std::vector<SolverLabel>& labels, int row_count, float region_width, const Weights& weights, double time_limit_seconds)
{
    SolverResult result = {};
    result.rows.assign(labels.size(), -1);
    result.offsets.assign(labels.size(), 0.0f);

    if (labels.empty() || row_count <= 0) {
        return result;
    }

    Search search;
    search.labels = &labels;
    search.weights = &weights;
    search.row_count = row_count;
    search.region_width = region_width;
    search.row_members.resize(row_count);
    search.row_cost.assign(row_count, 0.0);
    search.assignment.assign(labels.size(), -1);
    search.candidate_rows.resize(labels.size());
    search.candidate_cost.resize(labels.size());
    search.unplaced_cost.resize(labels.size());
    search.offset_bound.resize(labels.size());

    for (size_t i = 0; i < labels.size(); ++i) {
        const SolverLabel& label = labels[i];

        // Constraint (12): a label that was placed in F-1 may move by at most one row. A label
        // that was not placed has no previous row to stay near, so it may enter anywhere.
        if (label.previous_row >= 0) {

            for (int row = label.previous_row - 1; row <= label.previous_row + 1; ++row) {

                if (row >= 0 && row < row_count) {
                    search.candidate_rows[i].push_back(row);
                }
            }

        } else {

            search.candidate_rows[i].resize(row_count);
            std::iota(search.candidate_rows[i].begin(), search.candidate_rows[i].end(), 0);
        }

        search.offset_bound[i] = offset_lower_bound(label, weights);
        search.unplaced_cost[i] = unplaced_term(label, weights);

        auto& costs = search.candidate_cost[i];
        costs.resize(search.candidate_rows[i].size());

        for (size_t c = 0; c < costs.size(); ++c) {
            costs[c] = row_term(label, search.candidate_rows[i][c], row_count, weights);
        }

        // Sorting by cost so we get the cheaper labels first
        std::vector<size_t> permutation(costs.size());
        std::iota(permutation.begin(), permutation.end(), size_t(0));
        std::sort(permutation.begin(), permutation.end(), [&costs](size_t a, size_t b) { return costs[a] < costs[b]; });

        std::vector<int> sorted_rows(costs.size());
        std::vector<double> sorted_costs(costs.size());

        for (size_t c = 0; c < permutation.size(); ++c) {
            sorted_rows[c] = search.candidate_rows[i][permutation[c]];
            sorted_costs[c] = costs[permutation[c]];
        }

        search.candidate_rows[i] = std::move(sorted_rows);
        search.candidate_cost[i] = std::move(sorted_costs);
    }

    // Similarly to cost, we also wan tot sort by prominence first since those are the more/most interesting ones for us
    search.order.resize(labels.size());
    std::iota(search.order.begin(), search.order.end(), 0);
    std::sort(search.order.begin(), search.order.end(), [&labels](int a, int b) { return labels[a].prominence > labels[b].prominence; });

    search.suffix_bound.assign(labels.size() + 1, 0.0);
    for (size_t depth = labels.size(); depth-- > 0;) {

        const int index = search.order[depth];
        double best_option = search.unplaced_cost[index];

        if (!search.candidate_cost[index].empty()) {
            best_option = std::min(best_option, search.candidate_cost[index].front() + search.offset_bound[index]);
        }

        search.suffix_bound[depth] = search.suffix_bound[depth + 1] + best_option;
    }

    search.deadline = std::chrono::steady_clock::now()
        + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(std::max(time_limit_seconds, 0.0)));

    branch(search, 0);

    result.hit_time_limit = search.timed_out;

    if (search.best_assignment.empty()) {
        return result;
    }

    result.rows = search.best_assignment;

    std::vector<std::vector<int>> members(row_count);
    for (size_t i = 0; i < result.rows.size(); ++i) {

        if (result.rows[i] >= 0) {
            insert_sorted(members[result.rows[i]], int(i), labels);
        }
    }

    for (int row = 0; row < row_count; ++row) {

        const RowSolution solution = solve_row(members[row], labels, region_width, weights);

        for (size_t k = 0; k < members[row].size(); ++k) {
            result.offsets[members[row][k]] = float(solution.offsets[k]);
        }
    }

    return result;
}

RowSolution solve_row_offsets(const std::vector<int>& members, const std::vector<SolverLabel>& labels, float region_width, const Weights& weights)
{
    std::vector<size_t> order(members.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return labels[size_t(members[a])].anchor_x < labels[size_t(members[b])].anchor_x; });

    std::vector<int> sorted(members.size());

    for (size_t k = 0; k < order.size(); ++k) {
        sorted[k] = members[order[k]];
    }

    const RowSolution sorted_solution = solve_row(sorted, labels, region_width, weights);

    RowSolution solution;
    solution.feasible = sorted_solution.feasible;
    solution.cost = sorted_solution.cost;

    if (!sorted_solution.feasible) {
        return solution;
    }

    solution.offsets.resize(members.size());

    for (size_t k = 0; k < order.size(); ++k) {
        solution.offsets[order[k]] = sorted_solution.offsets[k];
    }

    return solution;
}

double evaluate(const std::vector<SolverLabel>& labels, int row_count, float region_width, const Weights& weights, const std::vector<int>& rows,
    const std::vector<float>& offsets)
{
    constexpr double infeasible = std::numeric_limits<double>::infinity();
    constexpr double tolerance = 1.0e-2;

    if (rows.size() != labels.size() || offsets.size() != labels.size() || row_count <= 0) {
        return infeasible;
    }

    double cost = 0.0;
    std::vector<std::vector<int>> members(static_cast<size_t>(row_count));

    for (size_t i = 0; i < labels.size(); ++i) {
        const SolverLabel& label = labels[i];

        if (rows[i] < 0) {
            cost += unplaced_term(label, weights);
            continue;
        }

        if (rows[i] >= row_count) {
            return infeasible;
        }

        const double width = std::max(double(label.width), 1.0e-3);
        const double offset = double(offsets[i]);
        const double left = double(label.anchor_x) - offset;

        if (offset < -tolerance || offset > width + tolerance || left < -tolerance || left + width > double(region_width) + tolerance) {
            return infeasible;
        }

        cost += row_term(label, rows[i], row_count, weights) + offset_cost(label, offset, weights);
        insert_sorted(members[size_t(rows[i])], int(i), labels);
    }

    for (const auto& row : members) {
        for (size_t k = 1; k < row.size(); ++k) {
            const SolverLabel& left = labels[size_t(row[k - 1])];
            const SolverLabel& right = labels[size_t(row[k])];

            const double left_end = double(left.anchor_x) - double(offsets[size_t(row[k - 1])]) + std::max(double(left.width), 1.0e-3) + std::max(double(left.gap), 0.0);
            const double right_start = double(right.anchor_x) - double(offsets[size_t(row[k])]);

            if (left_end > right_start + tolerance) {
                return infeasible;
            }
        }
    }

    return cost;
}

} // namespace webgpu_engine::online_temporal

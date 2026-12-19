#include "BenchmarkMetrics.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace webgpu_engine {

namespace {

    constexpr uint64_t fnv_offset = 1469598103934665603ull;
    constexpr uint64_t fnv_prime = 1099511628211ull;

    uint64_t fnv_mix(uint64_t hash, uint64_t value)
    {
        for (int i = 0; i < 8; ++i) {
            hash ^= (value >> (i * 8)) & 0xffu;
            hash *= fnv_prime;
        }

        return hash;
    }

    std::string hex(uint64_t value)
    {
        std::ostringstream out;
        out << std::hex << std::setw(16) << std::setfill('0') << value;
        return out.str();
    }

    std::string number(double value)
    {
        std::ostringstream out;
        out << std::setprecision(6) << value;
        return out.str();
    }

    // Combined by xor, since the strategies iterate unordered maps.
    uint64_t label_hash(const TrackedLabel& label)
    {
        uint64_t hash = fnv_mix(fnv_offset, label.id);
        hash = fnv_mix(hash, uint64_t(std::llround(double(label.origin.x) * 8.0)));
        hash = fnv_mix(hash, uint64_t(std::llround(double(label.origin.y) * 8.0)));
        return fnv_mix(hash, label.boundary ? 1u : 0u);
    }

} // namespace

LayoutMetrics measure_layout(const std::vector<TrackedLabel>& labels, float min_alpha)
{
    LayoutMetrics metrics;
    std::vector<const TrackedLabel*> drawn;
    drawn.reserve(labels.size());

    for (const auto& label : labels) {
        metrics.hash ^= label_hash(label);

        if (label.alpha >= min_alpha) {
            drawn.push_back(&label);
        }
    }

    metrics.drawn = int(drawn.size());

    double total_area = 0.0;
    double overlap_area = 0.0;
    double leader_sum = 0.0;
    int leaders = 0;

    for (size_t i = 0; i < drawn.size(); ++i) {
        const auto& a = *drawn[i];
        total_area += double(a.size.x) * double(a.size.y);

        for (size_t j = i + 1; j < drawn.size(); ++j) {
            const auto& b = *drawn[j];
            const float width = std::min(a.origin.x + a.size.x, b.origin.x + b.size.x) - std::max(a.origin.x, b.origin.x);
            const float height = std::min(a.origin.y + a.size.y, b.origin.y + b.size.y) - std::max(a.origin.y, b.origin.y);

            if (width > 0.0f && height > 0.0f) {
                ++metrics.overlap_pairs;
                overlap_area += double(width) * double(height);
            }
        }

        if (!a.boundary) {
            continue;
        }

        const float leader_top = a.origin.y + a.size.y;
        const float leader_length = std::max(a.anchor.y - leader_top, 0.0f);

        leader_sum += double(leader_length);
        metrics.max_leader_px = std::max(metrics.max_leader_px, leader_length);
        ++leaders;

        for (size_t j = 0; j < drawn.size(); ++j) {
            const auto& other = *drawn[j];

            if (j == i || a.anchor.x <= other.origin.x || a.anchor.x >= other.origin.x + other.size.x) {
                continue;
            }

            if (other.origin.y < a.anchor.y && other.origin.y + other.size.y > leader_top) {
                ++metrics.leader_crossings;
            }
        }
    }

    metrics.overlap_fraction = total_area > 0.0 ? float(overlap_area / total_area) : 0.0f;
    metrics.mean_leader_px = leaders > 0 ? float(leader_sum / double(leaders)) : 0.0f;

    return metrics;
}

std::string frame_csv_header()
{
    return "step,time_s,camera_still,still_frames,input_labels,input_hash,"
           "candidates,placed,in_place,boundary,"
           "frontier_ms,place_ms,solve_ms,upload_ms,solver_hit_time_limit,"
           "tracked,mean_residual_px,max_residual_px,jumps,appeared,disappeared,mode_switches,row_changes,forced_row_changes,"
           "occluded,occluded_in_place,occluded_displaced,occluded_dropped,rows,region_available,region_floor,horizon_y,"
           "drawn,overlap_pairs,overlap_fraction,leader_crossings,mean_leader_px,max_leader_px,layout_hash";
}

std::string frame_csv_line(const FrameRow& row)
{
    std::ostringstream out;
    out << std::setprecision(6);

    out << row.step << ',' << row.time_s << ',' << int(row.camera_still) << ',' << row.still_frames << ',' << row.input_labels << ','
        << hex(row.input_hash) << ',';
    out << row.candidates << ',' << row.placed << ',' << row.in_place << ',' << row.boundary << ',';
    out << row.frontier_ms << ',' << row.place_ms << ',' << row.solve_ms << ',' << row.upload_ms << ',' << int(row.solver_hit_time_limit) << ',';
    out << row.tracked << ',' << row.mean_residual_px << ',' << row.max_residual_px << ',' << row.jumps << ',' << row.appeared << ','
        << row.disappeared << ',' << row.mode_switches << ',' << row.row_changes << ',' << row.forced_row_changes << ',';
    out << row.occluded << ',' << row.occluded_in_place << ',' << row.occluded_displaced << ',' << row.occluded_dropped << ',' << row.rows << ',' << int(row.region_available) << ',' << row.region_floor << ',' << row.horizon_y << ',';
    out << row.layout.drawn << ',' << row.layout.overlap_pairs << ',' << row.layout.overlap_fraction << ',' << row.layout.leader_crossings << ','
        << row.layout.mean_leader_px << ',' << row.layout.max_leader_px << ',' << hex(row.layout.hash);

    return out.str();
}

Distribution distribution(std::vector<float> values)
{
    Distribution result;

    if (values.empty()) {
        return result;
    }

    std::sort(values.begin(), values.end());

    double sum = 0.0;

    for (float value : values) {
        sum += double(value);
    }

    // Nearest rank, so a reported percentile is always a value that was really measured.
    const auto percentile = [&values](double p) {
        const size_t rank = size_t(std::ceil(p * double(values.size())));
        return double(values[std::clamp<size_t>(rank, 1, values.size()) - 1]);
    };

    result.mean = sum / double(values.size());
    result.p50 = percentile(0.50);
    result.p95 = percentile(0.95);
    result.p99 = percentile(0.99);
    result.max = double(values.back());

    return result;
}

SummaryFields summarize_run(const std::vector<FrameRow>& rows, const std::vector<float>& gpu_ms)
{
    std::vector<float> place, solve, frontier, upload, total, residual, still_residual, overlap, leader, leader_max;
    std::vector<float> candidates, placed, in_place, boundary, overlap_pairs, crossings, occluded, occluded_in_place, occluded_displaced, occluded_dropped;

    long long jumps = 0, mode_switches = 0, row_changes = 0, forced = 0, appeared = 0, disappeared = 0, still_churn = 0;
    long long sum_candidates = 0, sum_placed = 0;
    int time_limited = 0, frames_moving = 0, frames_still = 0;
    float max_residual = 0.0f, max_still_residual = 0.0f;
    uint64_t input_hash = fnv_offset;
    uint64_t layout_hash = fnv_offset;

    // These count every frame, the pre-roll included: a stall on a frame with nothing to reuse is
    // a real cost of the method, whatever is excluded from the averages below.
    float worst_frame_ms = 0.0f;
    int frames_over_16_7ms = 0;
    int frames_over_33_3ms = 0;

    for (const auto& row : rows) {
        input_hash = fnv_mix(input_hash, row.input_hash);
        layout_hash = fnv_mix(layout_hash, row.layout.hash);

        const float frame_ms = row.frontier_ms + row.place_ms + row.upload_ms;
        worst_frame_ms = std::max(worst_frame_ms, frame_ms);
        frames_over_16_7ms += frame_ms > 16.7f ? 1 : 0;
        frames_over_33_3ms += frame_ms > 33.3f ? 1 : 0;

        if (row.time_s < 0.0) {
            continue;
        }

        candidates.push_back(float(row.candidates));
        placed.push_back(float(row.placed));
        in_place.push_back(float(row.in_place));
        boundary.push_back(float(row.boundary));
        overlap.push_back(row.layout.overlap_fraction);
        overlap_pairs.push_back(float(row.layout.overlap_pairs));
        crossings.push_back(float(row.layout.leader_crossings));
        leader.push_back(row.layout.mean_leader_px);
        leader_max.push_back(row.layout.max_leader_px);
        occluded.push_back(float(row.occluded));
        occluded_in_place.push_back(float(row.occluded_in_place));
        occluded_displaced.push_back(float(row.occluded_displaced));
        occluded_dropped.push_back(float(row.occluded_dropped));

        sum_candidates += row.candidates;
        sum_placed += row.placed;

        if (row.camera_still) {
            ++frames_still;
            still_residual.push_back(row.mean_residual_px);
            max_still_residual = std::max(max_still_residual, row.max_residual_px);
            still_churn += row.jumps + row.mode_switches + row.row_changes + row.appeared + row.disappeared;
            continue;
        }

        // Timings only count here: a still frame reuses the last solve, which says nothing about
        // what placement costs and would flatter exactly the most expensive solver.
        ++frames_moving;
        place.push_back(row.place_ms);
        solve.push_back(row.solve_ms);
        frontier.push_back(row.frontier_ms);
        upload.push_back(row.upload_ms);
        total.push_back(row.frontier_ms + row.place_ms + row.upload_ms);
        time_limited += row.solver_hit_time_limit ? 1 : 0;
        residual.push_back(row.mean_residual_px);
        max_residual = std::max(max_residual, row.max_residual_px);
        jumps += row.jumps;
        mode_switches += row.mode_switches;
        row_changes += row.row_changes;
        forced += row.forced_row_changes;
        appeared += row.appeared;
        disappeared += row.disappeared;
    }

    const auto per_1k = [frames_moving](long long count) { return frames_moving > 0 ? 1000.0 * double(count) / double(frames_moving) : 0.0; };

    const auto place_d = distribution(place);
    const auto solve_d = distribution(solve);
    const auto total_d = distribution(total);
    const auto gpu_d = distribution(gpu_ms);
    const auto residual_d = distribution(residual);
    const auto overlap_d = distribution(overlap);

    return {
        { "frames_moving", number(frames_moving) },
        { "frames_still", number(frames_still) },
        { "first_frame_ms", number(rows.empty() ? 0.0 : double(rows.front().frontier_ms + rows.front().place_ms + rows.front().upload_ms)) },
        { "first_solve_ms", number(rows.empty() ? 0.0 : double(rows.front().solve_ms)) },
        { "worst_frame_ms", number(worst_frame_ms) },
        { "frames_over_16_7ms", number(frames_over_16_7ms) },
        { "frames_over_33_3ms", number(frames_over_33_3ms) },
        { "place_ms_mean", number(place_d.mean) },
        { "place_ms_p50", number(place_d.p50) },
        { "place_ms_p95", number(place_d.p95) },
        { "place_ms_p99", number(place_d.p99) },
        { "place_ms_max", number(place_d.max) },
        { "solve_ms_mean", number(solve_d.mean) },
        { "solve_ms_p95", number(solve_d.p95) },
        { "solve_ms_max", number(solve_d.max) },
        { "frontier_ms_mean", number(distribution(frontier).mean) },
        { "upload_ms_mean", number(distribution(upload).mean) },
        { "cpu_total_ms_mean", number(total_d.mean) },
        { "cpu_total_ms_p95", number(total_d.p95) },
        { "cpu_total_ms_max", number(total_d.max) },
        { "gpu_ms_mean", number(gpu_d.mean) },
        { "gpu_ms_p95", number(gpu_d.p95) },
        { "gpu_ms_max", number(gpu_d.max) },
        { "time_limit_rate", number(place.empty() ? 0.0 : double(time_limited) / double(place.size())) },
        { "candidates_mean", number(distribution(candidates).mean) },
        { "placed_mean", number(distribution(placed).mean) },
        { "in_place_mean", number(distribution(in_place).mean) },
        { "boundary_mean", number(distribution(boundary).mean) },
        { "yield", number(sum_candidates > 0 ? double(sum_placed) / double(sum_candidates) : 0.0) },
        { "residual_px_mean", number(residual_d.mean) },
        { "residual_px_p95", number(residual_d.p95) },
        { "residual_px_max", number(max_residual) },
        { "still_residual_px_mean", number(distribution(still_residual).mean) },
        { "still_residual_px_max", number(max_still_residual) },
        { "still_churn_events", number(double(still_churn)) },
        { "jumps_per_1k", number(per_1k(jumps)) },
        { "mode_switches_per_1k", number(per_1k(mode_switches)) },
        { "row_changes_per_1k", number(per_1k(row_changes)) },
        { "forced_row_changes_per_1k", number(per_1k(forced)) },
        { "appeared_per_1k", number(per_1k(appeared)) },
        { "disappeared_per_1k", number(per_1k(disappeared)) },
        { "overlap_pairs_mean", number(distribution(overlap_pairs).mean) },
        { "overlap_fraction_mean", number(overlap_d.mean) },
        { "overlap_fraction_max", number(overlap_d.max) },
        { "leader_crossings_mean", number(distribution(crossings).mean) },
        { "leader_px_mean", number(distribution(leader).mean) },
        { "leader_px_max", number(distribution(leader_max).max) },
        { "occluded_mean", number(distribution(occluded).mean) },
        { "occluded_in_place_mean", number(distribution(occluded_in_place).mean) },
        { "occluded_displaced_mean", number(distribution(occluded_displaced).mean) },
        { "occluded_dropped_mean", number(distribution(occluded_dropped).mean) },
        { "input_hash", hex(input_hash) },
        { "layout_hash", hex(layout_hash) },
    };
}

} // namespace webgpu_engine

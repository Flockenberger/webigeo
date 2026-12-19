#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "webgpu/engine/labels/placement/PlacementStats.h"

namespace webgpu_engine {

struct LayoutMetrics {
    int drawn = 0;
    int overlap_pairs = 0;
    float overlap_fraction = 0.0f; // overlapped area / total label area
    int leader_crossings = 0; // leaders passing through another label's box
    float mean_leader_px = 0.0f;
    float max_leader_px = 0.0f;
    uint64_t hash = 0;
};

LayoutMetrics measure_layout(const std::vector<TrackedLabel>& labels, float min_alpha = 0.5f);

struct FrameRow {
    int step = 0;
    double time_s = 0.0; // negative during the pre-roll

    bool camera_still = false;
    int still_frames = 0;

    int input_labels = 0;
    uint64_t input_hash = 0;

    int candidates = 0;
    int placed = 0;
    int in_place = 0;
    int boundary = 0;

    float frontier_ms = 0.0f;
    float place_ms = 0.0f;
    float solve_ms = 0.0f;
    float upload_ms = 0.0f;
    bool solver_hit_time_limit = false;

    int tracked = 0;
    float mean_residual_px = 0.0f;
    float max_residual_px = 0.0f;
    int jumps = 0;
    int appeared = 0;
    int disappeared = 0;
    int mode_switches = 0;
    int row_changes = 0;
    int forced_row_changes = 0;

    int occluded = 0;
    int occluded_in_place = 0;
    int occluded_displaced = 0;
    int occluded_dropped = 0;
    int rows = 0;
    bool region_available = false;
    float region_floor = 0.0f;
    float horizon_y = 0.0f;

    LayoutMetrics layout;
};

std::string frame_csv_header();
std::string frame_csv_line(const FrameRow& row);

struct Distribution {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double max = 0.0;
};

Distribution distribution(std::vector<float> values);

// Named so that the header and a line of the summary cannot drift apart.
using SummaryFields = std::vector<std::pair<std::string, std::string>>;

SummaryFields summarize_run(const std::vector<FrameRow>& rows, const std::vector<float>& gpu_ms);

} // namespace webgpu_engine

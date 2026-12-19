#pragma once

#include <QElapsedTimer>
#include <QTimer>

#include <array>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <nucleus/camera/Definition.h>

#include "BenchmarkMetrics.h"
#include "BenchmarkPath.h"
#include "webgpu/engine/labels/LabelRenderer.h"

namespace nucleus::camera {
class Controller;
}

namespace nucleus::tile {
class Scheduler;
}

namespace webgpu_engine {

class Context;

struct BenchmarkConfig {
    std::string name;
    std::string group;
    PlacementAlgorithm algorithm = PlacementAlgorithm::HYBRID_CUSTOM;
    bool all_categories = false;
    std::function<void(LabelRenderer&)> configure; // on top of the compiled defaults
};

std::vector<BenchmarkConfig> default_benchmark_configs();

// Every path against every configuration. A request runs its batches one after the other.
struct BenchmarkBatch {
    std::string name;
    std::vector<BenchmarkPath> paths;
    std::vector<BenchmarkConfig> configs;
    int repetitions = 1;
    bool screenshots = false;

    int run_count() const { return int(paths.size() * configs.size()) * repetitions; }
};

// The batches behind the evaluation, see LABEL_PLACEMENT.md section 5.11.
std::vector<BenchmarkBatch> evaluation_plan(const std::vector<BenchmarkPath>& paths, const std::vector<BenchmarkConfig>& configs);

// Replays camera paths through the placement strategies and writes what they did to csv files, one
// per path, configuration and repetition. LABEL_PLACEMENT.md section 5.11 explains why it steps the
// way it does: every run sees the same cameras, the same labels and the same time step.
class LabelBenchmark {
public:
    struct Environment {
        Context* context = nullptr;
        LabelRenderer* renderer = nullptr;
        nucleus::camera::Controller* camera = nullptr;
        nucleus::tile::Scheduler* label_scheduler = nullptr;
        std::vector<nucleus::tile::Scheduler*> terrain_schedulers;
    };

    struct Request {
        std::vector<BenchmarkBatch> batches;
        float dt = 1.0f / 60.0f;
        float preroll_s = 2.0f;
        std::filesystem::path output_root;
    };

    struct Progress {
        std::string activity = "idle";
        int run = 0;
        int run_count = 0;
        int step = 0;
        int step_count = 0;
        int warmup_timeouts = 0;
        std::filesystem::path output_directory;
        std::string error;
    };

    explicit LabelBenchmark(const Environment& environment);

    bool start(Request request);
    void cancel() { m_cancel_requested = true; }
    bool running() const { return m_phase != Phase::Idle; }
    const Progress& progress() const { return m_progress; }

    void start_recording();
    BenchmarkPath stop_recording(const std::string& name);
    bool recording() const { return m_recording; }

    // Timings from a debug build say nothing about the strategies.
    static bool debug_build();

private:
    enum class Phase { Idle, Warmup, Drain, Run, Flush };

    struct SavedState {
        NaivePlacementStrategy::Parameters naive;
        OnlineTemporalPlacementStrategy::Parameters online_temporal;
        HybridPlacementStrategy::Parameters hybrid;
        LabelAppearanceParameters appearance;
        PlacementAlgorithm algorithm = PlacementAlgorithm::NAIVE_IN_PLACE;
        std::array<bool, label_type_count> enabled_types {};
        bool labels_enabled = true;
        nucleus::camera::Definition camera;
    };

    void tick();
    void tick_warmup();
    void tick_drain();
    void tick_run();
    void tick_flush();

    void begin_path();
    void begin_run();
    void finish_run();
    void next_run();
    void finish(const std::string& error);

    void set_camera(const glm::dmat4& camera_to_world);
    size_t missing_quads();
    void refresh_terrain();
    FrameRow capture_row() const;
    void request_screenshot();
    void write_meta() const;

    const BenchmarkBatch& batch() const { return m_request.batches[size_t(m_batch_index)]; }
    const BenchmarkPath& path() const { return batch().paths[size_t(m_path_index)]; }
    const BenchmarkConfig& config() const { return batch().configs[size_t(m_config_index)]; }
    std::string run_name() const;
    double step_time_s(int step) const;

    Environment m_env;
    QTimer m_timer;
    Request m_request;
    Progress m_progress;
    SavedState m_saved;
    Phase m_phase = Phase::Idle;
    bool m_cancel_requested = false;

    int m_batch_index = 0;
    int m_path_index = 0;
    int m_config_index = 0;
    int m_repetition = 0;

    int m_waypoint = 0;
    bool m_waypoint_settling = false;
    QElapsedTimer m_phase_clock;
    qint64 m_next_poll_ms = 0;
    int m_drain_ticks = 0;

    int m_step = 0;
    int m_step_count = 0;
    int m_preroll_steps = 0;
    bool m_step_armed = false;
    bool m_row_captured = false;
    uint64_t m_armed_serial = 0;
    std::vector<int> m_screenshot_steps;
    int m_pending_screenshots = 0;

    std::ofstream m_csv;
    std::vector<FrameRow> m_rows;
    std::filesystem::path m_output_directory;
    bool m_summary_has_header = false;

    bool m_recording = false;
    QElapsedTimer m_recording_clock;
    std::vector<BenchmarkPath::Sample> m_recorded;
};

} // namespace webgpu_engine

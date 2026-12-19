#include "LabelBenchmark.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <system_error>
#include <utility>

#include <QDateTime>
#include <QDebug>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QString>
#include <QSysInfo>

#include <nucleus/camera/Controller.h>
#include <nucleus/tile/Scheduler.h>
#include <nucleus/utils/image_writer.h>
#include <nucleus/utils/thread.h>

#include <webgpu/base/Context.h>
#include <webgpu/engine/Context.h>

namespace webgpu_engine {

namespace {

    constexpr double waypoint_spacing_s = 0.25;
    constexpr qint64 waypoint_poll_ms = 30;
    constexpr qint64 waypoint_timeout_ms = 20000;
    constexpr qint64 waypoint_timeout_after_failures_ms = 1000;
    constexpr int waypoint_failures_tolerated = 3;
    constexpr int drain_ticks = 10;
    constexpr qint64 step_watchdog_ms = 180000;
    constexpr qint64 screenshot_timeout_ms = 10000;
    constexpr double recorded_still_s = 5.0;

    constexpr std::array<bool, label_type_count> peaks_only { false, true, false, false, false };
    constexpr std::array<bool, label_type_count> all_categories { false, true, true, true, true };

    using HybridParameters = HybridPlacementStrategy::Parameters;

    void use_depth_bands(HybridParameters& parameters) { parameters.boundary_solver = BoundarySolverKind::DepthBands; }

    std::function<void(LabelRenderer&)> hybrid_with(std::function<void(HybridParameters&)> edit)
    {
        return [edit = std::move(edit)](LabelRenderer& renderer) { edit(renderer.hybrid_strategy().parameters()); };
    }

    BenchmarkConfig ablation(const std::string& name, std::function<void(HybridParameters&)> edit)
    {
        return { name,
            "ablation",
            PlacementAlgorithm::HYBRID_CUSTOM,
            false,
            hybrid_with([edit = std::move(edit)](HybridParameters& parameters) {
                use_depth_bands(parameters);
                edit(parameters);
            }) };
    }

    std::function<void(LabelRenderer&)> appearance_with(std::function<void(LabelAppearanceParameters&)> edit)
    {
        return [edit = std::move(edit)](LabelRenderer& renderer) {
            edit(renderer.get_parameter());
            renderer.update_gpu_params();
        };
    }

    BenchmarkConfig figure(const std::string& name, std::function<void(LabelRenderer&)> configure)
    {
        return { "custom_" + name, "figures", PlacementAlgorithm::HYBRID_CUSTOM, true, std::move(configure) };
    }

    QString view_to_string(WGPUStringView view) { return view.data ? QString::fromUtf8(view.data, view.length == WGPU_STRLEN ? -1 : qsizetype(view.length)) : QString(); }

    std::string file_safe(const std::string& name)
    {
        std::string safe = name;

        for (char& c : safe) {
            const bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
            c = keep ? c : '_';
        }

        return safe;
    }

} // namespace

std::vector<BenchmarkConfig> default_benchmark_configs()
{
    constexpr auto hybrid = PlacementAlgorithm::HYBRID_CUSTOM;
    constexpr auto naive = PlacementAlgorithm::NAIVE_IN_PLACE;
    constexpr auto online_temporal = PlacementAlgorithm::ONLINE_TEMPORAL;

    std::vector<BenchmarkConfig> configs {
        { "naive", "comparison", naive, false, {} },
        { "online_temporal", "comparison", online_temporal, false, {} },
        { "hybrid_miqp", "comparison", hybrid, false, {} },
        { "hybrid_bands", "comparison", hybrid, false, hybrid_with(use_depth_bands) },
        // The same region as OnlineTemporal, which leaves the partition as the only difference.
        { "hybrid_miqp_fixedstrip", "comparison", hybrid, false, hybrid_with([](HybridParameters& p) { p.region_mode = LabelingRegionMode::FixedStrip; }) },

        ablation("bands_no_occlusion", [](HybridParameters& p) { p.occlusion_promotion = false; }),
        ablation("bands_no_row_hysteresis",
            [](HybridParameters& p) {
                p.band_hysteresis = 0.0f;
                p.min_row_s = 0.0f;
            }),
        ablation("bands_no_range_smoothing", [](HybridParameters& p) { p.band_range_smoothing_s = 0.0f; }),
        ablation("bands_no_mode_hysteresis",
            [](HybridParameters& p) {
                p.min_mode_s = 0.0f;
                p.displace_exit_threshold = p.displace_enter_threshold;
                p.focus_hysteresis = 0.0f;
                p.occlusion_hysteresis = 0.0f;
            }),
        ablation("bands_no_keep_bonus", [](HybridParameters& p) { p.inplace_keep_bonus = 0.0f; }),
        ablation("bands_no_proximity", [](HybridParameters& p) { p.inplace_proximity_weight = 0.0f; }),
        ablation("bands_no_focus_box",
            [](HybridParameters& p) {
                p.focus_half_width = 0.0f;
                p.focus_half_height_above = 0.0f;
                p.focus_half_height_below = 0.0f;
                p.centre_selection_bonus = 0.0f;
            }),
        ablation("bands_no_layout_easing", [](HybridParameters& p) { p.layout_ease_s = 0.0f; }),

        { "bands_lookahead_0_25", "lookahead", hybrid, false, hybrid_with([](HybridParameters& p) {
             use_depth_bands(p);
             p.band_look_ahead_s = 0.25f;
         }) },
        { "bands_lookahead_0_5", "lookahead", hybrid, false, hybrid_with([](HybridParameters& p) {
             use_depth_bands(p);
             p.band_look_ahead_s = 0.5f;
         }) },
        { "bands_lookahead_1", "lookahead", hybrid, false, hybrid_with([](HybridParameters& p) {
             use_depth_bands(p);
             p.band_look_ahead_s = 1.0f;
         }) },

        { "stress_naive", "stress", naive, true, {} },
        { "stress_online_temporal", "stress", online_temporal, true, {} },
        { "stress_hybrid_miqp", "stress", hybrid, true, {} },
        { "stress_hybrid_bands", "stress", hybrid, true, hybrid_with(use_depth_bands) },
    };

    for (int labels : { 100, 200, 400, 800 }) {
        configs.push_back({ "scale_bands_labels_" + std::to_string(labels),
            "scaling",
            hybrid,
            true,
            hybrid_with([labels](HybridParameters& p) {
                use_depth_bands(p);
                p.max_labels = labels;
            }) });
    }

    for (int displaced : { 10, 20, 40 }) {
        configs.push_back({ "scale_miqp_displaced_" + std::to_string(displaced),
            "scaling",
            hybrid,
            true,
            hybrid_with([displaced](HybridParameters& p) { p.max_boundary_labels = displaced; }) });
        configs.push_back({ "scale_bands_displaced_" + std::to_string(displaced),
            "scaling",
            hybrid,
            true,
            hybrid_with([displaced](HybridParameters& p) {
                use_depth_bands(p);
                p.max_boundary_labels = displaced;
            }) });
    }

    using Type = nucleus::vector_tile::PointOfInterest::Type;

    configs.push_back(figure("default", {}));
    configs.push_back(figure("text", appearance_with([](LabelAppearanceParameters& a) {
        a.label_scale = 0.8f;
        a.boundary_label_color = { 1.0f, 0.85f, 0.3f, 1.0f };
        a.outline_width_px = 1.0f;
    })));
    configs.push_back(figure("icons", appearance_with([](LabelAppearanceParameters& a) {
        a.icon_labels[size_t(Type::AlpineHut)] = true;
        a.icon_labels[size_t(Type::Webcam)] = true;
    })));
    configs.push_back(figure("no_depth_cue", appearance_with([](LabelAppearanceParameters& a) { a.depth_cue_enabled = false; })));
    configs.push_back(figure("no_plate", appearance_with([](LabelAppearanceParameters& a) {
        a.draw_boundary_plate = false;
        a.draw_boundary_bracket = false;
    })));
    configs.push_back(figure("leaders", appearance_with([](LabelAppearanceParameters& a) {
        a.leader_line_color = { 0.55f, 0.12f, 0.1f, 1.0f };
        a.leader_line_width_px = 3.0f;
    })));
    configs.push_back(figure("fixed_strip", hybrid_with([](HybridParameters& p) { p.region_mode = LabelingRegionMode::FixedStrip; })));
    configs.push_back(figure("max_displaced", hybrid_with([](HybridParameters& p) { p.max_boundary_labels = 40; })));
    configs.push_back(figure("settlements", hybrid_with([](HybridParameters& p) { p.types[size_t(Type::Settlement)].preference = LabelModePreference::AlwaysBoundary; })));

    return configs;
}

std::vector<BenchmarkBatch> evaluation_plan(const std::vector<BenchmarkPath>& paths, const std::vector<BenchmarkConfig>& configs)
{
    const auto named_paths = [&paths](std::initializer_list<const char*> names) {
        std::vector<BenchmarkPath> selected;

        for (const char* name : names) {
            const auto it = std::find_if(paths.begin(), paths.end(), [name](const BenchmarkPath& path) { return path.name == name; });

            if (it != paths.end()) {
                selected.push_back(*it);
            }
        }

        return selected;
    };

    const auto in_group = [&configs](const std::string& group) {
        std::vector<BenchmarkConfig> selected;
        std::copy_if(configs.begin(), configs.end(), std::back_inserter(selected), [&group](const BenchmarkConfig& config) { return config.group == group; });
        return selected;
    };

    auto ablations = in_group("ablation");

    // Which label wins a slot shows in a screenshot, not in these metrics.
    std::erase_if(ablations, [](const BenchmarkConfig& config) { return config.name == "bands_no_proximity"; });

    const auto baseline = std::find_if(configs.begin(), configs.end(), [](const BenchmarkConfig& config) { return config.name == "hybrid_bands"; });

    auto lookahead = in_group("lookahead");

    if (baseline != configs.end()) {
        ablations.insert(ablations.begin(), *baseline);
        lookahead.insert(lookahead.begin(), *baseline);
    }

    const auto builtin = named_paths({ "ridge_pan", "orbit_summit", "pitch_sweep", "dolly_out", "approach_massif", "oscillate_yaw", "teleport" });
    const auto dense = named_paths({ "approach_massif" });
    const auto mechanisms = named_paths({ "orbit_summit", "approach_massif", "oscillate_yaw", "dolly_out" });

    // One repetition suffices where the configurations are deterministic.
    return {
        { "comparison", builtin, in_group("comparison"), 2, true },
        { "ablation", mechanisms, ablations, 1, false },
        { "lookahead", mechanisms, lookahead, 1, false },
        { "scaling", dense, in_group("scaling"), 1, false },
        { "stress", dense, in_group("stress"), 2, true },
        { "figures", named_paths({ "figure_view" }), in_group("figures"), 1, true },
    };
}

LabelBenchmark::LabelBenchmark(const Environment& environment)
    : m_env(environment)
{
    // Fires from the Qt event processing between two frames, so whatever the last frame submitted
    // has reached the queue by the time a tick asks for its results.
    QObject::connect(&m_timer, &QTimer::timeout, &m_timer, [this]() { tick(); });
}

bool LabelBenchmark::debug_build()
{
#ifdef _DEBUG
    return true;
#else
    return false;
#endif
}

bool LabelBenchmark::start(Request request)
{
    std::erase_if(request.batches, [](const BenchmarkBatch& batch) { return batch.run_count() == 0; });

    if (running() || request.batches.empty()) {
        return false;
    }

    m_request = std::move(request);

    const QString stamp = QDateTime::currentDateTime().toString("yyyyMMdd-HHmmss");
    const std::string directory = file_safe(QSysInfo::machineHostName().toStdString()) + "_" + stamp.toStdString();
    m_output_directory = m_request.output_root / directory;

    std::error_code error;
    std::filesystem::create_directories(m_output_directory, error);

    m_progress = {};

    if (error) {
        m_progress.error = "could not create " + m_output_directory.string();
        return false;
    }

    auto& renderer = *m_env.renderer;

    m_saved.naive = renderer.naive_strategy().parameters();
    m_saved.online_temporal = renderer.online_temporal_strategy().parameters();
    m_saved.hybrid = renderer.hybrid_strategy().parameters();
    m_saved.appearance = renderer.get_parameter();
    m_saved.algorithm = renderer.placement_algorithm();
    m_saved.enabled_types = renderer.enabled_types();
    m_saved.labels_enabled = m_env.context->shared_config().m_labels_enabled;
    m_saved.camera = m_env.camera->definition();

    m_env.context->shared_config().m_labels_enabled = true;

    renderer.set_fixed_time_step(m_request.dt);
    renderer.set_keep_layout(true);
    renderer.set_gpu_timing(true);

    m_progress.output_directory = m_output_directory;

    for (const auto& current : m_request.batches) {
        m_progress.run_count += current.run_count();
    }

    m_cancel_requested = false;
    m_summary_has_header = false;
    m_batch_index = 0;
    m_path_index = 0;
    m_config_index = 0;
    m_repetition = 0;

    begin_path();
    m_timer.start(0);

    return true;
}

void LabelBenchmark::start_recording()
{
    m_recorded.clear();
    m_recording = true;
    m_recording_clock.start();
    m_timer.start(0);
}

BenchmarkPath LabelBenchmark::stop_recording(const std::string& name)
{
    m_recording = false;

    if (!running()) {
        m_timer.stop();
    }

    BenchmarkPath path;
    path.name = file_safe(name);
    path.field_of_view_deg = m_env.camera->definition().field_of_view();
    path.samples = std::move(m_recorded);
    m_recorded.clear();

    if (!path.samples.empty()) {
        const BenchmarkPath::Sample last = path.samples.back();
        path.samples.push_back({ last.time_s + recorded_still_s, last.camera_to_world });
    }

    return path;
}

void LabelBenchmark::tick()
{
    if (m_recording) {
        m_recorded.push_back({ double(m_recording_clock.elapsed()) / 1000.0, m_env.camera->definition().model_matrix() });
    }

    if (running() && m_cancel_requested) {
        finish("cancelled");
        return;
    }

    switch (m_phase) {
    case Phase::Idle:
        break;
    case Phase::Warmup:
        tick_warmup();
        break;
    case Phase::Drain:
        tick_drain();
        break;
    case Phase::Run:
        tick_run();
        break;
    case Phase::Flush:
        tick_flush();
        break;
    }
}

void LabelBenchmark::set_camera(const glm::dmat4& camera_to_world)
{
    auto definition = m_env.camera->definition();

    // set_model_matrix ignores an unchanged matrix, and a still segment needs its frames as well.
    if (definition.model_matrix() == camera_to_world) {
        m_env.camera->update();
        return;
    }

    definition.set_model_matrix(camera_to_world);
    m_env.camera->set_model_matrix(definition);
}

size_t LabelBenchmark::missing_quads()
{
    size_t missing = 0;

    const auto count = [&missing](nucleus::tile::Scheduler* scheduler) {
        nucleus::utils::thread::sync_call(scheduler, [&missing, scheduler]() { missing += scheduler->missing_quads_for_current_camera().size(); });
    };

    count(m_env.label_scheduler);

    for (auto* scheduler : m_env.terrain_schedulers) {
        count(scheduler);
    }

    return missing;
}

// Normally a timer decides when a scheduler looks at the camera again. Doing it once per step, and
// blocking until it is done, makes the terrain a function of the step instead of the wall clock.
void LabelBenchmark::refresh_terrain()
{
    for (auto* scheduler : m_env.terrain_schedulers) {
        nucleus::utils::thread::sync_call(scheduler, [scheduler]() { scheduler->update_gpu_quads(); });
    }
}

void LabelBenchmark::begin_path()
{
    const auto& current = path();

    if (current.field_of_view_deg > 0.0f) {
        m_env.camera->set_field_of_view(current.field_of_view_deg);
    }

    m_env.renderer->set_tile_input(LabelRenderer::TileInput::Accumulate);

    m_waypoint = 0;
    m_waypoint_settling = false;
    m_progress.activity = "loading tiles for " + current.name;
    m_progress.step = 0;
    m_progress.step_count = int(std::ceil(current.duration_s() / waypoint_spacing_s)) + 1;
    m_phase = Phase::Warmup;
}

void LabelBenchmark::tick_warmup()
{
    const auto& current = path();
    const double time_s = double(m_waypoint) * waypoint_spacing_s;

    if (!m_waypoint_settling) {
        set_camera(current.at(time_s));
        m_phase_clock.start();
        m_next_poll_ms = waypoint_poll_ms;
        m_waypoint_settling = true;
        m_progress.step = m_waypoint;
        return;
    }

    if (m_phase_clock.elapsed() < m_next_poll_ms) {
        return;
    }

    m_next_poll_ms = m_phase_clock.elapsed() + waypoint_poll_ms;

    const qint64 timeout_ms = m_progress.warmup_timeouts > waypoint_failures_tolerated ? waypoint_timeout_after_failures_ms : waypoint_timeout_ms;
    const size_t missing = missing_quads();

    if (missing > 0 && m_phase_clock.elapsed() < timeout_ms) {
        return;
    }

    if (missing > 0) {
        ++m_progress.warmup_timeouts;
    }

    refresh_terrain();

    nucleus::utils::thread::sync_call(m_env.label_scheduler, [scheduler = m_env.label_scheduler]() { scheduler->update_gpu_quads(); });

    m_waypoint_settling = false;
    ++m_waypoint;

    if (time_s >= current.duration_s()) {
        m_drain_ticks = drain_ticks;
        m_phase = Phase::Drain;
    }
}

// What the last refresh sent is still queued for this thread.
void LabelBenchmark::tick_drain()
{
    if (--m_drain_ticks > 0) {
        return;
    }

    m_env.renderer->set_tile_input(LabelRenderer::TileInput::Frozen);
    begin_run();
}

std::string LabelBenchmark::run_name() const
{
    return file_safe(batch().name) + "__" + file_safe(path().name) + "__" + file_safe(config().name) + "__r" + std::to_string(m_repetition);
}

double LabelBenchmark::step_time_s(int step) const { return double(step - m_preroll_steps) * double(m_request.dt); }

void LabelBenchmark::begin_run()
{
    auto& renderer = *m_env.renderer;

    // Always the compiled defaults, so that a result does not depend on what the sliders happened
    // to be left at. px_range belongs to the atlas and is not a setting.
    LabelAppearanceParameters appearance;
    appearance.px_range = renderer.get_parameter().px_range;
    renderer.get_parameter() = appearance;
    renderer.update_gpu_params();

    renderer.naive_strategy().parameters() = {};
    renderer.online_temporal_strategy().parameters() = {};
    renderer.hybrid_strategy().parameters() = {};

    const auto& current = config();

    renderer.enabled_types() = current.all_categories ? all_categories : peaks_only;
    renderer.set_placement_algorithm(current.algorithm);

    if (current.configure) {
        current.configure(renderer);
    }

    renderer.invalidate_placement_state();
    renderer.clear_visibility_measurements();

    if (auto* timer = renderer.gpu_timer()) {
        timer->clear_results();
    }

    m_csv.open(m_output_directory / (run_name() + ".csv"), std::ios::out | std::ios::trunc);
    m_csv << frame_csv_header() << '\n';

    m_rows.clear();

    const double duration_s = path().duration_s();

    m_preroll_steps = int(std::lround(m_request.preroll_s / m_request.dt));
    m_step_count = m_preroll_steps + int(std::ceil(duration_s / double(m_request.dt))) + 1;
    m_step = 0;
    m_step_armed = false;
    m_row_captured = false;

    m_screenshot_steps.clear();

    if (batch().screenshots && m_repetition == 0) {
        for (double fraction : { 0.25, 0.5, 0.75, 1.0 }) {
            m_screenshot_steps.push_back(std::min(m_preroll_steps + int(std::lround(fraction * duration_s / double(m_request.dt))), m_step_count - 1));
        }
    }

    ++m_progress.run;
    m_progress.activity = run_name();
    m_progress.step = 0;
    m_progress.step_count = m_step_count;

    m_phase_clock.start();
    m_phase = Phase::Run;
}

FrameRow LabelBenchmark::capture_row() const
{
    const auto& renderer = *m_env.renderer;
    const auto& stats = renderer.active_placement_stats();

    FrameRow row;
    row.step = m_step;
    row.time_s = step_time_s(m_step);
    row.camera_still = stats.camera_still;
    row.still_frames = stats.still_frames;

    row.input_labels = int(renderer.frame_labels().size());

    for (const LabelData* label : renderer.frame_labels()) {
        row.input_hash ^= label->stable_id;
    }

    row.candidates = stats.candidates;
    row.placed = stats.placed;
    row.in_place = stats.in_place;
    row.boundary = stats.boundary;

    row.frontier_ms = renderer.frame_timing().frontier_ms;
    row.place_ms = stats.place_ms;
    row.solve_ms = stats.solve_ms;
    row.upload_ms = renderer.frame_timing().upload_ms;
    row.solver_hit_time_limit = stats.solver_hit_time_limit;

    row.tracked = stats.tracked;
    row.mean_residual_px = stats.mean_residual_px;
    row.max_residual_px = stats.max_residual_px;
    row.jumps = stats.jumps;
    row.appeared = stats.appeared;
    row.disappeared = stats.disappeared;
    row.mode_switches = stats.mode_switches;
    row.row_changes = stats.row_changes;
    row.forced_row_changes = stats.forced_row_changes;

    if (renderer.placement_algorithm() == PlacementAlgorithm::HYBRID_CUSTOM) {
        const auto& hybrid = m_env.renderer->hybrid_strategy().stats();
        row.occluded = hybrid.occluded;
        row.occluded_in_place = hybrid.occluded_in_place;
        row.occluded_displaced = hybrid.occluded_displaced;
        row.occluded_dropped = hybrid.occluded_dropped;
        row.rows = hybrid.rows;
        row.region_available = hybrid.region_available;
        row.region_floor = hybrid.region_floor;
        row.horizon_y = hybrid.horizon_y;
    }

    row.layout = measure_layout(renderer.drawn_layout());

    return row;
}

void LabelBenchmark::request_screenshot()
{
    const auto* target = m_env.renderer->color_target();

    if (!target) {
        return;
    }

    const auto& descriptor = target->descriptor();
    const glm::uvec2 size { descriptor.size.width, descriptor.size.height };
    const bool bgra = descriptor.format == WGPUTextureFormat_BGRA8Unorm || descriptor.format == WGPUTextureFormat_BGRA8UnormSrgb;

    char time[32];
    std::snprintf(time, sizeof(time), "%06.2f", step_time_s(m_step));

    const auto file = m_output_directory / (file_safe(batch().name) + "__" + file_safe(path().name) + "__" + file_safe(config().name) + "__t" + time + ".png");

    ++m_pending_screenshots;

    target->read_back_async(m_env.context->webgpu_ctx().device(), 0, [this, size, bgra, file](size_t, std::shared_ptr<QByteArray> pixels) {
        char* data = pixels->data();

        for (qsizetype i = 0; i + 3 < pixels->size(); i += 4) {
            if (bgra) {
                std::swap(data[i], data[i + 2]);
            }

            data[i + 3] = char(255);
        }

        nucleus::utils::image_writer::rgba8_as_png(*pixels, size, QString::fromStdString(file.string()));
        --m_pending_screenshots;
    });
}

void LabelBenchmark::tick_run()
{
    auto& renderer = *m_env.renderer;

    if (m_step_armed) {

        if (renderer.placement_serial() == m_armed_serial) {

            if (m_phase_clock.elapsed() > step_watchdog_ms) {
                finish("no placement within the watchdog time at step " + std::to_string(m_step));
            }

            return;
        }

        if (!m_row_captured) {
            const FrameRow row = capture_row();
            m_csv << frame_csv_line(row) << '\n';
            m_rows.push_back(row);
            m_row_captured = true;

            if (auto* timer = renderer.gpu_timer()) {
                timer->resolve();
            }

            if (std::find(m_screenshot_steps.begin(), m_screenshot_steps.end(), m_step) != m_screenshot_steps.end()) {
                request_screenshot();
            }
        }

        // The next step only starts once this step's probe is back, so a placement always sees the
        // measurement of the step before it, however fast the GPU is.
        if (renderer.visibility_probe_busy()) {
            renderer.pump_visibility_probe();

            if (m_phase_clock.elapsed() > step_watchdog_ms) {
                finish("visibility probe did not return at step " + std::to_string(m_step));
            }

            return;
        }

        m_step_armed = false;
        ++m_step;
        m_progress.step = m_step;
    }

    if (m_step >= m_step_count) {
        finish_run();
        return;
    }

    set_camera(path().at(step_time_s(m_step)));
    refresh_terrain();

    renderer.arm_placement();
    m_armed_serial = renderer.placement_serial();
    m_step_armed = true;
    m_row_captured = false;
    m_phase_clock.start();
}

void LabelBenchmark::finish_run()
{
    m_csv.close();

    std::vector<float> gpu_ms;

    if (auto* timer = m_env.renderer->gpu_timer()) {
        for (float seconds : timer->get_results()) {
            gpu_ms.push_back(seconds * 1000.0f);
        }
    }

    const auto fields = summarize_run(m_rows, gpu_ms);

    std::ofstream summary(m_output_directory / "summary.csv", std::ios::out | std::ios::app);

    if (!m_summary_has_header) {
        summary << "batch,path,config,group,repetition,steps";

        for (const auto& field : fields) {
            summary << ',' << field.first;
        }

        summary << '\n';
        m_summary_has_header = true;
    }

    summary << batch().name << ',' << path().name << ',' << config().name << ',' << config().group << ',' << m_repetition << ',' << m_rows.size();

    for (const auto& field : fields) {
        summary << ',' << field.second;
    }

    summary << '\n';

    m_rows.clear();
    m_phase_clock.start();
    m_phase = Phase::Flush;
}

void LabelBenchmark::tick_flush()
{
    if (m_pending_screenshots > 0 && m_phase_clock.elapsed() < screenshot_timeout_ms) {
        return;
    }

    next_run();
}

void LabelBenchmark::next_run()
{
    if (++m_repetition < batch().repetitions) {
        begin_run();
        return;
    }

    m_repetition = 0;

    if (++m_config_index < int(batch().configs.size())) {
        begin_run();
        return;
    }

    m_config_index = 0;

    if (++m_path_index < int(batch().paths.size())) {
        begin_path();
        return;
    }

    m_path_index = 0;

    if (++m_batch_index < int(m_request.batches.size())) {
        begin_path();
        return;
    }

    finish({});
}

void LabelBenchmark::write_meta() const
{
    QJsonObject meta;

    meta["date"] = QDateTime::currentDateTime().toString(Qt::ISODate);
    meta["machine"] = QSysInfo::machineHostName();
    meta["os"] = QSysInfo::prettyProductName();
    meta["cpu_architecture"] = QSysInfo::currentCpuArchitecture();

    WGPUAdapterInfo adapter {};

    if (wgpuAdapterGetInfo(m_env.context->webgpu_ctx().adapter(), &adapter) == WGPUStatus_Success) {
        meta["gpu_vendor"] = view_to_string(adapter.vendor);
        meta["gpu_device"] = view_to_string(adapter.device);
        meta["gpu_description"] = view_to_string(adapter.description);
        wgpuAdapterInfoFreeMembers(adapter);
    }

#ifdef NDEBUG
    meta["assertions"] = false;
#else
    meta["assertions"] = true;
#endif

    meta["debug_build"] = debug_build();

    const glm::uvec2 viewport = m_env.camera->definition().viewport_size();
    meta["viewport"] = QJsonArray { int(viewport.x), int(viewport.y) };
    meta["dt_s"] = double(m_request.dt);
    meta["preroll_s"] = double(m_request.preroll_s);
    meta["warmup_timeouts"] = m_progress.warmup_timeouts;
    meta["error"] = QString::fromStdString(m_progress.error);

    QJsonArray batches;

    for (const auto& current : m_request.batches) {
        QJsonArray paths;
        QJsonArray configs;

        for (const auto& entry : current.paths) {
            paths.append(QString::fromStdString(entry.name));
        }

        for (const auto& entry : current.configs) {
            configs.append(QString::fromStdString(entry.name));
        }

        batches.append(QJsonObject { { "name", QString::fromStdString(current.name) }, { "paths", paths }, { "configs", configs }, { "repetitions", current.repetitions } });
    }

    meta["batches"] = batches;

    QFile file(QString::fromStdString((m_output_directory / "meta.json").string()));

    if (file.open(QIODevice::WriteOnly)) {
        file.write(QJsonDocument(meta).toJson());
    }
}

void LabelBenchmark::finish(const std::string& error)
{
    if (m_csv.is_open()) {
        m_csv.close();
        std::error_code ignored;
        std::filesystem::remove(m_output_directory / (run_name() + ".csv"), ignored);
    }

    m_progress.error = error;

    auto& renderer = *m_env.renderer;

    renderer.naive_strategy().parameters() = m_saved.naive;
    renderer.online_temporal_strategy().parameters() = m_saved.online_temporal;
    renderer.hybrid_strategy().parameters() = m_saved.hybrid;
    renderer.get_parameter() = m_saved.appearance;
    renderer.update_gpu_params();
    renderer.set_placement_algorithm(m_saved.algorithm);
    renderer.enabled_types() = m_saved.enabled_types;

    renderer.set_fixed_time_step(std::nullopt);
    renderer.set_tile_input(LabelRenderer::TileInput::Live);
    renderer.set_keep_layout(false);
    renderer.set_gpu_timing(false);
    renderer.invalidate_placement_state();

    m_env.context->shared_config().m_labels_enabled = m_saved.labels_enabled;
    m_env.camera->set_field_of_view(m_saved.camera.field_of_view());
    m_env.camera->set_model_matrix(m_saved.camera);

    write_meta();

    m_progress.activity = error.empty() ? "finished" : "stopped: " + error;
    m_phase = Phase::Idle;

    if (!m_recording) {
        m_timer.stop();
    }
}

} // namespace webgpu_engine

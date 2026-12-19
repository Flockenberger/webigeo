#include "LabelPanel.h"

#include "App.h"
#include "ImGuiManager.h"
#include <IconsFontAwesome5.h>

#include <algorithm>
#include <system_error>
#include <imgui.h>

#include <webgpu/engine/Context.h>
#include <webgpu/engine/labels/LabelRenderer.h>

// I realise maybe having *everything* as a user setting will be too much....

namespace webgpu_app {

LabelPanel::LabelPanel(webgpu_engine::Context* context, webgpu_engine::LabelRenderer* label_renderer, App* app)
    : m_context(context)
    , m_label_renderer(label_renderer)
    , m_app(app)
{
}

void LabelPanel::ready()
{
    auto* rendering_context = m_app->get_rendering_context();

    webgpu_engine::LabelBenchmark::Environment environment;
    environment.context = m_context;
    environment.renderer = m_label_renderer;
    environment.camera = m_app->get_camera_controller();
    environment.label_scheduler = rendering_context->label_scheduler();
    environment.terrain_schedulers = { rendering_context->geometry_scheduler(), rendering_context->ortho_scheduler() };

    m_benchmark = std::make_unique<webgpu_engine::LabelBenchmark>(environment);
    m_benchmark_root = std::filesystem::current_path() / "label_benchmarks";
    m_benchmark_configs = webgpu_engine::default_benchmark_configs();

    for (const auto& config : m_benchmark_configs) {
        m_benchmark_config_selected.push_back(config.group == "comparison");
    }

    reload_benchmark_paths();
}

void LabelPanel::reload_benchmark_paths()
{
    m_benchmark_paths = webgpu_engine::builtin_benchmark_paths();
    m_benchmark_path_selected.assign(m_benchmark_paths.size(), true);

    m_evaluation_plan = webgpu_engine::evaluation_plan(m_benchmark_paths, m_benchmark_configs);
    m_evaluation_plan_selected.assign(m_evaluation_plan.size(), false);

    const auto directory = m_benchmark_root / "paths";
    std::error_code error;

    for (const auto& entry : std::filesystem::directory_iterator(directory, error)) {
        if (entry.path().extension() != ".json") {
            continue;
        }

        if (auto path = webgpu_engine::load_benchmark_path(entry.path())) {
            m_benchmark_paths.push_back(std::move(*path));
            m_benchmark_path_selected.push_back(false);
        }
    }
}

void LabelPanel::draw_benchmark()
{
    if (!m_benchmark || !ImGui::TreeNode("Benchmark")) {
        return;
    }

    const auto& progress = m_benchmark->progress();

    if (webgpu_engine::LabelBenchmark::debug_build()) {
        ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.2f, 1.0f), "Debug build: timings are not meaningful.");
    }

    if (m_benchmark->running()) {
        ImGui::TextWrapped("%s", progress.activity.c_str());
        ImGui::ProgressBar(float(progress.step) / float(std::max(progress.step_count, 1)));
        ImGui::Text("run %d of %d", progress.run, progress.run_count);

        if (progress.warmup_timeouts > 0) {
            ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.2f, 1.0f), "%d tile loads timed out", progress.warmup_timeouts);
        }

        if (ImGui::Button("Cancel")) {
            m_benchmark->cancel();
        }

        ImGui::TreePop();
        return;
    }

    if (!progress.output_directory.empty()) {
        ImGui::TextWrapped("%s: %s", progress.activity.c_str(), progress.output_directory.string().c_str());
    }

    if (!progress.error.empty()) {
        ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.3f, 1.0f), "%s", progress.error.c_str());
    }

    ImGui::SeparatorText("Evaluation plan");

    int plan_runs = 0;

    for (size_t i = 0; i < m_evaluation_plan.size(); ++i) {
        const auto& batch = m_evaluation_plan[i];
        const std::string label = batch.name + " (" + std::to_string(batch.run_count()) + " runs)";
        bool selected = m_evaluation_plan_selected[i];

        if (ImGui::Checkbox(label.c_str(), &selected)) {
            m_evaluation_plan_selected[i] = selected;
        }

        plan_runs += selected ? batch.run_count() : 0;
    }

    ImGui::BeginDisabled(m_benchmark->recording() || plan_runs == 0);

    if (ImGui::Button("Run plan")) {
        webgpu_engine::LabelBenchmark::Request request;
        request.output_root = m_benchmark_root;

        for (size_t i = 0; i < m_evaluation_plan.size(); ++i) {
            if (m_evaluation_plan_selected[i]) {
                request.batches.push_back(m_evaluation_plan[i]);
            }
        }

        m_benchmark->start(std::move(request));
    }

    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::Text("%d runs", plan_runs);
    ImGui::SetItemTooltip("Runs the selected batches one after the other into one folder. Turn VSync off first, and leave the mouse alone until it finishes.");

    ImGui::SeparatorText("Manual run");

    if (ImGui::TreeNode("Paths")) {
        for (size_t i = 0; i < m_benchmark_paths.size(); ++i) {
            bool selected = m_benchmark_path_selected[i];

            if (ImGui::Checkbox(m_benchmark_paths[i].name.c_str(), &selected)) {
                m_benchmark_path_selected[i] = selected;
            }
        }

        ImGui::TreePop();
    }

    if (ImGui::TreeNode("Configurations")) {
        for (const char* group : { "comparison", "ablation", "lookahead", "stress", "scaling" }) {
            ImGui::SeparatorText(group);

            for (size_t i = 0; i < m_benchmark_configs.size(); ++i) {
                if (m_benchmark_configs[i].group != group) {
                    continue;
                }

                bool selected = m_benchmark_config_selected[i];

                if (ImGui::Checkbox(m_benchmark_configs[i].name.c_str(), &selected)) {
                    m_benchmark_config_selected[i] = selected;
                }
            }
        }

        ImGui::TreePop();
    }

    ImGui::SliderInt("Repetitions", &m_benchmark_repetitions, 1, 10);
    ImGui::SetItemTooltip("Two is enough to compare the layout hashes: identical hashes mean the run was reproduced exactly.");
    ImGui::Checkbox("Screenshots", &m_benchmark_screenshots);

    const auto selected_paths = std::count(m_benchmark_path_selected.begin(), m_benchmark_path_selected.end(), true);
    const auto selected_configs = std::count(m_benchmark_config_selected.begin(), m_benchmark_config_selected.end(), true);

    ImGui::Text("%d runs", int(selected_paths * selected_configs) * m_benchmark_repetitions);

    ImGui::BeginDisabled(m_benchmark->recording());

    if (ImGui::Button("Run")) {
        webgpu_engine::BenchmarkBatch batch;
        batch.name = "manual";
        batch.repetitions = m_benchmark_repetitions;
        batch.screenshots = m_benchmark_screenshots;

        for (size_t i = 0; i < m_benchmark_paths.size(); ++i) {
            if (m_benchmark_path_selected[i]) {
                batch.paths.push_back(m_benchmark_paths[i]);
            }
        }

        for (size_t i = 0; i < m_benchmark_configs.size(); ++i) {
            if (m_benchmark_config_selected[i]) {
                batch.configs.push_back(m_benchmark_configs[i]);
            }
        }

        webgpu_engine::LabelBenchmark::Request request;
        request.batches.push_back(std::move(batch));
        request.output_root = m_benchmark_root;
        m_benchmark->start(std::move(request));
    }

    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Turn VSync off first, and leave the mouse alone: the camera belongs to the benchmark until it finishes. "
                          "Results go to %s",
        m_benchmark_root.string().c_str());

    ImGui::SeparatorText("Record a path");
    ImGui::InputText("Name", m_recording_name, sizeof(m_recording_name));

    if (!m_benchmark->recording()) {
        if (ImGui::Button("Start recording")) {
            m_benchmark->start_recording();
        }
    } else if (ImGui::Button("Stop and save")) {
        const auto path = m_benchmark->stop_recording(m_recording_name);

        if (!path.samples.empty()) {
            std::error_code error;
            std::filesystem::create_directories(m_benchmark_root / "paths", error);
            webgpu_engine::save_benchmark_path(path, m_benchmark_root / "paths" / (path.name + ".json"));
            reload_benchmark_paths();
        }
    }

    ImGui::TreePop();
}

void LabelPanel::draw()
{
    auto& cfg = m_context->shared_config();
    if (ImGuiManager::FloatingToggleButton("ToggleLabelsButton", ICON_FA_TAG, "Labels", &cfg.m_labels_enabled)) {
        m_context->request_redraw();
    }
}

namespace {

    const char* const type_names[] = { "Unknown", "Peaks", "Settlements", "Alpine huts", "Webcams" };

    void draw_naive_params(webgpu_engine::NaivePlacementStrategy::Parameters& params)
    {
        if (ImGui::TreeNodeEx("Layout", ImGuiTreeNodeFlags_DefaultOpen)) {
            //     ImGui::SliderFloat("Anchor height offset (m)", &params.anchor_height_offset_m, 0.0f, 2000.0f, "%.0f");
            ImGui::SliderFloat("Vertical offset (px)", &params.label_vertical_offset_px, 0.0f, 100.0f, "%.0f");
            ImGui::SliderFloat("Padding (px)", &params.label_padding_px, 0.0f, 30.0f, "%.0f");
            ImGui::SliderFloat("Min label width (px)", &params.min_label_width_px, 0.0f, 80.0f, "%.0f");
            ImGui::TreePop();
        }

        if (ImGui::TreeNodeEx("Overlap", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat("Occlusion drop threshold", &params.occlusion_drop_threshold, 0.0f, 1.0f, "%.2f");
            ImGui::TreePop();
        }

        if (ImGui::TreeNodeEx("Draw distance", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat("Fade start (m)", &params.distance_fade_start_m, 0.0f, 50000.0f, "%.0f");
            ImGui::SliderFloat("Fade end (m)", &params.distance_fade_end_m, 0.0f, 100000.0f, "%.0f");
            ImGui::SliderFloat("Fade duration (s)", &params.fade_duration_s, 0.05f, 2.0f, "%.2f");
            ImGui::TreePop();
        }
        ImGui::PushID("#temporalcoherence_");
        {
            if (ImGui::TreeNode("Temporal coherence")) {
                ImGui::Checkbox("Enable hysteresis", &params.temporal_coherence_enabled);
                if (params.temporal_coherence_enabled)
                    ImGui::SliderFloat("Temporal bias", &params.temporal_bias, 0.0f, 20000.0f, "%.0f");
                ImGui::TreePop();
            }
        }
        ImGui::PopID();
    }

    void draw_solver_weights(webgpu_engine::online_temporal::Weights& weights, int& visible_frames, int& invisible_frames)
    {
        ImGui::SliderFloat("w_row", &weights.w_row, 0.0f, 3.0f, "%.2f");
        ImGui::SliderFloat("w_dist", &weights.w_dist, 0.0f, 3.0f, "%.2f");
        ImGui::SliderFloat("w_rowDelta", &weights.w_row_delta, 0.0f, 3.0f, "%.2f");
        ImGui::SliderFloat("w_offset", &weights.w_offset, 0.0f, 3.0f, "%.2f");
        ImGui::SliderFloat("w_center", &weights.w_center, 0.0f, 3.0f, "%.2f");

        ImGui::SeparatorText("Delta function (Eq. 2)");
        ImGui::SliderFloat("delta w1", &weights.delta_w1, 0.0f, 2.0f, "%.2f");
        ImGui::SliderFloat("delta w2", &weights.delta_w2, 0.05f, 2.0f, "%.2f");
        ImGui::SliderFloat("delta w3", &weights.delta_w3, 0.0f, 2.0f, "%.2f");

        ImGui::SeparatorText("Visibility optimization (Sec. 6.1)");
        ImGui::Checkbox("Enable", &weights.visibility_optimization);
        
        if (weights.visibility_optimization) {
            ImGui::SliderFloat("rho_v", &weights.reward_visible, 0.0f, 3.0f, "%.2f");
            ImGui::SliderFloat("rho_n", &weights.reward_invisible, 0.0f, 3.0f, "%.2f");
            ImGui::SliderInt("n visible frames", &visible_frames, 0, 120);
            ImGui::SliderInt("n invisible frames", &invisible_frames, 0, 120);
        }
    }

    void draw_online_temporal_params(webgpu_engine::OnlineTemporalPlacementStrategy::Parameters& params)
    {

        if (ImGui::TreeNodeEx("Labeling region", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat("Region height (px)", &params.labeling_region_height_px, 40.0f, 600.0f, "%.0f");
            ImGui::SliderFloat("Row spacing (px)", &params.row_spacing_px, 0.0f, 20.0f, "%.0f");

            // ImGui::SliderFloat("Anchor height offset (m)", &params.anchor_height_offset_m, 0.0f, 2000.0f, "%.0f");
            ImGui::TreePop();
        }

        if (ImGui::TreeNodeEx("Selection", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderInt("Max labels", &params.max_labels, 1, 80);
            ImGui::SetItemTooltip("The MIQP is NP-hard; the paper reports timings up to 40 labels.");
            ImGui::TreePop();
        }

        if (ImGui::TreeNode("Cost function c3 (Eq. 10)")) {
            draw_solver_weights(params.weights, params.visible_frames, params.invisible_frames);
            ImGui::TreePop();
        }

        if (ImGui::TreeNode("Prominence (Eq. 14)")) {
            ImGui::SliderFloat("w_elevation", &params.prominence_elevation_weight, 0.0f, 2.0f, "%.2f");
            ImGui::SliderFloat("w_distance", &params.prominence_distance_weight, 0.0f, 2.0f, "%.2f");
            ImGui::SliderFloat("w_score", &params.prominence_score_weight, 0.0f, 2.0f, "%.2f");
            ImGui::TreePop();
        }

        if (ImGui::TreeNode("Alpha blending (Sec. 6.2)")) {
            ImGui::Checkbox("Smooth transitions", &params.alpha_blending);
            if (params.alpha_blending) {
                ImGui::SliderFloat("Fade in per frame", &params.fade_in_per_frame, 0.01f, 1.0f, "%.2f");
                ImGui::SliderFloat("Fade out per frame", &params.fade_out_per_frame, 0.01f, 1.0f, "%.2f");
            }
            ImGui::TreePop();
        }
    }

    // The same block for every algorithm, since the point of these numbers is comparing the three.
    // The stats themselves are raw per frame
    void draw_placement_stats(const webgpu_engine::PlacementStats& stats)
    {
        static float place_ms = 0.0f;
        static float solve_ms = 0.0f;
        static float residual = 0.0f;
        static float churn = 0.0f;

        constexpr float smoothing = 0.05f;
        const auto ease = [](float& value, float target) { value += (target - value) * smoothing; };

        ease(place_ms, stats.place_ms);
        ease(solve_ms, stats.solve_ms);
        ease(residual, stats.mean_residual_px);
        ease(churn, float(stats.appeared + stats.disappeared + stats.mode_switches + stats.row_changes));

        ImGui::Text("%d candidates | %d placed (%d in place, %d displaced)", stats.candidates, stats.placed, stats.in_place, stats.boundary);
        ImGui::Text("place %.2f ms (solver %.2f ms%s)", place_ms, solve_ms, stats.solver_hit_time_limit ? ", time limited" : "");

        if (ImGui::TreeNodeEx("Temporal coherence", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Text("residual %.2f px mean, %.1f px max, over %d tracked", residual, stats.max_residual_px, stats.tracked);
            ImGui::SetItemTooltip("Movement the anchor does not account for. Panning moves every label without that being instability, "
                                  "so the anchor's own motion is subtracted; what is left is layout churn.");
            ImGui::Text("churn %.2f /frame (+%d -%d, %d mode, %d row)", churn, stats.appeared, stats.disappeared, stats.mode_switches, stats.row_changes);
            ImGui::Text("%d jumps, %d forced row moves", stats.jumps, stats.forced_row_changes);
            ImGui::SetItemTooltip("A jump is a label moving more than half a line in one frame beyond what its anchor did. A forced move is a "
                                  "row change the solver made to fit the label at all, rather than to follow its depth.");

            if (stats.camera_still) {
                ImGui::Text("camera still for %d frames", stats.still_frames);
                ImGui::SetItemTooltip("Any residual movement here is churn with no excuse - this is the sharpest read on stability.");
            } else {
                ImGui::TextDisabled("camera moving");
            }

            ImGui::TreePop();
        }
    }

    void draw_hybrid_params(webgpu_engine::HybridPlacementStrategy& strategy)
    {
        auto& params = strategy.parameters();
        const auto& stats = strategy.stats();

        ImGui::Text("%d rows", stats.rows);
        ImGui::Text("region %s, floor %.0f px, horizon %.0f px", stats.region_available ? "on" : "off", stats.region_floor, stats.horizon_y);
        ImGui::Text("%d unreadable: %d in place, %d displaced, %d dropped", stats.occluded, stats.occluded_in_place, stats.occluded_displaced, stats.occluded_dropped);
        ImGui::SetItemTooltip("Measured by the GPU visibility probe, one or two frames behind.");

        if (ImGui::TreeNodeEx("Selection", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderInt("Max labels", &params.max_labels, 1, 10000);
            ImGui::SliderInt("Max displaced labels", &params.max_boundary_labels, 0, 60);
            ImGui::SetItemTooltip("How many labels the MIQP has to place.");

            ImGui::SliderFloat("Centre selection bonus", &params.centre_selection_bonus, 0.0f, 2.0f, "%.2f");
            ImGui::SetItemTooltip("Keeps labels in the middle of the view from being culled by more prominent ones off to the side.");

            ImGui::SliderFloat("Min label width (px)", &params.min_label_width_px, 0.0f, 80.0f, "%.0f");
            ImGui::TreePop();
        }

        if (ImGui::TreeNodeEx("Focus box", ImGuiTreeNodeFlags_DefaultOpen)) {

            ImGui::SliderFloat("Half width", &params.focus_half_width, 0.02f, 1.0f, "%.2f");
            ImGui::SliderFloat("Half height above centre", &params.focus_half_height_above, 0.02f, 1.0f, "%.2f");
            ImGui::SliderFloat("Half height below centre", &params.focus_half_height_below, 0.02f, 1.0f, "%.2f");
            ImGui::SliderFloat("Hysteresis", &params.focus_hysteresis, 0.0f, 1.0f, "%.2f");
            ImGui::SetItemTooltip("How far past the edge a label keeps its in-place guarantee, so it does not flip on the boundary.");
            ImGui::TreePop();
        }

        if (ImGui::TreeNodeEx("Displacement pressure", ImGuiTreeNodeFlags_DefaultOpen)) {

            ImGui::SliderFloat("Crowding weight", &params.crowding_weight, 0.0f, 3.0f, "%.2f");
            ImGui::SliderFloat("Crowding radius (px)", &params.crowding_radius_px, 10.0f, 300.0f, "%.0f");
            ImGui::SliderFloat("Crowding saturation", &params.crowding_saturation, 1.0f, 20.0f, "%.1f");
            ImGui::SliderFloat("Distant prominence weight", &params.distant_prominence_weight, 0.0f, 3.0f, "%.2f");

            ImGui::Separator();
            ImGui::Checkbox("Promote occluded labels", &params.occlusion_promotion);
            ImGui::SetItemTooltip("A compute pass measures how much of each label's in-place box is behind terrain. What is hidden counts as "
                                  "pressure, and a label below the unreadable limit is displaced even from inside the focus box or the near "
                                  "ground - an unreadable label is worth nothing where it stands.");
            {
                ImGui::BeginDisabled(!params.occlusion_promotion);
                ImGui::SliderFloat("Occlusion weight", &params.occlusion_weight, 0.0f, 3.0f, "%.2f");
                ImGui::SliderFloat("Unreadable below", &params.occlusion_unreadable_below, 0.0f, 1.0f, "%.2f");
                ImGui::SliderFloat("Unreadable hysteresis", &params.occlusion_hysteresis, 0.0f, 0.5f, "%.2f");
                ImGui::EndDisabled();
            }

            ImGui::Separator();
            ImGui::SliderFloat("Enter threshold", &params.displace_enter_threshold, 0.0f, 3.0f, "%.2f");
            ImGui::SliderFloat("Exit threshold", &params.displace_exit_threshold, 0.0f, 3.0f, "%.2f");
            ImGui::SliderFloat("Min time per mode (s)", &params.min_mode_s, 0.0f, 3.0f, "%.2f");
            ImGui::SliderFloat("Always in place below", &params.inplace_below_fraction, 0.0f, 1.0f, "%.2f");
            ImGui::SetItemTooltip("Fraction of the visible terrain, measured down from the horizon, that is never displaced.");
            ImGui::TreePop();
        }

        if (ImGui::TreeNodeEx("In-place labels", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat("Vertical offset (px)", &params.label_vertical_offset_px, 0.0f, 100.0f, "%.0f");
            ImGui::SliderFloat("Padding (px)", &params.label_padding_px, 0.0f, 30.0f, "%.0f");

            // ImGui::SliderInt("Stack attempts", &params.inplace_stack_attempts, 1, 8);

            ImGui::SliderFloat("Keep bonus", &params.inplace_keep_bonus, 0.0f, 2.0f, "%.2f");

            ImGui::SliderFloat("Proximity weight", &params.inplace_proximity_weight, 0.0f, 2.0f, "%.2f");

            ImGui::SliderFloat("Proximity falloff", &params.inplace_proximity_falloff, 1.0f, 8.0f, "%.1f");
            //   ImGui::SliderFloat("Anchor height offset (m)", &params.anchor_height_offset_m, 0.0f, 2000.0f, "%.0f");
            ImGui::TreePop();
        }

        if (ImGui::TreeNodeEx("Labeling region", ImGuiTreeNodeFlags_DefaultOpen)) {
            static const char* region_mode_names[] = { "Above horizon", "Fixed strip (over terrain)" };
            int region_mode = int(params.region_mode);
            if (ImGui::Combo("Placement", &region_mode, region_mode_names, IM_ARRAYSIZE(region_mode_names)))
                params.region_mode = webgpu_engine::LabelingRegionMode(region_mode);

            if (params.region_mode == webgpu_engine::LabelingRegionMode::FixedStrip) {
                ImGui::SliderFloat("Looking down (px)", &params.fixed_region_min_floor_px, 40.0f, 900.0f, "%.0f");
                ImGui::SliderFloat("Grazing (px)", &params.fixed_region_max_floor_px, 40.0f, 900.0f, "%.0f");
            } else {
                ImGui::SliderFloat("Horizon margin (px)", &params.horizon_margin_px, 0.0f, 80.0f, "%.0f");
                ImGui::SliderFloat("Max height (px)", &params.max_region_height_px, 40.0f, 900.0f, "%.0f");
            }

            ImGui::SliderFloat("Min usable height (px)", &params.min_usable_region_height_px, 0.0f, 400.0f, "%.0f");

            ImGui::SliderInt("Max rows", &params.max_rows, 1, 16);

            ImGui::SliderFloat("Row spacing (px)", &params.row_spacing_px, 0.0f, 20.0f, "%.0f");
            ImGui::SliderFloat("Follow rate (px/s)", &params.region_follow_rate_px_per_s, 30.0f, 3000.0f, "%.0f");
            ImGui::SliderFloat("Min leader length (px)", &params.min_leader_length_px, 0.0f, 60.0f, "%.0f");
            ImGui::SliderFloat("Label gap (px)", &params.boundary_label_gap_px, 0.0f, 40.0f, "%.0f");

            // ImGui::BeginDisabled();
            // ImGui::SliderFloat("Max label width (px)", &params.max_boundary_label_width_px, 0.0f, 400.0f, "%.0f");
            // ImGui::EndDisabled();
            // ImGui::SetItemTooltip("Ellipsis truncation of displaced labels. Disabled: a shortened toponym is usually unrecognisable on a map.");
            ImGui::TreePop();
        }

        if (ImGui::TreeNode("Displaced-label solver")) {
            static const char* solver_names[] = { "Bobak MIQP (Sec. 5.1)", "Depth bands" };
            int solver = int(params.boundary_solver);
            if (ImGui::Combo("Solver", &solver, solver_names, IM_ARRAYSIZE(solver_names)))
                params.boundary_solver = webgpu_engine::BoundarySolverKind(solver);

            if (params.boundary_solver == webgpu_engine::BoundarySolverKind::Miqp) {
                ImGui::SliderFloat("Max solve time (ms)", &params.max_solve_ms, 0.5f, 200.0f, "%.1f");
                ImGui::SetItemTooltip("Hard ceiling on the branch and bound");
                ImGui::Separator();
                draw_solver_weights(params.weights, params.visible_frames, params.invisible_frames);
            } else {
                ImGui::SliderFloat("Band hysteresis", &params.band_hysteresis, 0.0f, 1.0f, "%.2f");
                ImGui::SetItemTooltip("How far past its band edge a label's distance must move before it changes row, as a fraction of a band.");
                ImGui::SliderFloat("Min time per row (s)", &params.min_row_s, 0.0f, 5.0f, "%.2f");
                ImGui::SetItemTooltip("No optional row change sooner than this after the last one. Rows that stop fitting are exempt.");
                ImGui::SliderFloat("Distance range smoothing (s)", &params.band_range_smoothing_s, 0.0f, 5.0f, "%.2f");
                ImGui::SetItemTooltip("Time constant of the log-distance range the bands are cut from, so one label entering does not shift everyone's band.");
                ImGui::SliderFloat("Look-ahead (s)", &params.band_look_ahead_s, 0.0f, 1.0f, "%.2f");
                ImGui::SetItemTooltip("Moves a label out of its row early if its anchor will run into a neighbour's within this time, so the move can ease in. 0 disables.");
                ImGui::Separator();
                ImGui::SliderFloat("w_offset", &params.weights.w_offset, 0.0f, 3.0f, "%.2f");
                ImGui::SliderFloat("w_center", &params.weights.w_center, 0.0f, 3.0f, "%.2f");
            }

            ImGui::TreePop();
        }

        if (ImGui::TreeNode("Prominence (Eq. 14)")) {
            ImGui::SliderFloat("w_elevation", &params.prominence_elevation_weight, 0.0f, 2.0f, "%.2f");
            ImGui::SliderFloat("w_distance", &params.prominence_distance_weight, 0.0f, 2.0f, "%.2f");
            ImGui::SliderFloat("w_score", &params.prominence_score_weight, 0.0f, 2.0f, "%.2f");
            ImGui::TreePop();
        }

        if (ImGui::TreeNode("Transitions")) {
            ImGui::Checkbox("Alpha blending", &params.alpha_blending);
            if (params.alpha_blending) {
                ImGui::SliderFloat("Fade in (s)", &params.fade_in_s, 0.0f, 1.0f, "%.2f");
                ImGui::SliderFloat("Fade out (s)", &params.fade_out_s, 0.0f, 1.0f, "%.2f");
            }
            ImGui::SliderFloat("Layout ease (s)", &params.layout_ease_s, 0.0f, 0.5f, "%.2f");
            ImGui::SetItemTooltip("How long a row, offset, slot or mode change takes to slide into place. 0 snaps.");
            ImGui::TreePop();
        }

        if (ImGui::TreeNode("Per label type")) {
            static const char* preference_names[] = { "Automatic", "Always in place", "Always displaced" };
            for (size_t i = 0; i < params.types.size() && i < IM_ARRAYSIZE(type_names); ++i) {
                ImGui::PushID(int(i));
                if (ImGui::TreeNode(type_names[i])) {
                    ImGui::SliderFloat("Prominence weight", &params.types[i].prominence_weight, 0.0f, 3.0f, "%.2f");
                    ImGui::SliderFloat("Prominence bias", &params.types[i].prominence_bias, -1.0f, 2.0f, "%.2f");
                    ImGui::Checkbox("Never cull", &params.types[i].never_cull);
                    int preference = int(params.types[i].preference);
                    if (ImGui::Combo("Mode", &preference, preference_names, IM_ARRAYSIZE(preference_names)))
                        params.types[i].preference = webgpu_engine::LabelModePreference(preference);
                    ImGui::TreePop();
                }
                ImGui::PopID();
            }
            ImGui::TreePop();
        }
    }

} // namespace

void LabelPanel::draw_panel()
{
    if (!m_context->shared_config().m_labels_enabled)
        return;

    auto& appearance = m_label_renderer->get_parameter();
    bool gpu_dirty = false;

    if (ImGui::CollapsingHeader(ICON_FA_TAG "  Labels")) {

        ImGui::SeparatorText("Categories");
        {
            auto& enabled = m_label_renderer->enabled_types();
            for (size_t i = 0; i < enabled.size() && i < IM_ARRAYSIZE(type_names); ++i) {
                if (i > 0)
                    ImGui::SameLine();
                ImGui::Checkbox(type_names[i], &enabled[i]);
            }
            ImGui::SetItemTooltip("Applied before placement, so every algorithm sees the same labels.");
        }

        ImGui::SeparatorText("Placement algorithm");
        const auto active_algorithm = m_label_renderer->placement_algorithm();
        {
            static const char* algorithm_names[] = { "Naive (in place)", "OnlineTemporal (Bobak et al.)", "Hybrid (custom)" };
            int current = static_cast<int>(active_algorithm);
            if (ImGui::Combo("Algorithm", &current, algorithm_names, IM_ARRAYSIZE(algorithm_names))) {
                m_label_renderer->set_placement_algorithm(static_cast<webgpu_engine::PlacementAlgorithm>(current));
                m_context->request_redraw();
            }
        }

        draw_placement_stats(m_label_renderer->active_placement_stats());

        const auto& timing = m_label_renderer->frame_timing();
        ImGui::Text("frontier %.2f ms, upload %.2f ms", timing.frontier_ms, timing.upload_ms);
        ImGui::SetItemTooltip("The rest of the label update: selecting the tiles, and handing the instances to the GPU.");

        draw_benchmark();

        // The benchmark owns every setting while it runs, and puts them back when it is done.
        ImGui::BeginDisabled(m_benchmark && m_benchmark->running());

        switch (active_algorithm) {
        case webgpu_engine::PlacementAlgorithm::NAIVE_IN_PLACE:
            draw_naive_params(m_label_renderer->naive_strategy().parameters());
            break;
        case webgpu_engine::PlacementAlgorithm::ONLINE_TEMPORAL:
            draw_online_temporal_params(m_label_renderer->online_temporal_strategy().parameters());
            break;
        case webgpu_engine::PlacementAlgorithm::HYBRID_CUSTOM:
            draw_hybrid_params(m_label_renderer->hybrid_strategy());
            break;
        }

        ImGui::SeparatorText("Appearance");

        if (ImGui::TreeNodeEx("Text", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat("Scale", &appearance.label_scale, 0.1f, 2.0f, "%.2f");
            ImGui::ColorEdit4("Fill color", &appearance.label_color.x);
            ImGui::ColorEdit4("Displaced fill color", &appearance.boundary_label_color.x);

            if (ImGui::SliderFloat("Outline width (px)", &appearance.outline_width_px, 0.0f, 6.0f, "%.2f")) {
                gpu_dirty = true;
            }

            if (ImGui::ColorEdit4("Outline color", &appearance.outline_color.x)) {
                gpu_dirty = true;
            }

            ImGui::TreePop();
        }

        if (ImGui::TreeNode("Icons")) {
            ImGui::TextDisabled("Draw the type's icon instead of its name.");

            // A label's width changes with the toggle, so every layout that was solved around the
            // old widths is stale; placement starts over rather than letting the two overlap.
            bool icons_changed = false;

            for (size_t i = 1; i < appearance.icon_labels.size() && i < IM_ARRAYSIZE(type_names); ++i) {
                icons_changed |= ImGui::Checkbox(type_names[i], &appearance.icon_labels[i]);
            }

            ImGui::SliderFloat("Icon size (of line height)", &appearance.icon_scale, 0.3f, 3.0f, "%.2f");
            icons_changed |= ImGui::IsItemDeactivatedAfterEdit();

            if (icons_changed) {
                m_label_renderer->invalidate_placement_state();
            }

            ImGui::TreePop();
        }

        if (ImGui::TreeNode("Font atlas (MSDF)")) {
            auto& atlas = m_label_renderer->font_atlas();
            auto& atlas_settings = atlas.settings();

            ImGui::Text("%u x %u px, %zu glyphs", atlas.image().width(), atlas.image().height(), atlas.glyph_count());
            ImGui::Text("line height %.1f px, baseline %.1f px", atlas.metrics().line_height, atlas.metrics().base);
            ImGui::Separator();

            // Rebuilding regenerates every glyph's distance field, so it waits for the drag to end
            // rather than running on each frame the slider moves. (still quite slow though)
            bool atlas_dirty = false;

            ImGui::SliderFloat("Em size (px)", &atlas_settings.font_size_px, 12.0f, 128.0f, "%.0f");
            atlas_dirty |= ImGui::IsItemDeactivatedAfterEdit();

            ImGui::SliderFloat("Distance range (px)", &atlas_settings.distance_range_px, 1.0f, 16.0f, "%.1f");
            atlas_dirty |= ImGui::IsItemDeactivatedAfterEdit();

            ImGui::SliderInt("Glyph padding (px)", &atlas_settings.glyph_padding_px, 0, 8);
            atlas_dirty |= ImGui::IsItemDeactivatedAfterEdit();

            if (ImGui::Button("Rebuild atlas") || atlas_dirty) {
                m_label_renderer->build_font_atlas();
                gpu_dirty = true;
            }

            ImGui::TreePop();
        }

        if (ImGui::TreeNodeEx("Leader lines", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat("Width (px)", &appearance.leader_line_width_px, 0.5f, 8.0f, "%.1f");
            ImGui::ColorEdit4("Color", &appearance.leader_line_color.x);
            ImGui::SliderFloat("Outline width (px)", &appearance.leader_outline_width_px, 0.0f, 5.0f, "%.1f");
            ImGui::ColorEdit4("Outline color", &appearance.leader_outline_color.x);

            ImGui::Checkbox("Depth cue", &appearance.depth_cue_enabled);
            ImGui::SetItemTooltip("Aerial perspective. The settings above are the near end: with distance the leader, its outline and the bracket "
                                  "fade towards the haze colour and thin out, and the plate loses opacity. Normalised over the displaced labels "
                                  "alone, so the full range is spent on the labels actually being compared.");
            {
                ImGui::BeginDisabled(!appearance.depth_cue_enabled);
                ImGui::ColorEdit4("Haze color", &appearance.depth_haze_color.x);
                ImGui::SliderFloat("Cue strength", &appearance.depth_cue_strength, 0.0f, 1.0f, "%.2f");
                ImGui::SliderFloat("Far width scale", &appearance.depth_far_width_scale, 0.05f, 1.0f, "%.2f");
                ImGui::SliderFloat("Far plate opacity", &appearance.depth_far_plate_alpha, 0.0f, 1.0f, "%.2f");
                ImGui::EndDisabled();
            }

            ImGui::Checkbox("Cull against terrain", &appearance.leader_lines_depth_tested);
            {
                ImGui::BeginDisabled(!appearance.leader_lines_depth_tested);
                ImGui::Checkbox("Hide label when fully culled", &appearance.hide_labels_with_occluded_leaders);
                ImGui::EndDisabled();
            }

            ImGui::TreePop();
        }

        if (ImGui::TreeNodeEx("Displaced label decoration", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("Plate", &appearance.draw_boundary_plate);

            ImGui::SliderFloat("Plate opacity", &appearance.boundary_plate_opacity, 0.0f, 1.0f, "%.2f");
            ImGui::SetItemTooltip("The plate takes the leader line's colour, so the two haze together with distance.");
            ImGui::SliderFloat("Plate padding (px)", &appearance.boundary_plate_padding_px, 0.0f, 12.0f, "%.0f");
            ImGui::Checkbox("Bracket", &appearance.draw_boundary_bracket);
            ImGui::SliderFloat("Bracket side length", &appearance.boundary_bracket_side_fraction, 0.0f, 1.0f, "%.2f");
            ImGui::TreePop();
        }

        if (ImGui::TreeNode("Terrain occlusion")) {
            if (ImGui::SliderFloat("Fade range (m)", &appearance.terrain_fade_range_m, 1.0f, 300.0f, "%.0f"))
                gpu_dirty = true;
            if (ImGui::SliderFloat("Fade bias (m)", &appearance.terrain_bias_m, 0.0f, 20.0f, "%.1f"))
                gpu_dirty = true;
            ImGui::TreePop();
        }

        ImGui::Separator();
        if (ImGui::Button("Reset to defaults")) {
            appearance = webgpu_engine::LabelAppearanceParameters {};
            m_label_renderer->naive_strategy().parameters() = webgpu_engine::NaivePlacementStrategy::Parameters {};
            m_label_renderer->online_temporal_strategy().parameters() = webgpu_engine::OnlineTemporalPlacementStrategy::Parameters {};
            m_label_renderer->hybrid_strategy().parameters() = webgpu_engine::HybridPlacementStrategy::Parameters {};
            m_label_renderer->invalidate_placement_state();
            m_label_renderer->font_atlas().settings() = webgpu_engine::MsdfFontAtlas::Settings {};
            m_label_renderer->build_font_atlas();
            gpu_dirty = true;
        }

        ImGui::EndDisabled();
    }

    if (gpu_dirty) {
        m_label_renderer->update_gpu_params();
    }
}

} // namespace webgpu_app

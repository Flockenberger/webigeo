#pragma once

#include "ui/ImGuiPanel.h"

#include <deque>
#include <filesystem>
#include <memory>
#include <vector>

#include <webgpu/engine/labels/benchmark/LabelBenchmark.h>

namespace webgpu_engine {
class LabelRenderer;
class Context;
} // namespace webgpu_engine

namespace webgpu_app {

class App;

class LabelPanel : public ImGuiPanel {
public:
    LabelPanel(webgpu_engine::Context* context, webgpu_engine::LabelRenderer* label_renderer, App* app);

    void ready() override;
    void draw() override;
    void draw_panel() override;

private:
    void reload_benchmark_paths();
    void draw_benchmark();

    webgpu_engine::Context* m_context;
    webgpu_engine::LabelRenderer* m_label_renderer;
    App* m_app;

    std::unique_ptr<webgpu_engine::LabelBenchmark> m_benchmark;
    std::filesystem::path m_benchmark_root;
    std::vector<webgpu_engine::BenchmarkPath> m_benchmark_paths;
    std::deque<bool> m_benchmark_path_selected;
    std::vector<webgpu_engine::BenchmarkConfig> m_benchmark_configs;
    std::deque<bool> m_benchmark_config_selected;
    std::vector<webgpu_engine::BenchmarkBatch> m_evaluation_plan;
    std::deque<bool> m_evaluation_plan_selected;
    int m_benchmark_repetitions = 2;
    bool m_benchmark_screenshots = true;
    char m_recording_name[64] = "recorded_path";
};

} // namespace webgpu_app
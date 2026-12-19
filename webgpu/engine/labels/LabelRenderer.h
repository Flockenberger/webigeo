#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <QObject>
#include <glm/glm.hpp>

#include "nucleus/DataQuerier.h"
#include "nucleus/camera/Definition.h"
#include "nucleus/tile/DrawListGenerator.h"
#include "nucleus/vector_tile/types.h"

#include <webgpu/base/Buffer.h>
#include <webgpu/base/Context.h>
#include <webgpu/base/raii/BindGroup.h>
#include <webgpu/base/raii/BindGroupLayout.h>
#include <webgpu/base/raii/CombinedComputePipeline.h>
#include <webgpu/base/raii/Pipeline.h>
#include <webgpu/base/raii/RawBuffer.h>
#include <webgpu/base/raii/Sampler.h>
#include <webgpu/base/raii/Texture.h>
#include <webgpu/base/raii/TextureView.h>
#include <webgpu/base/timing/WebGpuTimer.h>
#include <webgpu/webgpu.h>

#include "LabelTypes.h"
#include "MsdfFontAtlas.h"
#include "webgpu/engine/UniformBufferObjects.h"
#include "placement/HybridPlacementStrategy.h"
#include "placement/LabelPlacementStrategy.h"
#include "placement/NaivePlacementStrategy.h"
#include "placement/OnlineTemporalPlacementStrategy.h"

namespace webgpu_engine {

class LabelRenderer : public QObject {
    Q_OBJECT

public:
    enum class TileInput {
        Live,
        Accumulate, // tiles are added, deletions wait
        Frozen, // the label set stops changing
    };

    struct FrameTiming {
        float frontier_ms = 0.0f;
        float upload_ms = 0.0f;
    };

private:
    webgpu::Context* m_ctx = nullptr;

    std::unique_ptr<webgpu::raii::GenericRenderPipeline> m_pipeline;
    std::unique_ptr<webgpu::raii::BindGroupLayout> m_label_bgl;

    std::unique_ptr<webgpu::raii::GenericRenderPipeline> m_leader_line_pipeline;
    std::unique_ptr<webgpu::raii::BindGroupLayout> m_leader_line_bgl;

    // Atlas resources
    std::unique_ptr<webgpu::raii::Texture> m_atlas_texture;
    std::unique_ptr<webgpu::raii::TextureView> m_atlas_view;
    std::unique_ptr<webgpu::raii::Sampler> m_atlas_sampler;
    std::unique_ptr<webgpu::raii::Texture> m_icon_texture;
    std::unique_ptr<webgpu::raii::TextureView> m_icon_view;
    glm::uvec2 m_atlas_texture_size { 0, 0 };
    bool m_atlas_loaded = false;

    // Per-frame glyph instance storage buffer
    std::unique_ptr<webgpu::raii::RawBuffer<GlyphInstance>> m_instance_buffer;
    size_t m_instance_buffer_capacity = 0;

    // Per-frame leader-line instance storage buffer
    std::unique_ptr<webgpu::raii::RawBuffer<LeaderLineInstance>> m_leader_line_buffer;
    size_t m_leader_line_buffer_capacity = 0;

    // Bind group for group(1): instance buffer + atlas + sampler
    std::unique_ptr<webgpu::raii::BindGroup> m_label_bind_group;
    std::unique_ptr<webgpu::raii::BindGroup> m_leader_line_bind_group;

    std::unordered_map<nucleus::tile::Id, std::vector<LabelData>, nucleus::tile::Id::Hasher> m_tile_labels;
    std::vector<const LabelData*> m_labels;
    nucleus::tile::DrawListGenerator m_draw_list_generator;
    FontAtlasMetrics m_atlas_metrics;
    MsdfFontAtlas m_font_atlas;

    PlacementOutput m_placement_output;

    // Visibility probe: a compute pass measures how much of each label's in-place box is behind
    // terrain, and the result is mapped back to the CPU for the next placement pass. Only one
    // readback is ever in flight, so the ids that go with the values in the buffer stay unambiguous;
    // that also paces the probe at roughly every other frame, which is far more often than a mode
    // decision needs.
    static constexpr size_t visibility_probe_capacity = 1024;

    struct VisibilityProbeGpu {
        glm::vec2 box_min { 0.0f };
        glm::vec2 box_max { 0.0f };
        float ndc_z = 0.0f;
        float _pad0 = 0.0f;
        float _pad1 = 0.0f;
        float _pad2 = 0.0f;
    };

    struct VisibilityParams {
        uint32_t count = 0;
        uint32_t grid = 6;
        uint32_t _pad0 = 0;
        uint32_t _pad1 = 0;
    };

    std::unique_ptr<webgpu::raii::BindGroupLayout> m_visibility_bgl;
    std::unique_ptr<webgpu::raii::CombinedComputePipeline> m_visibility_pipeline;
    std::unique_ptr<webgpu::raii::RawBuffer<VisibilityProbeGpu>> m_visibility_probe_buffer;
    std::unique_ptr<webgpu::raii::RawBuffer<VisibilityParams>> m_visibility_params_buffer;
    std::unique_ptr<webgpu::raii::RawBuffer<float>> m_visibility_result_buffer;
    std::unique_ptr<webgpu::raii::RawBuffer<float>> m_visibility_readback_buffer;
    std::unique_ptr<webgpu::raii::BindGroup> m_visibility_bind_group;
    std::vector<VisibilityProbeGpu> m_visibility_probe_staging;
    std::vector<uint64_t> m_visibility_probe_ids;
    std::unordered_map<uint64_t, float> m_label_visibility;
    bool m_visibility_dispatched = false;
    bool m_visibility_map_requested = false;

    bool m_placement_fresh = false;

    void dispatch_visibility_probe(const WGPUCommandEncoder& encoder, const WGPUBindGroup& depth_bind_group);
    void collect_visibility_probe();

    std::unique_ptr<webgpu::raii::RawBuffer<LabelParams>> m_params_buffer;

    LabelAppearanceParameters m_appearance;

    std::shared_ptr<nucleus::DataQuerier> m_dataquerier;

    // Only peaks for now; the rest of the pipeline already handles the other categories.
    std::array<bool, label_type_count> m_enabled_types { false, true, false, false, false };

    PlacementAlgorithm m_active_algorithm = PlacementAlgorithm::NAIVE_IN_PLACE;
    std::array<std::unique_ptr<LabelPlacementStrategy>, 3> m_strategies;
    NaivePlacementStrategy* m_naive_strategy = nullptr;
    OnlineTemporalPlacementStrategy* m_online_temporal_strategy = nullptr;
    HybridPlacementStrategy* m_hybrid_strategy = nullptr;

    std::chrono::steady_clock::time_point m_last_update_time {};
    bool m_has_last_update_time = false;

    // Benchmark control, see benchmark/LabelBenchmark.h. With a fixed time step a frame only places
    // labels when armed, so one camera step is exactly one placement whatever else repaints.
    struct DeferredTileUpdate {
        std::vector<nucleus::vector_tile::PoiTile> new_tiles;
        std::vector<nucleus::tile::Id> deleted_tiles;
    };

    std::optional<float> m_fixed_dt;
    bool m_placement_armed = false;
    uint64_t m_placement_serial = 0;
    TileInput m_tile_input = TileInput::Live;
    std::vector<DeferredTileUpdate> m_deferred_tile_updates;
    size_t m_deferred_tiles_added = 0;
    FrameTiming m_frame_timing;
    const webgpu::raii::Texture* m_color_target = nullptr;
    std::unique_ptr<webgpu::timing::WebGpuTimer> m_gpu_timer;
    bool m_gpu_timing = false;

public:
    // Generates the glyph atlas from the ttf. Safe to call again: a rebuild keeps every glyph's
    // metrics identical and only moves it in the texture, so label widths do not shift.
    bool build_font_atlas();

    explicit LabelRenderer();

    void init(webgpu::Context& ctx);

    void update(const uboCameraConfig& camera_ubo, const nucleus::camera::Definition& camera);

    void draw(const WGPUCommandEncoder& command_encoder,
        const WGPUBindGroup& camera_bind_group,
        WGPUTextureView target_color_view,
        const WGPUBindGroup& depth_bind_group,
        const webgpu::raii::Texture* target_color_texture = nullptr);

    LabelAppearanceParameters& get_parameter() { return m_appearance; }

    void update_gpu_params();

    void set_dataquerier(std::shared_ptr<nucleus::DataQuerier> data_querier);
    void set_aabb_decorator(const nucleus::tile::utils::AabbDecoratorPtr& decorator) { m_draw_list_generator.set_aabb_decorator(decorator); }

    void set_placement_algorithm(PlacementAlgorithm algorithm) { m_active_algorithm = algorithm; }

    // Drops every strategy's accumulated fade, mode and row memory. Not needed when tiles change -
    // strategy state is keyed by stable_id and survives that - but resetting the parameters while
    // the state they produced is still around leaves the two disagreeing.
    void invalidate_placement_state()
    {
        for (auto& strategy : m_strategies) {

            if (strategy) {
                strategy->invalidate();
            }
        }
    }

    PlacementAlgorithm placement_algorithm() const { return m_active_algorithm; }

    // Which point of interest categories reach the placement algorithms at all. Applied here
    // rather than per strategy so every algorithm is compared on the same set of labels.
    std::array<bool, label_type_count>& enabled_types() { return m_enabled_types; }

    MsdfFontAtlas& font_atlas() { return m_font_atlas; }

    // Metrics for whichever algorithm is currently running, in the form all three report.
    const PlacementStats& active_placement_stats() const
    {
        static const PlacementStats empty;
        const auto& strategy = m_strategies[static_cast<size_t>(m_active_algorithm)];

        return strategy ? strategy->placement_stats() : empty;
    }

    const FrameTiming& frame_timing() const { return m_frame_timing; }

    void set_fixed_time_step(std::optional<float> dt);
    void arm_placement() { m_placement_armed = true; }
    uint64_t placement_serial() const { return m_placement_serial; }
    void set_tile_input(TileInput input);
    const std::vector<const LabelData*>& frame_labels() const { return m_labels; }

    bool visibility_probe_busy() const { return m_visibility_dispatched; }
    void pump_visibility_probe() { collect_visibility_probe(); }
    void clear_visibility_measurements() { m_label_visibility.clear(); }

    void set_keep_layout(bool keep);
    const std::vector<TrackedLabel>& drawn_layout() const;

    void set_gpu_timing(bool enabled);
    webgpu::timing::WebGpuTimer* gpu_timer() { return m_gpu_timer.get(); }
    const webgpu::raii::Texture* color_target() const { return m_color_target; }

    NaivePlacementStrategy& naive_strategy() { return *m_naive_strategy; }
    OnlineTemporalPlacementStrategy& online_temporal_strategy() { return *m_online_temporal_strategy; }
    HybridPlacementStrategy& hybrid_strategy() { return *m_hybrid_strategy; }

public slots:
    void update_gpu_tiles_labels(const std::vector<nucleus::vector_tile::PoiTile>& new_tiles, const std::vector<nucleus::tile::Id>& deleted_tiles);

private:
    void apply_tile_update(const std::vector<nucleus::vector_tile::PoiTile>& new_tiles, const std::vector<nucleus::tile::Id>& deleted_tiles);
    void draw_instances(
        const WGPUCommandEncoder& encoder, const WGPUBindGroup& camera_bind_group, WGPUTextureView target_color_view, const WGPUBindGroup& depth_bind_group);
    void load_icons();
    void ensure_instance_buffer(size_t required);
    void ensure_leader_line_buffer(size_t required);
    void rebuild_label_bind_group();
    void rebuild_leader_line_bind_group();
    bool upload_font_atlas();

    // I didnt see a proper utf8 decode method in utils (maybe I overlooked it)
    // and I didnt weant to use imgui in here where it doesnt belong for a utility method
    inline std::vector<uint32_t> utf8_decode(const std::string& s)
    {
        std::vector<uint32_t> out;
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = (unsigned char)s[i];
            uint32_t cp = 0;
            int extra = 0;
            if (c < 0x80) {
                cp = c;
                extra = 0;
            } else if ((c & 0xE0) == 0xC0) {
                cp = c & 0x1F;
                extra = 1;
            } else if ((c & 0xF0) == 0xE0) {
                cp = c & 0x0F;
                extra = 2;
            } else if ((c & 0xF8) == 0xF0) {
                cp = c & 0x07;
                extra = 3;
            } else {
                i++;
                continue;
            } // invalid leading byte — skip

            if (i + extra >= s.size())
                break;

            bool valid = true;
            for (int k = 1; k <= extra; ++k) {
                unsigned char cc = (unsigned char)s[i + k];
                if ((cc & 0xC0) != 0x80) {
                    valid = false;
                    break;
                }
                cp = (cp << 6) | (cc & 0x3F);
            }
            if (!valid) {
                i++;
                continue;
            }

            out.push_back(cp);
            i += extra + 1;
        }
        return out;
    }
};

} // namespace webgpu_engine
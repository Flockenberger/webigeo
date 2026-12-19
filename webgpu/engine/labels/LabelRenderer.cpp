#include "LabelRenderer.h"

#include "nucleus/srs.h"

#include "placement/HybridPlacementStrategy.h"
#include "placement/NaivePlacementStrategy.h"
#include "placement/OnlineTemporalPlacementStrategy.h"

#include <nucleus/utils/image_loader.h>
#include <webgpu/base/RenderResourceRegistry.h>
#include <webgpu/base/raii/PipelineLayout.h>
#include <webgpu/base/raii/RenderPassEncoder.h>
#include <webgpu/base/webgpu_interface.hpp>

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <stdexcept>
#include <utility>

namespace webgpu_engine {

LabelRenderer::LabelRenderer()
    : QObject { nullptr }
{
}

void LabelRenderer::set_dataquerier(std::shared_ptr<nucleus::DataQuerier> data_querier) { m_dataquerier = data_querier; }

void LabelRenderer::init(webgpu::Context& ctx)
{
    m_ctx = &ctx;
    qDebug() << "[LabelRenderer] init...";

    {
        auto naive = std::make_unique<NaivePlacementStrategy>();
        m_naive_strategy = naive.get();
        m_strategies[static_cast<size_t>(PlacementAlgorithm::NAIVE_IN_PLACE)] = std::move(naive);

        auto online_temporal = std::make_unique<OnlineTemporalPlacementStrategy>();
        m_online_temporal_strategy = online_temporal.get();
        m_strategies[static_cast<size_t>(PlacementAlgorithm::ONLINE_TEMPORAL)] = std::move(online_temporal);

        auto hybrid = std::make_unique<HybridPlacementStrategy>();
        m_hybrid_strategy = hybrid.get();
        m_strategies[static_cast<size_t>(PlacementAlgorithm::HYBRID_CUSTOM)] = std::move(hybrid);
    }

    auto& reg = ctx.resource_registry();
    reg.register_shader("render_labels", "webgpu_engine::render_labels");
    reg.register_shader("render_label_leaderlines", "webgpu_engine::render_label_leaderlines");
    reg.register_shader("label_visibility", "webgpu_engine::label_visibility");

    reg.register_pipeline([this](WGPUDevice dev, const webgpu::RenderResourceRegistry& reg) {
        WGPUBindGroupLayoutEntry instances {};
        instances.binding = 0;
        instances.visibility = WGPUShaderStage_Vertex;
        instances.buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        instances.buffer.minBindingSize = 0;

        WGPUBindGroupLayoutEntry atlas_tex {};
        atlas_tex.binding = 1;
        atlas_tex.visibility = WGPUShaderStage_Fragment;
        atlas_tex.texture.sampleType = WGPUTextureSampleType_Float;
        atlas_tex.texture.viewDimension = WGPUTextureViewDimension_2D;

        WGPUBindGroupLayoutEntry samp {};
        samp.binding = 2;
        samp.visibility = WGPUShaderStage_Fragment;
        samp.sampler.type = WGPUSamplerBindingType_Filtering;

        WGPUBindGroupLayoutEntry params_entry {};
        params_entry.binding = 3;
        params_entry.visibility = WGPUShaderStage_Fragment;
        params_entry.buffer.type = WGPUBufferBindingType_Uniform;
        params_entry.buffer.minBindingSize = sizeof(LabelParams);

        WGPUBindGroupLayoutEntry icon_tex {};
        icon_tex.binding = 4;
        icon_tex.visibility = WGPUShaderStage_Fragment;
        icon_tex.texture.sampleType = WGPUTextureSampleType_Float;
        icon_tex.texture.viewDimension = WGPUTextureViewDimension_2D;

        m_label_bgl = std::make_unique<webgpu::raii::BindGroupLayout>(
            dev, std::vector<WGPUBindGroupLayoutEntry> { instances, atlas_tex, samp, params_entry, icon_tex }, "label_renderer bgl");
        WGPUBlendState blend {};
        blend.color.operation = WGPUBlendOperation_Add;
        blend.color.srcFactor = WGPUBlendFactor_One;
        blend.color.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
        blend.alpha.operation = WGPUBlendOperation_Add;
        blend.alpha.srcFactor = WGPUBlendFactor_Zero;
        blend.alpha.dstFactor = WGPUBlendFactor_One;

        webgpu::FramebufferFormat format {};
        format.depth_format = WGPUTextureFormat_Undefined;
        format.color_formats.emplace_back(WGPUTextureFormat_BGRA8Unorm);

        m_pipeline = std::make_unique<webgpu::raii::GenericRenderPipeline>(dev,
            reg.shader("render_labels"),
            reg.shader("render_labels"),
            std::vector<webgpu::util::SingleVertexBufferInfo> {},
            format,
            std::vector<const webgpu::raii::BindGroupLayout*> {
                &reg.bind_group_layout("camera"),
                m_label_bgl.get(),
                &reg.bind_group_layout("depth_texture"),
            },
            std::vector<std::optional<WGPUBlendState>> { blend },
            WGPUPrimitiveTopology_TriangleList);
    });

    reg.register_pipeline([this](WGPUDevice dev, const webgpu::RenderResourceRegistry& reg) {
        WGPUBindGroupLayoutEntry instances {};
        instances.binding = 0;
        instances.visibility = WGPUShaderStage_Vertex;
        instances.buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        instances.buffer.minBindingSize = 0;

        m_leader_line_bgl
            = std::make_unique<webgpu::raii::BindGroupLayout>(dev, std::vector<WGPUBindGroupLayoutEntry> { instances }, "leader_line_renderer bgl");

        WGPUBlendState blend {};
        blend.color.operation = WGPUBlendOperation_Add;
        blend.color.srcFactor = WGPUBlendFactor_One;
        blend.color.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
        blend.alpha.operation = WGPUBlendOperation_Add;
        blend.alpha.srcFactor = WGPUBlendFactor_Zero;
        blend.alpha.dstFactor = WGPUBlendFactor_One;

        webgpu::FramebufferFormat format {};
        format.depth_format = WGPUTextureFormat_Undefined;
        format.color_formats.emplace_back(WGPUTextureFormat_BGRA8Unorm);

        m_leader_line_pipeline = std::make_unique<webgpu::raii::GenericRenderPipeline>(dev,
            reg.shader("render_label_leaderlines"),
            reg.shader("render_label_leaderlines"),
            std::vector<webgpu::util::SingleVertexBufferInfo> {},
            format,
            std::vector<const webgpu::raii::BindGroupLayout*> {
                &reg.bind_group_layout("camera"),
                m_leader_line_bgl.get(),
                &reg.bind_group_layout("depth_texture"),
            },
            std::vector<std::optional<WGPUBlendState>> { blend },
            WGPUPrimitiveTopology_TriangleList);
    });

    reg.register_pipeline([this](WGPUDevice dev, const webgpu::RenderResourceRegistry& reg) {
        WGPUBindGroupLayoutEntry probes {};
        probes.binding = 0;
        probes.visibility = WGPUShaderStage_Compute;
        probes.buffer.type = WGPUBufferBindingType_ReadOnlyStorage;

        WGPUBindGroupLayoutEntry results {};
        results.binding = 1;
        results.visibility = WGPUShaderStage_Compute;
        results.buffer.type = WGPUBufferBindingType_Storage;

        WGPUBindGroupLayoutEntry probe_params {};
        probe_params.binding = 2;
        probe_params.visibility = WGPUShaderStage_Compute;
        probe_params.buffer.type = WGPUBufferBindingType_Uniform;
        probe_params.buffer.minBindingSize = sizeof(VisibilityParams);

        m_visibility_bgl = std::make_unique<webgpu::raii::BindGroupLayout>(
            dev, std::vector<WGPUBindGroupLayoutEntry> { probes, results, probe_params }, "label visibility bgl");

        m_visibility_probe_buffer = std::make_unique<webgpu::raii::RawBuffer<VisibilityProbeGpu>>(dev,
            WGPUBufferUsage(WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst), visibility_probe_capacity, "label visibility probes");
        m_visibility_params_buffer = std::make_unique<webgpu::raii::RawBuffer<VisibilityParams>>(
            dev, WGPUBufferUsage(WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst), 1, "label visibility params");
        m_visibility_result_buffer = std::make_unique<webgpu::raii::RawBuffer<float>>(dev,
            WGPUBufferUsage(WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc), visibility_probe_capacity, "label visibility results");
        m_visibility_readback_buffer = std::make_unique<webgpu::raii::RawBuffer<float>>(dev,
            WGPUBufferUsage(WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead), visibility_probe_capacity, "label visibility readback");

        m_visibility_bind_group = std::make_unique<webgpu::raii::BindGroup>(dev,
            *m_visibility_bgl,
            std::vector<WGPUBindGroupEntry> {
                m_visibility_probe_buffer->create_bind_group_entry(0),
                m_visibility_result_buffer->create_bind_group_entry(1),
                m_visibility_params_buffer->create_bind_group_entry(2),
            },
            "label visibility bind group");

        m_visibility_dispatched = false;
        m_visibility_map_requested = false;

        m_visibility_pipeline = std::make_unique<webgpu::raii::CombinedComputePipeline>(dev,
            reg.shader("label_visibility"),
            std::vector<const webgpu::raii::BindGroupLayout*> {
                m_visibility_bgl.get(),
                &reg.bind_group_layout("depth_texture"),
            },
            "label visibility probe pipeline");
    });

    // The ttf is the one nucleus already ships as a Qt resource; the msdf atlas is generated from
    // it here rather than loaded from a baked png/json pair next to the source tree.
    load_icons();

    if (m_font_atlas.load_font(":/fonts/Roboto/Roboto-Bold.ttf")) {

        // Printable ASCII only. Generating a distance field is expensive enough that seeding the
        // whole of Latin Extended-A up front costs seconds of startup for glyphs most datasets
        // never use; the accented forms that do appear are added by the scan below, and the atlas
        // caches what it has already rasterised so each one costs itself and nothing more.
        std::vector<uint32_t> base_charset;
        base_charset.reserve(0x7F - 0x20);

        for (uint32_t codepoint = 0x20; codepoint < 0x7F; ++codepoint) {
            base_charset.push_back(codepoint);
        }

        m_font_atlas.require(base_charset);
        build_font_atlas();
    }
}

// Encoded into the frame's own encoder, so it reads the depth buffer the terrain has just been
// rendered into. The result is copied to a mappable buffer and picked up by collect() next frame.
void LabelRenderer::dispatch_visibility_probe(const WGPUCommandEncoder& encoder, const WGPUBindGroup& depth_bind_group)
{
    if (!m_visibility_pipeline || m_visibility_dispatched || m_placement_output.visibility_probes.empty()) {
        return;
    }

    const size_t count = std::min(m_placement_output.visibility_probes.size(), visibility_probe_capacity);
    m_visibility_probe_staging.clear();
    m_visibility_probe_ids.clear();

    for (size_t i = 0; i < count; ++i) {
        const auto& probe = m_placement_output.visibility_probes[i];
        m_visibility_probe_staging.push_back({ .box_min = probe.box_min, .box_max = probe.box_max, .ndc_z = probe.ndc_z });
        m_visibility_probe_ids.push_back(probe.id);
    }

    m_visibility_probe_buffer->write(m_ctx->queue(), m_visibility_probe_staging.data(), count);

    const VisibilityParams params { uint32_t(count), 6, 0, 0 };
    m_visibility_params_buffer->write(m_ctx->queue(), &params, 1);

    {
        WGPUComputePassDescriptor pass_desc {};
        pass_desc.label = WGPUStringView { .data = "label visibility probe", .length = WGPU_STRLEN };
        webgpu::raii::ComputePassEncoder pass(encoder, pass_desc);

        wgpuComputePassEncoderSetPipeline(pass.handle(), m_visibility_pipeline->handle());
        wgpuComputePassEncoderSetBindGroup(pass.handle(), 0, m_visibility_bind_group->handle(), 0, nullptr);
        wgpuComputePassEncoderSetBindGroup(pass.handle(), 1, depth_bind_group, 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(pass.handle(), uint32_t((count + 63) / 64), 1, 1);
    }

    m_visibility_result_buffer->copy_to_buffer(encoder, *m_visibility_readback_buffer);
    m_visibility_dispatched = true;
}

// Mapping is requested a frame after the dispatch, once the copy has been submitted, and the values
// arrive on a Dawn callback during the app's event processing.
void LabelRenderer::collect_visibility_probe()
{
    if (!m_visibility_dispatched || m_visibility_map_requested || !m_visibility_readback_buffer) {
        return;
    }

    if (m_visibility_readback_buffer->map_state() != WGPUBufferMapState_Unmapped) {
        return;
    }

    m_visibility_map_requested = true;
    m_visibility_readback_buffer->read_back_async(m_ctx->device(), [this](WGPUMapAsyncStatus status, std::vector<float> values) {
        if (status == WGPUMapAsyncStatus_Success) {
            m_label_visibility.clear();

            for (size_t i = 0; i < m_visibility_probe_ids.size() && i < values.size(); ++i) {
                m_label_visibility[m_visibility_probe_ids[i]] = values[i];
            }
        }

        m_visibility_map_requested = false;
        m_visibility_dispatched = false;
    });
}

void LabelRenderer::load_icons()
{
    using Type = nucleus::vector_tile::PointOfInterest::Type;

    const std::pair<Type, const char*> sources[] = {
        { Type::Peak, ":/map_icons/peak.png" },
        { Type::Settlement, ":/map_icons/city.png" },
        { Type::AlpineHut, ":/map_icons/alpinehut.png" },
        { Type::Webcam, ":/map_icons/camera.png" },
    };

    std::vector<std::pair<size_t, nucleus::Raster<glm::u8vec4>>> icons;
    unsigned cell_width = 0;
    unsigned cell_height = 0;

    for (const auto& [type, path] : sources) {
        auto raster = nucleus::utils::image_loader::rgba8(path);

        if (!raster) {
            qWarning() << "[LabelRenderer] icon missing" << path;
            continue;
        }

        cell_width = std::max(cell_width, unsigned(raster->width()));
        cell_height = std::max(cell_height, unsigned(raster->height()));
        icons.emplace_back(size_t(type), std::move(*raster));
    }

    // Transparent gutter, so a bilinear tap at the edge of one icon cannot pick up the next one.
    const unsigned gutter = 2;
    const unsigned atlas_width = std::max((cell_width + gutter) * unsigned(icons.size()), 1u);
    const unsigned atlas_height = std::max(cell_height + gutter, 1u);
    nucleus::Raster<glm::u8vec4> atlas(glm::uvec2 { atlas_width, atlas_height }, glm::u8vec4(0, 0, 0, 0));

    for (size_t i = 0; i < icons.size(); ++i) {
        const auto& icon = icons[i].second;
        const unsigned x0 = unsigned(i) * (cell_width + gutter) + gutter / 2;

        const unsigned y0 = gutter / 2;

        for (unsigned y = 0; y < unsigned(icon.height()); ++y) {
            for (unsigned x = 0; x < unsigned(icon.width()); ++x) {
                atlas.pixel({ x0 + x, y0 + y }) = icon.pixel({ x, y });
            }
        }

        m_atlas_metrics.icon_uv[icons[i].first] = { float(x0) / float(atlas_width), float(y0) / float(atlas_height),
            float(x0 + unsigned(icon.width())) / float(atlas_width), float(y0 + unsigned(icon.height())) / float(atlas_height) };
    }

    WGPUTextureDescriptor tex_desc {};
    tex_desc.label = WGPUStringView { .data = "label_icons", .length = WGPU_STRLEN };
    tex_desc.dimension = WGPUTextureDimension_2D;
    tex_desc.size = { atlas_width, atlas_height, 1 };
    tex_desc.format = WGPUTextureFormat_RGBA8Unorm;
    tex_desc.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
    tex_desc.mipLevelCount = 1;
    tex_desc.sampleCount = 1;

    m_icon_texture = std::make_unique<webgpu::raii::Texture>(m_ctx->device(), tex_desc);
    m_icon_texture->write(m_ctx->queue(), atlas);
    m_icon_view = m_icon_texture->create_view();

    qDebug() << "[LabelRenderer] icons loaded:" << icons.size();
}

bool LabelRenderer::build_font_atlas()
{
    if (!m_font_atlas.has_font()) {
        return false;
    }

    if (!m_font_atlas.build()) {
        return false;
    }

    const auto icon_uv = m_atlas_metrics.icon_uv;
    m_atlas_metrics = m_font_atlas.metrics();
    m_atlas_metrics.icon_uv = icon_uv;
    m_appearance.px_range = m_font_atlas.settings().distance_range_px;

    return upload_font_atlas();
}

bool LabelRenderer::upload_font_atlas()
{
    const auto& raster = m_font_atlas.image();

    if (raster.width() == 0 || raster.height() == 0) {
        return false;
    }

    WGPUDevice dev = m_ctx->device();
    WGPUQueue q = m_ctx->queue();

    const glm::uvec2 raster_size { raster.width(), raster.height() };

    // A rebuild almost always lands on the same atlas size - the charset grows by a few glyphs, not
    // by a power of two - so the texture is overwritten in place rather than replaced. That keeps
    // the view and the bind group valid, and more importantly avoids releasing a texture that a
    // frame already submitted may still be reading: raii::Texture calls wgpuTextureDestroy, which
    // takes effect immediately instead of waiting for the GPU to be done with it.
    const bool reuse_texture = m_atlas_texture && m_atlas_texture_size == raster_size;

    if (!reuse_texture) {
        WGPUTextureDescriptor tex_desc {};
        tex_desc.label = WGPUStringView { .data = "msdf_atlas", .length = WGPU_STRLEN };
        tex_desc.dimension = WGPUTextureDimension_2D;
        tex_desc.size = { raster_size.x, raster_size.y, 1 };
        tex_desc.format = WGPUTextureFormat_RGBA8Unorm;
        tex_desc.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
        tex_desc.mipLevelCount = 1;
        tex_desc.sampleCount = 1;

        m_atlas_texture = std::make_unique<webgpu::raii::Texture>(dev, tex_desc);
        m_atlas_view = m_atlas_texture->create_view();
        m_atlas_texture_size = raster_size;
    }

    m_atlas_texture->write(q, raster);

    if (!m_atlas_sampler) {
        WGPUSamplerDescriptor samp_desc {};
        samp_desc.label = WGPUStringView { .data = "msdf_sampler", .length = WGPU_STRLEN };
        samp_desc.addressModeU = WGPUAddressMode_ClampToEdge;
        samp_desc.addressModeV = WGPUAddressMode_ClampToEdge;
        samp_desc.magFilter = WGPUFilterMode_Linear;
        samp_desc.minFilter = WGPUFilterMode_Linear;
        samp_desc.mipmapFilter = WGPUMipmapFilterMode_Nearest;
        samp_desc.maxAnisotropy = 1;

        m_atlas_sampler = std::make_unique<webgpu::raii::Sampler>(dev, samp_desc);
    }

    if (!m_params_buffer) {
        m_params_buffer
            = std::make_unique<webgpu::raii::RawBuffer<LabelParams>>(m_ctx->device(), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, 1, "label_params");
    }

    update_gpu_params();

    // Only a new texture invalidates the bind group; an in place overwrite leaves it valid.
    if (!reuse_texture && m_instance_buffer) {
        rebuild_label_bind_group();
    }

    m_atlas_loaded = true;

    return true;
}

namespace {
    constexpr unsigned label_tile_resolution = 256;
    constexpr unsigned label_max_zoom_level = 18;

    // The same point of interest reappears with a different address whenever its tile is
    // reloaded, and with a different tile id at a different zoom level, so per-label state is
    // keyed by the feature itself instead.
    uint64_t stable_label_id(const std::string& name, const glm::dvec3& lat_long_alt)
    {
        uint64_t hash = std::hash<std::string> {}(name);
        const auto mix = [&hash](uint64_t value) { hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2); };
        mix(uint64_t(std::llround(lat_long_alt.x * 1e6)));
        mix(uint64_t(std::llround(lat_long_alt.y * 1e6)));
        return hash;
    }
} // namespace

void LabelRenderer::update_gpu_tiles_labels(const std::vector<nucleus::vector_tile::PoiTile>& new_tiles, const std::vector<nucleus::tile::Id>& deleted_tiles)
{
    if (m_tile_input == TileInput::Live) {
        apply_tile_update(new_tiles, deleted_tiles);
        return;
    }

    m_deferred_tile_updates.push_back({ new_tiles, deleted_tiles });

    if (m_tile_input == TileInput::Accumulate) {
        apply_tile_update(new_tiles, {});
        m_deferred_tiles_added = m_deferred_tile_updates.size();
    }
}

void LabelRenderer::set_tile_input(TileInput input)
{
    m_tile_input = input;

    if (input == TileInput::Frozen) {
        return;
    }

    // The scheduler believes these arrived and will not send them again.
    if (input == TileInput::Accumulate) {
        for (size_t i = m_deferred_tiles_added; i < m_deferred_tile_updates.size(); ++i) {
            apply_tile_update(m_deferred_tile_updates[i].new_tiles, {});
        }

        m_deferred_tiles_added = m_deferred_tile_updates.size();
        return;
    }

    for (const auto& update : m_deferred_tile_updates) {
        apply_tile_update(update.new_tiles, update.deleted_tiles);
    }

    m_deferred_tile_updates.clear();
    m_deferred_tiles_added = 0;
}

void LabelRenderer::set_fixed_time_step(std::optional<float> dt)
{
    m_fixed_dt = dt;
    m_placement_armed = false;
    m_has_last_update_time = false;
}

void LabelRenderer::set_keep_layout(bool keep)
{
    for (auto& strategy : m_strategies) {

        if (strategy) {
            strategy->set_keep_layout(keep);
        }
    }
}

const std::vector<TrackedLabel>& LabelRenderer::drawn_layout() const { return m_strategies[static_cast<size_t>(m_active_algorithm)]->drawn_layout(); }

void LabelRenderer::set_gpu_timing(bool enabled)
{
    constexpr uint32_t ring_buffer_size = 3;
    constexpr size_t capacity = 20000;

    // Kept once created: a readback of its timestamps may still be in flight.
    m_gpu_timing = enabled;

    if (enabled && !m_gpu_timer && webgpu::isTimingSupported()) {
        m_gpu_timer = std::make_unique<webgpu::timing::WebGpuTimer>(m_ctx->device(), ring_buffer_size, capacity);
    }
}

void LabelRenderer::apply_tile_update(const std::vector<nucleus::vector_tile::PoiTile>& new_tiles, const std::vector<nucleus::tile::Id>& deleted_tiles)
{
    bool charset_grew = false;

    for (const auto& id : deleted_tiles) {
        m_tile_labels.erase(id);
        m_draw_list_generator.remove_tile(id);
    }

    for (const auto& tile : new_tiles) {
        std::vector<LabelData> labels;
        if (tile.data) {
            labels.reserve(tile.data->size());
            for (const auto& poi : *tile.data) {
                std::string name = poi.name.toStdString();
                // No clue if there should be the height of the mountain next to it, its nice but it takes up quite a lot of (visual) space
                //  if (poi.type == nucleus::vector_tile::PointOfInterest::Type::Peak)
                //     name += " (" + std::to_string((int)poi.lat_long_alt.z) + "m)"; // mirrors the old CSV workaround

                glm::dvec3 up = glm::normalize(poi.world_space_pos);
                labels.push_back({ name,
                    utf8_decode(name),
                    poi.lat_long_alt.x,
                    poi.lat_long_alt.y,
                    poi.lat_long_alt.z,
                    poi.world_space_pos,
                    up,
                    poi.importance,
                    tile.id,
                    stable_label_id(name, poi.lat_long_alt),
                    poi.type });
            }
        }

        for (const auto& label : labels) {
            charset_grew |= m_font_atlas.require(label.codepoints);
        }

        m_tile_labels[tile.id] = std::move(labels);
        m_draw_list_generator.add_tile(tile.id);
    }

    // A name has turned up using a glyph the atlas does not hold. Rebuilding is safe at any point:
    // packing decides where a glyph sits, never its advance, offset or size, so every label keeps
    // the width it was measured at and no layout moves. Only the uv coordinates change.
    if (charset_grew && m_atlas_loaded) {
        build_font_atlas();
    }

//Dont want to spam the log with this
//    qDebug() << "[LabelRenderer] - tiles updated:" << new_tiles.size() << "new," << deleted_tiles.size() << "deleted";
}

void LabelRenderer::update(const uboCameraConfig& cam, const nucleus::camera::Definition& camera)
{
    if (!m_atlas_loaded) {
        qDebug() << "[LabelRenderer] - update early return: atlas not loaded";
        return;
    }

    if (!m_pipeline) {
        qDebug() << "[LabelRenderer] - update early return: no pipeline";
        return;
    }

    if (m_fixed_dt && !m_placement_armed) {
        return;
    }

    m_placement_armed = false;

    const auto frontier_started = std::chrono::steady_clock::now();
    const auto visible_tiles = m_draw_list_generator.generate_for(camera, label_tile_resolution, label_max_zoom_level);

    m_labels.clear();
    for (const auto& tile_id : visible_tiles) {
        auto it = m_tile_labels.find(tile_id);
        if (it == m_tile_labels.end())
            continue;
        for (const auto& label : it->second) {
            if (m_enabled_types[std::min(size_t(label.type), label_type_count - 1)])
                m_labels.push_back(&label);
        }
    }

    auto now = std::chrono::steady_clock::now();
    m_frame_timing.frontier_ms = std::chrono::duration<float, std::milli>(now - frontier_started).count();
    float dt = 1.0f / 60.0f;

    if (m_fixed_dt) {
        dt = *m_fixed_dt;
    } else if (m_has_last_update_time) {
        dt = std::chrono::duration<float>(now - m_last_update_time).count();
        dt = std::clamp(dt, 0.0f, 0.1f); // guard against huge jumps after a pause, was fun to watch though (not)
    }

    m_last_update_time = now;
    m_has_last_update_time = true;

    collect_visibility_probe();

    const PlacementContext context { cam, dt, m_atlas_metrics, m_appearance, &m_label_visibility };

    auto& strategy = m_strategies[static_cast<size_t>(m_active_algorithm)];

    if (strategy) {
        // Timed here rather than inside each strategy, so the three are measured identically and
        // none of them can accidentally leave a path out of its own timing.
        const auto place_started = std::chrono::steady_clock::now();
        strategy->place(m_labels, context, m_placement_output);
        strategy->set_place_ms(std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - place_started).count());
    }

    const auto upload_started = std::chrono::steady_clock::now();

    if (!m_placement_output.glyph_instances.empty()) {
        ensure_instance_buffer(m_placement_output.glyph_instances.size());
        wgpuQueueWriteBuffer(m_ctx->queue(),
            m_instance_buffer->handle(),
            0,
            m_placement_output.glyph_instances.data(),
            m_placement_output.glyph_instances.size() * sizeof(GlyphInstance));
    }

    if (!m_placement_output.leader_lines.empty()) {
        ensure_leader_line_buffer(m_placement_output.leader_lines.size());
        wgpuQueueWriteBuffer(m_ctx->queue(),
            m_leader_line_buffer->handle(),
            0,
            m_placement_output.leader_lines.data(),
            m_placement_output.leader_lines.size() * sizeof(LeaderLineInstance));
    }

    m_frame_timing.upload_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - upload_started).count();
    m_placement_fresh = true;
    ++m_placement_serial;
}

void LabelRenderer::update_gpu_params()
{
    // atlas not loaded yet - nothing to update
    if (!m_params_buffer) {
        return;
    }

    LabelParams gpu_params {};
    gpu_params.px_range = m_appearance.px_range;
    gpu_params.outline_width_px = m_appearance.outline_width_px;
    gpu_params.terrain_fade_range_m = m_appearance.terrain_fade_range_m;
    gpu_params.terrain_bias_m = m_appearance.terrain_bias_m;
    gpu_params.outline_color = m_appearance.outline_color;

    wgpuQueueWriteBuffer(m_ctx->queue(), m_params_buffer->handle(), 0, &gpu_params, sizeof(gpu_params));
}

void LabelRenderer::ensure_instance_buffer(size_t required)
{
    if (required <= m_instance_buffer_capacity)
        return;

    size_t new_cap = std::max(required * 2, (size_t)64);

    m_instance_buffer = std::make_unique<webgpu::raii::RawBuffer<GlyphInstance>>(
        m_ctx->device(), WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, new_cap, "label_renderer_instances");
    
    m_instance_buffer_capacity = new_cap;

    rebuild_label_bind_group();
}

void LabelRenderer::ensure_leader_line_buffer(size_t required)
{
    if (required <= m_leader_line_buffer_capacity)
        return;

    size_t new_cap = std::max(required * 2, (size_t)64);

    m_leader_line_buffer = std::make_unique<webgpu::raii::RawBuffer<LeaderLineInstance>>(
        m_ctx->device(), WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, new_cap, "label_renderer_leader_lines");
    m_leader_line_buffer_capacity = new_cap;

    rebuild_leader_line_bind_group();
}

void LabelRenderer::rebuild_label_bind_group()
{
    
    if (!m_label_bgl) {
        qDebug() << "[LabelRenderer] bind group layout missing";
        return;
    }

    if (!m_atlas_view) {
        qDebug() << "[LabelRenderer] atlas view missing";
        return;
    }

    if (!m_atlas_sampler) {
        qDebug() << "[LabelRenderer] atlas sampler missing";
        return;
    }

    if (!m_instance_buffer) {
        qDebug() << "[LabelRenderer] instance buffer missing";
        return;
    }

    if (!m_icon_view) {
        qDebug() << "[LabelRenderer] icon view missing";
        return;
    }

    m_label_bind_group = std::make_unique<webgpu::raii::BindGroup>(m_ctx->device(),
        *m_label_bgl,
        std::initializer_list<WGPUBindGroupEntry> {
            m_instance_buffer->create_bind_group_entry(0),
            WGPUBindGroupEntry { .binding = 1, .textureView = m_atlas_view->handle() },
            WGPUBindGroupEntry { .binding = 2, .sampler = m_atlas_sampler->handle() },
            m_params_buffer->create_bind_group_entry(3),
            WGPUBindGroupEntry { .binding = 4, .textureView = m_icon_view->handle() },
        });
}

void LabelRenderer::rebuild_leader_line_bind_group()
{
    if (!m_leader_line_bgl) {
        qDebug() << "[LabelRenderer] leader line bind group layout missing";
        return;
    }

    if (!m_leader_line_buffer) {
        qDebug() << "[LabelRenderer] leader line instance buffer missing";
        return;
    }

    m_leader_line_bind_group = std::make_unique<webgpu::raii::BindGroup>(
        m_ctx->device(), *m_leader_line_bgl, std::initializer_list<WGPUBindGroupEntry> { m_leader_line_buffer->create_bind_group_entry(0) });
}

void LabelRenderer::draw(const WGPUCommandEncoder& encoder,
    const WGPUBindGroup& camera_bind_group,
    WGPUTextureView target_color_view,
    const WGPUBindGroup& depth_bind_group,
    const webgpu::raii::Texture* target_color_texture)
{
    if (!m_pipeline) {
        qDebug() << "[LabelRenderer] - draw early return: no pipeline";
        return;
    }

    m_color_target = target_color_texture;

    // A frame that repaints without new placement must not start another probe: under a fixed
    // time step that would measure the same step twice.
    const bool fresh = std::exchange(m_placement_fresh, false);
    const bool timed = fresh && m_gpu_timing && m_gpu_timer;

    if (timed) {
        m_gpu_timer->start(encoder);
    }

    if (fresh) {
        dispatch_visibility_probe(encoder, depth_bind_group);
    }

    draw_instances(encoder, camera_bind_group, target_color_view, depth_bind_group);

    if (timed) {
        m_gpu_timer->stop(encoder);
    }
}

void LabelRenderer::draw_instances(
    const WGPUCommandEncoder& encoder, const WGPUBindGroup& camera_bind_group, WGPUTextureView target_color_view, const WGPUBindGroup& depth_bind_group)
{
    const bool have_glyphs = m_label_bind_group && !m_placement_output.glyph_instances.empty();
    const bool have_leader_lines = m_leader_line_pipeline && m_leader_line_bind_group && !m_placement_output.leader_lines.empty();

    if (!have_glyphs && !have_leader_lines) {
        qDebug() << "[LabelRenderer] - draw early return: nothing to draw";
        return;
    }

    WGPURenderPassColorAttachment color_att {};
    color_att.view = target_color_view;
    color_att.loadOp = WGPULoadOp_Load;
    color_att.storeOp = WGPUStoreOp_Store;
    color_att.clearValue = { 0, 0, 0, 0 };
    color_att.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;

    WGPURenderPassDescriptor pass_desc {};
    pass_desc.label = WGPUStringView { .data = "label render pass", .length = WGPU_STRLEN };
    pass_desc.colorAttachmentCount = 1;
    pass_desc.colorAttachments = &color_att;

    auto pass = std::make_unique<webgpu::raii::RenderPassEncoder>(encoder, pass_desc);

    // Leader lines first, so glyph quads visually sit on top of their own line.
    if (have_leader_lines) {
        wgpuRenderPassEncoderSetPipeline(pass->handle(), m_leader_line_pipeline->pipeline().handle());
        wgpuRenderPassEncoderSetBindGroup(pass->handle(), 0, camera_bind_group, 0, nullptr);
        wgpuRenderPassEncoderSetBindGroup(pass->handle(), 1, m_leader_line_bind_group->handle(), 0, nullptr);
        wgpuRenderPassEncoderSetBindGroup(pass->handle(), 2, depth_bind_group, 0, nullptr);
        wgpuRenderPassEncoderDraw(pass->handle(), (uint32_t)(m_placement_output.leader_lines.size() * 6), 1, 0, 0);
    }

    if (have_glyphs) {
        wgpuRenderPassEncoderSetPipeline(pass->handle(), m_pipeline->pipeline().handle());
        wgpuRenderPassEncoderSetBindGroup(pass->handle(), 0, camera_bind_group, 0, nullptr);
        wgpuRenderPassEncoderSetBindGroup(pass->handle(), 1, m_label_bind_group->handle(), 0, nullptr);
        wgpuRenderPassEncoderSetBindGroup(pass->handle(), 2, depth_bind_group, 0, nullptr);
        wgpuRenderPassEncoderDraw(pass->handle(), (uint32_t)(m_placement_output.glyph_instances.size() * 6), 1, 0, 0);
    }
}
} // namespace webgpu_engine

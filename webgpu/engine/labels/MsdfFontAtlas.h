#pragma once

#include <cstdint>
#include <set>
#include <unordered_map>
#include <vector>

#include <QByteArray>
#include <QString>

#include <stb_slim/stb_truetype.h>

#include <nucleus/Raster.h>

#include "LabelTypes.h"

namespace webgpu_engine {

// Builds an MSDF glyph atlas at runtime from a TrueType file, replacing the pre-baked png/json
// pair the renderer used to load from a hardcoded path.
//
// Outlines come from stb_truetype and the distance fields from msdfgen-core. msdfgen's own font
// loading (msdfgen-ext) is not used because it needs FreeType, and stb_truetype is already linked
// - nucleus parses this very font with it - so the ext half would add a heavy dependency to reach
// data we can already get. The implementation of stb_truetype lives in nucleus/map_label/
// Factory.cpp; this header must never define STB_TRUETYPE_IMPLEMENTATION again.
//
// msdfgen must be built against the same C runtime as the rest of the project (MSDFGEN_DYNAMIC_
// RUNTIME in the top level CMakeLists). It allocates the contour vector of a Shape inside its own
// translation units while the destructor is inlined here, so two CRTs means freeing across heaps.
class MsdfFontAtlas {
public:
    struct Settings {
        // Em size the glyphs are rasterised and the metrics reported at. Everything downstream
        // scales from here via LabelAppearanceParameters::label_scale.
        float font_size_px = 48.0f;

        // Width of the distance field around each outline, in atlas pixels. Reported to the shader
        // as px_range; too small and the glyph edge breaks up when magnified.
        float distance_range_px = 4.0f;

        int glyph_padding_px = 1;
        int max_atlas_size_px = 4096;
    };

    bool load_font(const QString& resource_path);

    // Adds codepoints to the set the atlas must cover. Returns true when at least one was new, so
    // the caller knows a rebuild is needed; a name made only of glyphs already present costs a
    // lookup and nothing else.
    bool require(const std::vector<uint32_t>& codepoints);

    bool build();

    bool has_font() const { return m_font_loaded; }
    bool has_atlas() const { return m_image.width() > 0; }

    const FontAtlasMetrics& metrics() const { return m_metrics; }
    const nucleus::Raster<glm::u8vec4>& image() const { return m_image; }

    Settings& settings() { return m_settings; }
    const Settings& settings() const { return m_settings; }

    size_t glyph_count() const { return m_required.size(); }

private:
    struct RenderedGlyph {
        uint32_t codepoint = 0;
        int width = 0;
        int height = 0;
        int bearing_x = 0; // left edge of the bitmap relative to the pen, in px
        int top_y = 0; // top edge of the bitmap above the baseline, in px
        float advance = 0.0f;
        std::vector<glm::u8vec4> pixels; // row 0 is the top row, matching the atlas
    };

    void update_vertical_metrics();
    bool render_glyph(uint32_t codepoint, RenderedGlyph& out) const;
    bool pack(std::vector<const RenderedGlyph*>& glyphs);

    Settings m_settings;

    QByteArray m_font_file;
    stbtt_fontinfo m_font {};
    bool m_font_loaded = false;

    float m_scale = 0.0f;
    float m_ascent_px = 0.0f;

    std::set<uint32_t> m_required;

    // Rasterised glyphs, reused across rebuilds. Generating a distance field dominates the cost of
    // an atlas; packing one is nothing. Keyed only by codepoint because the em size and distance
    // range are the only other things that change a glyph's appearance, and the cache is dropped
    // wholesale when either moves.
    std::unordered_map<uint32_t, RenderedGlyph> m_glyph_cache;
    float m_cached_font_size = 0.0f;
    float m_cached_distance_range = 0.0f;

    FontAtlasMetrics m_metrics;
    nucleus::Raster<glm::u8vec4> m_image { glm::uvec2 { 0, 0 } };
};

} // namespace webgpu_engine

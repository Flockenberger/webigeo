#include "MsdfFontAtlas.h"

#include <algorithm>
#include <cmath>

#include <QDebug>
#include <QFile>

#include <msdfgen.h>

namespace webgpu_engine {
namespace {

    // Unit scale: the shape is already built in atlas pixels, so the projection only has to move
    // the glyph's bounding box to the bitmap origin.
    inline void generate_msdf(msdfgen::Bitmap<float, 3>& output, const msdfgen::Shape& shape, double translate_x, double translate_y, double range)
    {
        const msdfgen::Projection projection(msdfgen::Vector2(1.0, 1.0), msdfgen::Vector2(translate_x, translate_y));

        msdfgen::generateMSDF(output, shape, projection, msdfgen::Range(range));
    }

    inline uint8_t distance_to_byte(float value) { return uint8_t(std::clamp(int(value * 256.0f), 0, 255)); }

    // stb_truetype hands back the outline as a vertex list in font units; msdfgen wants contours of
    // typed edges. Both use a y-up coordinate system, so no axis flip is needed here - that happens
    // once, when the bitmap is written into the atlas.
    bool build_shape(const stbtt_fontinfo& font, int glyph_index, float scale, msdfgen::Shape& shape)
    {
        stbtt_vertex* vertices = nullptr;
        const int count = stbtt_GetGlyphShape(&font, glyph_index, &vertices);

        if (count <= 0 || vertices == nullptr) {
            if (vertices != nullptr) {
                stbtt_FreeShape(&font, vertices);
            }

            return false;
        }

        const auto point = [scale](float x, float y) { return msdfgen::Point2(double(x * scale), double(y * scale)); };

        msdfgen::Contour* contour = nullptr;
        msdfgen::Point2 pen;

        for (int i = 0; i < count; ++i) {
            const stbtt_vertex& v = vertices[i];
            const msdfgen::Point2 target = point(v.x, v.y);

            switch (v.type) {
            case STBTT_vmove:
                contour = &shape.addContour();
                pen = target;
                break;

            case STBTT_vline:
                if (contour != nullptr) {
                    contour->addEdge(msdfgen::EdgeHolder(pen, target));
                }
                pen = target;
                break;

            case STBTT_vcurve:
                if (contour != nullptr) {
                    contour->addEdge(msdfgen::EdgeHolder(pen, point(v.cx, v.cy), target));
                }
                pen = target;
                break;

            case STBTT_vcubic:
                if (contour != nullptr) {
                    contour->addEdge(msdfgen::EdgeHolder(pen, point(v.cx, v.cy), point(v.cx1, v.cy1), target));
                }
                pen = target;
                break;

            default:
                break;
            }
        }

        stbtt_FreeShape(&font, vertices);

        return !shape.contours.empty();
    }

} // namespace

bool MsdfFontAtlas::load_font(const QString& resource_path)
{
    QFile file(resource_path);

    if (!file.open(QIODevice::ReadOnly)) {
        qWarning() << "[MsdfFontAtlas] cannot open font" << resource_path;
        return false;
    }

    m_font_file = file.readAll();
    const auto* data = reinterpret_cast<const unsigned char*>(m_font_file.constData());

    if (stbtt_InitFont(&m_font, data, stbtt_GetFontOffsetForIndex(data, 0)) == 0) {
        qWarning() << "[MsdfFontAtlas] stbtt_InitFont failed for" << resource_path;
        m_font_file.clear();
        return false;
    }

    m_font_loaded = true;
    update_vertical_metrics();

    qDebug() << "[MsdfFontAtlas] loaded" << resource_path << "line height" << m_metrics.line_height << "base" << m_metrics.base;

    return true;
}

// Derived from font_size_px, so it has to be redone on every build and not only on load - the size
// is a setting the panel can change.
void MsdfFontAtlas::update_vertical_metrics()
{
    m_scale = stbtt_ScaleForPixelHeight(&m_font, std::max(m_settings.font_size_px, 1.0f));

    int ascent = 0, descent = 0, line_gap = 0;
    stbtt_GetFontVMetrics(&m_font, &ascent, &descent, &line_gap);

    m_ascent_px = float(ascent) * m_scale;
    m_metrics.base = m_ascent_px;
    m_metrics.line_height = float(ascent - descent + line_gap) * m_scale;
}

bool MsdfFontAtlas::require(const std::vector<uint32_t>& codepoints)
{
    bool added = false;

    for (uint32_t codepoint : codepoints) {

        if (m_required.insert(codepoint).second) {
            added = true;
        }
    }

    return added;
}

bool MsdfFontAtlas::render_glyph(uint32_t codepoint, RenderedGlyph& out) const
{
    const int glyph_index = stbtt_FindGlyphIndex(&m_font, int(codepoint));

    if (glyph_index == 0 && codepoint != 0) {
        return false;
    }

    int advance_width = 0, left_side_bearing = 0;
    stbtt_GetGlyphHMetrics(&m_font, glyph_index, &advance_width, &left_side_bearing);

    out.codepoint = codepoint;
    out.advance = float(advance_width) * m_scale;

    msdfgen::Shape shape;

    // A blank glyph - a space - carries an advance and nothing to rasterise. It still has to be
    // recorded, because label widths are measured from the advance.
    if (!build_shape(m_font, glyph_index, m_scale, shape)) {
        out.width = 0;
        out.height = 0;
        return true;
    }

    shape.normalize();
    msdfgen::edgeColoringSimple(shape, 3.0);

    const auto bounds = shape.getBounds();
    const double margin = m_settings.distance_range_px * 0.5 + 1.0;

    const int x0 = int(std::floor(bounds.l - margin));
    const int y0 = int(std::floor(bounds.b - margin));
    const int x1 = int(std::ceil(bounds.r + margin));
    const int y1 = int(std::ceil(bounds.t + margin));

    out.width = x1 - x0;
    out.height = y1 - y0;

    if (out.width <= 0 || out.height <= 0) {
        out.width = 0;
        out.height = 0;
        return true;
    }

    msdfgen::Bitmap<float, 3> msdf(out.width, out.height);
    generate_msdf(msdf, shape, double(-x0), double(-y0), double(m_settings.distance_range_px));

    out.bearing_x = x0;
    out.top_y = y1;
    out.pixels.resize(size_t(out.width) * size_t(out.height));

    for (int y = 0; y < out.height; ++y) {
        // msdfgen's bitmap is y-up, the atlas raster is y-down.
        const float* row = msdf(0, out.height - 1 - y);

        for (int x = 0; x < out.width; ++x) {
            const float* texel = row + x * 3;
            out.pixels[size_t(y) * size_t(out.width) + size_t(x)]
                = glm::u8vec4(distance_to_byte(texel[0]), distance_to_byte(texel[1]), distance_to_byte(texel[2]), 255);
        }
    }

    return true;
}

bool MsdfFontAtlas::pack(std::vector<const RenderedGlyph*>& glyphs)
{
    // Shelf packing: tallest first, rows filled left to right. Glyphs of one font at one size are
    // close enough in height that the wasted space is small, and it keeps the atlas deterministic -
    // a rebuild for a wider charset produces the same metrics for the glyphs already present, only
    // at different uv coordinates.
    std::sort(glyphs.begin(), glyphs.end(), [](const RenderedGlyph* a, const RenderedGlyph* b) {
        return a->height != b->height ? a->height > b->height : a->width > b->width;
    });

    const int padding = std::max(m_settings.glyph_padding_px, 0);

    for (int size = 256; size <= m_settings.max_atlas_size_px; size *= 2) {
        int pen_x = padding;
        int pen_y = padding;
        int shelf_height = 0;
        bool fits = true;

        for (const RenderedGlyph* entry : glyphs) {
            const RenderedGlyph& glyph = *entry;

            if (glyph.width <= 0 || glyph.height <= 0) {
                continue;
            }

            if (pen_x + glyph.width + padding > size) {
                pen_x = padding;
                pen_y += shelf_height + padding;
                shelf_height = 0;
            }

            if (pen_y + glyph.height + padding > size) {
                fits = false;
                break;
            }

            pen_x += glyph.width + padding;
            shelf_height = std::max(shelf_height, glyph.height);
        }

        if (!fits) {
            continue;
        }

        m_image = nucleus::Raster<glm::u8vec4>(glm::uvec2 { unsigned(size), unsigned(size) }, glm::u8vec4(0, 0, 0, 0));
        m_metrics.glyphs.clear();

        pen_x = padding;
        pen_y = padding;
        shelf_height = 0;

        for (const RenderedGlyph* entry : glyphs) {
            const RenderedGlyph& glyph = *entry;
            GlyphMetrics gm {};
            gm.advance = glyph.advance;

            if (glyph.width <= 0 || glyph.height <= 0) {
                m_metrics.glyphs[glyph.codepoint] = gm;
                continue;
            }

            if (pen_x + glyph.width + padding > size) {
                pen_x = padding;
                pen_y += shelf_height + padding;
                shelf_height = 0;
            }

            for (int y = 0; y < glyph.height; ++y) {
                for (int x = 0; x < glyph.width; ++x) {
                    m_image.pixel({ unsigned(pen_x + x), unsigned(pen_y + y) }) = glyph.pixels[size_t(y) * size_t(glyph.width) + size_t(x)];
                }
            }

            gm.size = { float(glyph.width), float(glyph.height) };

            // BMFont convention, which is what the glyph emitters expect: the offset is measured
            // from the pen position on the line's top edge, with y growing downwards.
            gm.offset = { float(glyph.bearing_x), m_ascent_px - float(glyph.top_y) };
            gm.uv_min = { float(pen_x) / float(size), float(pen_y) / float(size) };
            gm.uv_max = { float(pen_x + glyph.width) / float(size), float(pen_y + glyph.height) / float(size) };

            m_metrics.glyphs[glyph.codepoint] = gm;

            pen_x += glyph.width + padding;
            shelf_height = std::max(shelf_height, glyph.height);
        }

        return true;
    }

    qWarning() << "[MsdfFontAtlas]" << glyphs.size() << "glyphs do not fit into" << m_settings.max_atlas_size_px << "px";

    return false;
}

bool MsdfFontAtlas::build()
{
    if (!m_font_loaded) {
        return false;
    }

    update_vertical_metrics();

    // What a glyph's distance field looks like depends on the em size and the distance range;
    // where it ends up in the texture does not. So the cache only has to be dropped when those
    // change, and a rebuild triggered by a name introducing one new character re-rasterises that
    // character alone instead of the whole charset. Without this the growing-charset strategy is a
    // trap: generating a distance field is by far the most expensive thing here, and every new
    // accent would pay for all of them again.
    if (m_cached_font_size != m_settings.font_size_px || m_cached_distance_range != m_settings.distance_range_px) {
        m_glyph_cache.clear();
        m_cached_font_size = m_settings.font_size_px;
        m_cached_distance_range = m_settings.distance_range_px;
    }

    std::vector<const RenderedGlyph*> glyphs;
    glyphs.reserve(m_required.size());

    size_t rasterised = 0;

    for (uint32_t codepoint : m_required) {
        auto it = m_glyph_cache.find(codepoint);

        if (it == m_glyph_cache.end()) {
            RenderedGlyph glyph;

            // Not in the font at all. Cheap to detect, so it is left uncached and simply skipped.
            if (!render_glyph(codepoint, glyph)) {
                continue;
            }

            it = m_glyph_cache.emplace(codepoint, std::move(glyph)).first;
            ++rasterised;
        }

        glyphs.push_back(&it->second);
    }

    if (glyphs.empty()) {
        return false;
    }

    if (!pack(glyphs)) {
        return false;
    }

    qDebug() << "[MsdfFontAtlas] built" << glyphs.size() << "glyphs (" << rasterised << "newly rasterised ) into" << m_image.width() << "x"
             << m_image.height();

    return true;
}

} // namespace webgpu_engine

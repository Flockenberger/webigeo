#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>

namespace webgpu_engine {

// Per frame measurements every placement algorithm reports, so the three can be compared rather
// than merely described. Raw and unsmoothed: a log wants the real series, and a display can average
// it however it likes.
struct PlacementStats {
    int candidates = 0; // survived projection and culling into the placement pass
    int placed = 0; // actually drawn
    int in_place = 0;
    int boundary = 0;

    float place_ms = 0.0f; // wall clock of the whole placement pass
    float solve_ms = 0.0f; // the optimiser's share of it, 0 where there is no optimiser

    // Temporal coherence. Movement is measured relative to the anchor - see TemporalTracker.
    int tracked = 0;
    float mean_residual_px = 0.0f;
    float max_residual_px = 0.0f;

    int appeared = 0;
    int disappeared = 0;
    int mode_switches = 0;
    int row_changes = 0; // filled by the algorithms that assign rows
    int forced_row_changes = 0; // of those, the ones a full row left no choice about
    int jumps = 0; // labels that moved more than half a line in one frame

    bool solver_hit_time_limit = false;
    bool camera_still = false;
    int still_frames = 0;
};

// One label as it was drawn this frame, kept only while a benchmark asks for it.
struct TrackedLabel {
    uint64_t id = 0;
    glm::vec2 anchor { 0.0f };
    glm::vec2 origin { 0.0f }; // top left of the line box
    glm::vec2 size { 0.0f };
    float alpha = 1.0f;
    bool boundary = false;
};

// Owns the per label position history the temporal metrics are derived from. Shared rather than
// reimplemented per algorithm, because the numbers are only worth anything if all three measure the
// same quantity the same way.
//
// The quantity is the movement the anchor does not account for:
//
//     residual = | (origin_F - origin_F-1) - (anchor_F - anchor_F-1) |
//
// Subtracting the anchor's own motion is the whole point. Panning drags every label across the
// screen without any of that being instability, and a label welded rigidly to its feature should
// score zero however far it travelled. What survives the subtraction is layout churn alone.
//
// A label displaced in both frames only follows its anchor horizontally; its height is set by its
// row. Its residual therefore subtracts only the anchor's x motion, and its own y motion counts in full.
class TemporalTracker {
public:
    void begin_frame(bool camera_still, float jump_threshold_px)
    {
        ++m_frame;
        m_still_frames = camera_still ? m_still_frames + 1 : 0;
        m_camera_still = camera_still;
        m_jump_threshold = jump_threshold_px;

        m_tracked = 0;
        m_appeared = 0;
        m_mode_switches = 0;
        m_jumps = 0;
        m_residual_sum = 0.0;
        m_max_residual = 0.0f;
        m_layout.clear();
    }

    // Called once for every label the algorithm draws, with the anchor it points at and the origin
    // it was drawn at.
    void record(uint64_t id, glm::vec2 anchor, glm::vec2 origin, bool boundary, glm::vec2 size, float alpha)
    {
        if (m_keep_layout) {
            m_layout.push_back({ id, anchor, origin, size, alpha, boundary });
        }

        auto [it, inserted] = m_entries.try_emplace(id);
        Entry& entry = it->second;

        if (!inserted && entry.frame == m_frame - 1) {
            glm::vec2 explained = anchor - entry.anchor;

            if (boundary && entry.boundary) {
                explained.y = 0.0f;
            }

            const float residual = glm::length((origin - entry.origin) - explained);

            m_residual_sum += double(residual);
            m_max_residual = std::max(m_max_residual, residual);
            ++m_tracked;

            if (residual > m_jump_threshold) {
                ++m_jumps;
            }

            if (entry.boundary != boundary) {
                ++m_mode_switches;
            }

        } else {
            ++m_appeared;
        }

        entry = Entry { anchor, origin, boundary, m_frame };
    }

    void end_frame(PlacementStats& stats)
    {
        int disappeared = 0;

        for (auto it = m_entries.begin(); it != m_entries.end();) {

            if (it->second.frame == m_frame) {
                ++it;
                continue;
            }

            if (it->second.frame == m_frame - 1) {
                ++disappeared;
            }

            // Held for a couple of frames so a single frame gap reads as one label flickering
            // rather than as one disappearing and a different one arriving.
            if (m_frame - it->second.frame > 2) {
                it = m_entries.erase(it);
            } else {
                ++it;
            }
        }

        stats.tracked = m_tracked;
        stats.mean_residual_px = m_tracked > 0 ? float(m_residual_sum / double(m_tracked)) : 0.0f;
        stats.max_residual_px = m_max_residual;
        stats.appeared = m_appeared;
        stats.disappeared = disappeared;
        stats.mode_switches = m_mode_switches;
        stats.jumps = m_jumps;
        stats.camera_still = m_camera_still;
        stats.still_frames = m_still_frames;
    }

    void reset()
    {
        m_entries.clear();
        m_layout.clear();
        m_still_frames = 0;
    }

    void set_keep_layout(bool keep) { m_keep_layout = keep; }
    const std::vector<TrackedLabel>& layout() const { return m_layout; }

private:
    struct Entry {
        glm::vec2 anchor { 0.0f };
        glm::vec2 origin { 0.0f };
        bool boundary = false;
        int frame = -1;
    };

    std::unordered_map<uint64_t, Entry> m_entries;
    std::vector<TrackedLabel> m_layout;
    bool m_keep_layout = false;

    int m_frame = 0;
    int m_still_frames = 0;
    bool m_camera_still = false;

    int m_tracked = 0;
    int m_appeared = 0;
    int m_mode_switches = 0;
    int m_jumps = 0;
    float m_jump_threshold = 0.0f;
    double m_residual_sum = 0.0;
    float m_max_residual = 0.0f;
};

} // namespace webgpu_engine

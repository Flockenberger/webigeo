#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

namespace webgpu_engine {

struct BenchmarkPath {
    struct Sample {
        double time_s = 0.0;
        glm::dmat4 camera_to_world { 1.0 };
    };

    std::string name;
    float field_of_view_deg = 0.0f; // 0 leaves the camera's own
    std::vector<Sample> samples;

    double duration_s() const;
    glm::dmat4 at(double time_s) const;
};

// Authored rather than recorded, so that each can be stated exactly in the evaluation. All of them
// stay above the highest terrain in the data, and each ends on a still segment.
std::vector<BenchmarkPath> builtin_benchmark_paths();

bool save_benchmark_path(const BenchmarkPath& path, const std::filesystem::path& file);
std::optional<BenchmarkPath> load_benchmark_path(const std::filesystem::path& file);

} // namespace webgpu_engine

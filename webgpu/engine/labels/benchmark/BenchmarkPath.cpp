#include "BenchmarkPath.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QString>

#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <nucleus/srs.h>

namespace webgpu_engine {

double BenchmarkPath::duration_s() const { return samples.empty() ? 0.0 : samples.back().time_s; }

glm::dmat4 BenchmarkPath::at(double time_s) const
{
    if (samples.empty()) {
        return glm::dmat4(1.0);
    }

    if (time_s <= samples.front().time_s) {
        return samples.front().camera_to_world;
    }

    if (time_s >= samples.back().time_s) {
        return samples.back().camera_to_world;
    }

    const auto right = std::upper_bound(samples.begin(), samples.end(), time_s, [](double value, const Sample& s) { return value < s.time_s; });
    const auto left = right - 1;

    // Exact, or a still segment would wobble in the last bit and stop counting as still.
    if (left->camera_to_world == right->camera_to_world) {
        return left->camera_to_world;
    }

    const double span = right->time_s - left->time_s;
    const double mix = span > 0.0 ? (time_s - left->time_s) / span : 0.0;
    const glm::dquat rotation = glm::slerp(glm::quat_cast(glm::dmat3(left->camera_to_world)), glm::quat_cast(glm::dmat3(right->camera_to_world)), mix);

    glm::dmat4 result = glm::mat4_cast(rotation);
    result[3] = glm::mix(left->camera_to_world[3], right->camera_to_world[3], mix);

    return result;
}

namespace {

    constexpr float builtin_field_of_view_deg = 75.0f;
    constexpr double sample_rate_hz = 30.0;
    constexpr double still_s = 5.0;

    struct Pose {
        glm::dvec3 eye;
        glm::dvec3 target;
    };

    glm::dvec3 world(double latitude, double longitude, double altitude_m) { return nucleus::srs::lat_long_alt_to_world({ latitude, longitude, altitude_m }); }

    double ease(double u) { return u * u * (3.0 - 2.0 * u); }

    glm::dmat4 camera_to_world(const Pose& pose) { return glm::inverse(glm::lookAt(pose.eye, pose.target, glm::dvec3(0.0, 0.0, 1.0))); }

    BenchmarkPath build_path(const std::string& name, double motion_s, const std::function<Pose(double)>& pose_at)
    {
        BenchmarkPath path;
        path.name = name;
        path.field_of_view_deg = builtin_field_of_view_deg;

        const int count = int(std::ceil(motion_s * sample_rate_hz));

        for (int i = 0; i <= count; ++i) {
            const double u = double(i) / double(count);
            path.samples.push_back({ u * motion_s, camera_to_world(pose_at(u)) });
        }

        const glm::dmat4 last = path.samples.back().camera_to_world;
        path.samples.push_back({ motion_s + still_s, last });

        return path;
    }

} // namespace

std::vector<BenchmarkPath> builtin_benchmark_paths()
{
    const glm::dvec3 glockner = world(47.07387, 12.69447, 3798.0);

    std::vector<BenchmarkPath> paths;

    // Grazing along the main ridge: crowding, the in-place collapse, promotion.
    paths.push_back(build_path("ridge_pan", 20.0, [](double u) {
        const double longitude = glm::mix(12.20, 12.90, ease(u));
        return Pose { world(47.16, longitude, 4300.0), world(47.14, longitude + 0.60, 2400.0) };
    }));

    // Parallax: anchors at different depths overtake each other, which is what makes rows swap.
    paths.push_back(build_path("orbit_summit", 20.0, [glockner](double u) {
        const double angle = glm::two_pi<double>() * ease(u);
        return Pose { glockner + glm::dvec3(18000.0 * std::cos(angle), 18000.0 * std::sin(angle), 2500.0), glockner };
    }));

    // From the horizon to a top-down view and back: losing and regaining the labeling region.
    paths.push_back(build_path("pitch_sweep", 20.0, [](double u) {
        const double swing = 1.0 - std::abs(2.0 * u - 1.0);
        const double pitch = glm::radians(glm::mix(3.0, 88.0, ease(swing)));
        const glm::dvec3 eye = world(47.0, 12.70, 6500.0);
        return Pose { eye, eye + 1000.0 * glm::dvec3(0.0, std::cos(pitch), -std::sin(pitch)) };
    }));

    // Close to the summit out to a panorama: the distance range changes by more than a decade.
    paths.push_back(build_path("dolly_out", 20.0, [glockner](double u) {
        const glm::dvec3 direction = glm::normalize(glm::dvec3(0.6, -0.8, 0.0));
        const double eased = ease(u);
        const double distance = 6000.0 * std::pow(90000.0 / 6000.0, eased);
        return Pose { glockner + direction * distance + glm::dvec3(0.0, 0.0, glm::mix(800.0, 8000.0, eased)), glockner };
    }));

    // Into the densest part of the data: capacity saturation, forced rows, dropped labels.
    paths.push_back(build_path("approach_massif", 20.0, [](double u) {
        const double latitude = glm::mix(47.45, 47.12, ease(u));
        return Pose { world(latitude, 12.72, 4400.0), world(latitude - 0.17, 12.72, 2800.0) };
    }));

    // Adversarial: small, repeated motion around one view, which holds any label sitting on a
    // threshold right on that threshold. A hysteresis that does not work shows up here first.
    paths.push_back(build_path("oscillate_yaw", 15.0, [](double u) {
        const glm::dvec3 eye = world(47.16, 12.45, 4300.0);
        const double yaw = glm::radians(3.0) * std::sin(glm::two_pi<double>() * 7.5 * u);
        return Pose { eye, eye + 30000.0 * glm::dvec3(std::cos(yaw), std::sin(yaw), -0.04) };
    }));

    // A jump to somewhere else, as after a search. The views alternate between looking east and
    // looking west from opposite sides, because a summit visible from two sites keeps its row and a
    // single such label is enough for a solver to have something to carry over. Each site drifts
    // slowly so that the frames around a jump are ordinary.
    {
        const double segment_s = 5.0;
        const double jump_s = 1.0e-6;
        const int count = int(segment_s * sample_rate_hz);

        const std::array<Pose, 3> sites {
            Pose { world(47.16, 12.45, 4300.0), world(47.14, 13.05, 2400.0) },
            Pose { world(47.00, 11.30, 4300.0), world(47.00, 10.70, 2400.0) },
            Pose { world(47.40, 13.35, 4300.0), world(47.47, 13.60, 2400.0) },
        };

        BenchmarkPath path;
        path.name = "teleport";
        path.field_of_view_deg = builtin_field_of_view_deg;

        for (size_t site = 0; site < sites.size(); ++site) {
            for (int i = 0; i <= count; ++i) {
                const double u = double(i) / double(count);
                const glm::dvec3 drift(1500.0 * u, 0.0, 0.0);
                const double time_s = double(site) * segment_s + u * (segment_s - jump_s);
                path.samples.push_back({ time_s, camera_to_world({ sites[site].eye + drift, sites[site].target + drift }) });
            }
        }

        const glm::dmat4 last = path.samples.back().camera_to_world;
        path.samples.push_back({ path.samples.back().time_s + still_s, last });

        paths.push_back(std::move(path));
    }

    // Not part of the evaluation: approach_massif held at 12.5 s, for figures that compare settings on one image.
    paths.push_back(build_path("figure_view", 1.0, [](double) {
        const double latitude = glm::mix(47.45, 47.12, ease(12.5 / 20.0));
        return Pose { world(latitude, 12.72, 4400.0), world(latitude - 0.17, 12.72, 2800.0) };
    }));

    return paths;
}

bool save_benchmark_path(const BenchmarkPath& path, const std::filesystem::path& file)
{
    QJsonArray samples;

    for (const auto& sample : path.samples) {
        QJsonArray matrix;

        for (int column = 0; column < 4; ++column) {
            for (int row = 0; row < 4; ++row) {
                matrix.append(sample.camera_to_world[column][row]);
            }
        }

        samples.append(QJsonObject { { "t", sample.time_s }, { "m", matrix } });
    }

    const QJsonObject root { { "name", QString::fromStdString(path.name) }, { "field_of_view_deg", double(path.field_of_view_deg) }, { "samples", samples } };

    QFile out(QString::fromStdString(file.string()));

    if (!out.open(QIODevice::WriteOnly)) {
        return false;
    }

    return out.write(QJsonDocument(root).toJson(QJsonDocument::Compact)) > 0;
}

std::optional<BenchmarkPath> load_benchmark_path(const std::filesystem::path& file)
{
    QFile in(QString::fromStdString(file.string()));

    if (!in.open(QIODevice::ReadOnly)) {
        return std::nullopt;
    }

    const QJsonObject root = QJsonDocument::fromJson(in.readAll()).object();

    BenchmarkPath path;
    path.name = root.value("name").toString().toStdString();
    path.field_of_view_deg = float(root.value("field_of_view_deg").toDouble());

    const QJsonArray samples = root.value("samples").toArray();

    for (const auto& value : samples) {
        const QJsonObject object = value.toObject();
        const QJsonArray matrix = object.value("m").toArray();

        if (matrix.size() != 16) {
            return std::nullopt;
        }

        BenchmarkPath::Sample sample;
        sample.time_s = object.value("t").toDouble();

        for (int column = 0; column < 4; ++column) {
            for (int row = 0; row < 4; ++row) {
                sample.camera_to_world[column][row] = matrix[column * 4 + row].toDouble();
            }
        }

        path.samples.push_back(sample);
    }

    if (path.name.empty() || path.samples.empty()) {
        return std::nullopt;
    }

    return path;
}

} // namespace webgpu_engine

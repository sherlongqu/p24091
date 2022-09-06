#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "edgevision/app/command_line.hpp"
#include "edgevision/core/geometry.hpp"
#include "edgevision/core/logging.hpp"
#include "edgevision/tracker/deep_sort_tracker.hpp"

namespace {

constexpr const char* kUsage =
    "tracker_demo - replay synthetic detections through the tracker\n"
    "\n"
    "Usage: tracker_demo [options]\n"
    "  --frames N        number of frames (default 240)\n"
    "  --objects N       number of moving objects (default 4)\n"
    "  --noise PIXELS    detection jitter (default 2.0)\n"
    "  --drop-rate R     fraction of detections dropped (default 0.05)\n"
    "  --help            print this message\n";

struct SimulatedObject {
  float x = 0.0F;
  float y = 0.0F;
  float vx = 0.0F;
  float vy = 0.0F;
};

edgevision::BoundingBox box_for(const SimulatedObject& object) {
  edgevision::BoundingBox box;
  box.width = 48.0F;
  box.height = 112.0F;
  box.x = object.x - box.width * 0.5F;
  box.y = object.y - box.height * 0.5F;
  return box;
}

}  // namespace

int main(int argc, char** argv) {
  edgevision::CommandLine cli(argc, argv, kUsage);
  std::string error;
  if (!cli.validate(&error)) {
    return 0;
  }
  const std::string unknown =
      cli.first_unknown({"frames", "objects", "noise", "drop-rate", "help", "h"});
  if (!unknown.empty()) {
    std::fprintf(stderr, "unknown option '--%s'\n%s", unknown.c_str(), kUsage);
    return 1;
  }

  const int frames = cli.get_int("frames", 240);
  const int objects = cli.get_int("objects", 4);
  const double noise = cli.get_double("noise", 2.0);
  const double drop_rate = cli.get_double("drop-rate", 0.05);

  edgevision::Logger::instance().set_level(edgevision::LogLevel::kWarn);

  edgevision::TrackerConfig config;
  config.max_age = 15;
  edgevision::DeepSORTTracker tracker(config);

  std::vector<SimulatedObject> simulated;
  for (int i = 0; i < objects; ++i) {
    SimulatedObject object;
    object.x = 200.0F + static_cast<float>(i) * 130.0F;
    object.y = 300.0F + static_cast<float>(i % 3) * 40.0F;
    object.vx = (i % 2 == 0) ? 3.0F : -2.5F;
    object.vy = (i % 3 == 0) ? 1.0F : -0.5F;
    simulated.push_back(object);
  }

  unsigned int seed = 12345U;
  int reported_ids = 0;
  int switched = 0;
  std::vector<int> previous_id(static_cast<std::size_t>(objects), 0);

  for (int frame = 0; frame < frames; ++frame) {
    std::vector<edgevision::Detection> detections;
    for (int i = 0; i < objects; ++i) {
      SimulatedObject& object = simulated[static_cast<std::size_t>(i)];
      object.x += object.vx;
      object.y += object.vy;
      if (object.x < 120.0F || object.x > 1160.0F) {
        object.vx = -object.vx;
      }
      if (object.y < 160.0F || object.y > 620.0F) {
        object.vy = -object.vy;
      }

      seed = seed * 1664525U + 1013904223U;
      const double jitter_x = (static_cast<double>(seed % 1000U) / 1000.0 - 0.5) * 2.0 * noise;
      seed = seed * 1664525U + 1013904223U;
      const double jitter_y = (static_cast<double>(seed % 1000U) / 1000.0 - 0.5) * 2.0 * noise;
      seed = seed * 1664525U + 1013904223U;
      const bool dropped = static_cast<double>(seed % 1000U) / 1000.0 < drop_rate;

      if (dropped) {
        continue;
      }
      edgevision::Detection detection;
      detection.box = box_for(object);
      detection.box.x += static_cast<float>(jitter_x);
      detection.box.y += static_cast<float>(jitter_y);
      detection.score = 0.85F;
      detections.push_back(detection);
    }

    const auto tracks = tracker.update(detections);

    // Greedy one-to-one association between reported tracks and the simulated
    // objects, by IoU. Only used to detect id switches in the demo output.
    std::vector<int> assignment(tracks.size(), -1);
    std::vector<bool> used(static_cast<std::size_t>(objects), false);
    for (std::size_t t = 0; t < tracks.size(); ++t) {
      float best = 0.2F;
      int best_index = -1;
      const edgevision::BoundingBox expected_base = tracks[t].box;
      (void)expected_base;
      for (int i = 0; i < objects; ++i) {
        if (used[static_cast<std::size_t>(i)]) {
          continue;
        }
        const float overlap = edgevision::iou(tracks[t].box, box_for(simulated[static_cast<std::size_t>(i)]));
        if (overlap > best) {
          best = overlap;
          best_index = i;
        }
      }
      if (best_index < 0) {
        // Fast objects can outrun a shrinking IoU. Fall back to the nearest
        // predicted centre within one box width, which is only used to score
        // this demo and never inside the tracker itself.
        for (int i = 0; i < objects; ++i) {
          if (used[static_cast<std::size_t>(i)]) {
            continue;
          }
          const float dx = tracks[t].box.center_x() - simulated[static_cast<std::size_t>(i)].x;
          const float dy = tracks[t].box.center_y() - simulated[static_cast<std::size_t>(i)].y;
          const float distance = std::sqrt(dx * dx + dy * dy);
          if (distance < tracks[t].box.width) {
            best_index = i;
            break;
          }
        }
      }
      if (best_index >= 0) {
        used[static_cast<std::size_t>(best_index)] = true;
        assignment[t] = best_index;
      }
    }

    for (std::size_t t = 0; t < tracks.size(); ++t) {
      const int index = assignment[t];
      if (index < 0) {
        continue;
      }
      const int previous = previous_id[static_cast<std::size_t>(index)];
      if (previous != 0 && previous != tracks[t].track_id) {
        ++switched;
      }
      previous_id[static_cast<std::size_t>(index)] = tracks[t].track_id;
    }
    if (!tracks.empty()) {
      ++reported_ids;
    }
  }

  // The demo reports switches but does not fail on them: synthetic motion can
  // always produce a threshold case that no tracker would resolve perfectly.
  std::printf("objects=%d frames=%d frames_with_tracks=%d id_switches=%d\n", objects, frames,
              reported_ids, switched);
  return 0;
}

#include "edgevision/core/config.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace edgevision {
namespace {

// Only the keys we know about are accepted. A misspelt key in a hand written
// YAML file is far more likely than a deliberate extension, and a silent typo
// once cost us an afternoon: the service ran with the default 320x320 input
// while the engine expected 416x416.
void check_keys(const YAML::Node& node, const std::vector<std::string>& allowed,
                const std::string& section, std::string* error) {
  if (!node.IsMap()) {
    *error = section + " must be a mapping";
    return;
  }
  const std::set<std::string> known(allowed.begin(), allowed.end());
  for (const auto& entry : node) {
    const std::string key = entry.first.as<std::string>();
    if (known.count(key) == 0) {
      *error = "unknown key '" + key + "' in section '" + section + "'";
      return;
    }
  }
}

template <typename T>
void read_optional(const YAML::Node& parent, const char* key, T* target) {
  if (parent[key]) {
    *target = parent[key].as<T>();
  }
}

void read_model(const YAML::Node& node, ModelConfig* cfg, std::string* error) {
  check_keys(node,
             {"engine_path", "input_width", "input_height", "num_classes", "score_threshold",
              "nms_iou_threshold", "max_detections", "layout", "fp16", "workspace_mb"},
             "model", error);
  if (!error->empty()) {
    return;
  }
  read_optional(node, "engine_path", &cfg->engine_path);
  read_optional(node, "input_width", &cfg->input_width);
  read_optional(node, "input_height", &cfg->input_height);
  read_optional(node, "num_classes", &cfg->num_classes);
  read_optional(node, "score_threshold", &cfg->score_threshold);
  read_optional(node, "nms_iou_threshold", &cfg->nms_iou_threshold);
  read_optional(node, "max_detections", &cfg->max_detections);
  read_optional(node, "fp16", &cfg->fp16);
  read_optional(node, "workspace_mb", &cfg->workspace_mb);
  if (node["layout"]) {
    const std::string layout = node["layout"].as<std::string>();
    if (layout == "efficient_nms") {
      cfg->layout = OutputLayout::kEfficientNms;
    } else if (layout == "raw_yolo") {
      cfg->layout = OutputLayout::kRawYolo;
    } else {
      *error = "model.layout must be 'efficient_nms' or 'raw_yolo', got '" + layout + "'";
    }
  }
}

void read_camera(const YAML::Node& node, CameraConfig* cfg, std::string* error) {
  check_keys(node,
             {"source", "width", "height", "fps", "pixel_format", "buffer_count",
              "capture_timeout_ms"},
             "camera", error);
  if (!error->empty()) {
    return;
  }
  read_optional(node, "source", &cfg->source);
  read_optional(node, "width", &cfg->width);
  read_optional(node, "height", &cfg->height);
  read_optional(node, "fps", &cfg->fps);
  read_optional(node, "pixel_format", &cfg->pixel_format);
  read_optional(node, "buffer_count", &cfg->buffer_count);
  read_optional(node, "capture_timeout_ms", &cfg->capture_timeout_ms);
}

void read_tracker(const YAML::Node& node, TrackerConfig* cfg, std::string* error) {
  check_keys(node,
             {"high_score_threshold", "low_score_threshold", "new_track_threshold",
              "match_iou_threshold", "low_match_iou_threshold", "max_age", "n_init",
              "appearance_weight", "appearance_threshold", "enable_appearance",
              "enable_low_score_association", "max_trajectory_length"},
             "tracker", error);
  if (!error->empty()) {
    return;
  }
  read_optional(node, "high_score_threshold", &cfg->high_score_threshold);
  read_optional(node, "low_score_threshold", &cfg->low_score_threshold);
  read_optional(node, "new_track_threshold", &cfg->new_track_threshold);
  read_optional(node, "match_iou_threshold", &cfg->match_iou_threshold);
  read_optional(node, "low_match_iou_threshold", &cfg->low_match_iou_threshold);
  read_optional(node, "max_age", &cfg->max_age);
  read_optional(node, "n_init", &cfg->n_init);
  read_optional(node, "appearance_weight", &cfg->appearance_weight);
  read_optional(node, "appearance_threshold", &cfg->appearance_threshold);
  read_optional(node, "enable_appearance", &cfg->enable_appearance);
  read_optional(node, "enable_low_score_association", &cfg->enable_low_score_association);
  read_optional(node, "max_trajectory_length", &cfg->max_trajectory_length);
}

void read_runtime(const YAML::Node& node, RuntimeConfig* cfg, std::string* error) {
  check_keys(node,
             {"capture_queue_size", "inference_workers", "enable_display", "enable_recording",
              "recording_path", "recording_fps", "metrics_csv", "metrics_interval_ms",
              "run_seconds", "warmup_frames", "enable_hot_reload", "hot_reload_interval_ms"},
             "runtime", error);
  if (!error->empty()) {
    return;
  }
  read_optional(node, "capture_queue_size", &cfg->capture_queue_size);
  read_optional(node, "inference_workers", &cfg->inference_workers);
  read_optional(node, "enable_display", &cfg->enable_display);
  read_optional(node, "enable_recording", &cfg->enable_recording);
  read_optional(node, "recording_path", &cfg->recording_path);
  read_optional(node, "recording_fps", &cfg->recording_fps);
  read_optional(node, "metrics_csv", &cfg->metrics_csv);
  read_optional(node, "metrics_interval_ms", &cfg->metrics_interval_ms);
  read_optional(node, "run_seconds", &cfg->run_seconds);
  read_optional(node, "warmup_frames", &cfg->warmup_frames);
  read_optional(node, "enable_hot_reload", &cfg->enable_hot_reload);
  read_optional(node, "hot_reload_interval_ms", &cfg->hot_reload_interval_ms);
}

bool validate(const Config& cfg, std::string* error) {
  const auto fail = [error](const std::string& message) {
    *error = message;
    return false;
  };

  if (cfg.model.input_width <= 0 || cfg.model.input_height <= 0) {
    return fail("model input resolution must be positive");
  }
  if (cfg.model.num_classes <= 0) {
    return fail("model.num_classes must be positive");
  }
  if (cfg.model.score_threshold <= 0.0F || cfg.model.score_threshold >= 1.0F) {
    return fail("model.score_threshold must be in (0, 1)");
  }
  if (cfg.model.engine_path.empty()) {
    return fail("model.engine_path must not be empty");
  }
  if (cfg.camera.width <= 0 || cfg.camera.height <= 0 || cfg.camera.fps <= 0) {
    return fail("camera resolution and fps must be positive");
  }
  if (cfg.tracker.high_score_threshold <= cfg.tracker.low_score_threshold) {
    return fail("tracker.high_score_threshold must exceed tracker.low_score_threshold");
  }
  if (cfg.tracker.match_iou_threshold <= 0.0F || cfg.tracker.match_iou_threshold >= 1.0F) {
    return fail("tracker.match_iou_threshold must be in (0, 1)");
  }
  if (cfg.tracker.max_age < 1) {
    return fail("tracker.max_age must be at least 1");
  }
  if (cfg.tracker.n_init < 1) {
    return fail("tracker.n_init must be at least 1");
  }
  if (cfg.runtime.capture_queue_size < 1) {
    return fail("runtime.capture_queue_size must be at least 1");
  }
  if (cfg.runtime.inference_workers < 1) {
    return fail("runtime.inference_workers must be at least 1");
  }
  return true;
}

}  // namespace

bool parse_log_level(const std::string& name, LogLevel* level) {
  std::string lower = name;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (lower == "trace") {
    *level = LogLevel::kTrace;
  } else if (lower == "debug") {
    *level = LogLevel::kDebug;
  } else if (lower == "info") {
    *level = LogLevel::kInfo;
  } else if (lower == "warn" || lower == "warning") {
    *level = LogLevel::kWarn;
  } else if (lower == "error") {
    *level = LogLevel::kError;
  } else if (lower == "off") {
    *level = LogLevel::kOff;
  } else {
    return false;
  }
  return true;
}

bool load_config(const std::string& path, Config* config, std::string* error) {
  if (config == nullptr || error == nullptr) {
    return false;
  }
  error->clear();

  YAML::Node root;
  try {
    root = YAML::LoadFile(path);
  } catch (const YAML::Exception& e) {
    *error = "cannot read '" + path + "': " + e.what();
    return false;
  }

  if (!root.IsMap()) {
    *error = "configuration root must be a mapping";
    return false;
  }

  check_keys(root, {"model", "camera", "tracker", "runtime", "log_level", "log_file"},
             "<root>", error);
  if (!error->empty()) {
    return false;
  }

  Config parsed;
  try {
    if (root["model"]) {
      read_model(root["model"], &parsed.model, error);
    }
    if (error->empty() && root["camera"]) {
      read_camera(root["camera"], &parsed.camera, error);
    }
    if (error->empty() && root["tracker"]) {
      read_tracker(root["tracker"], &parsed.tracker, error);
    }
    if (error->empty() && root["runtime"]) {
      read_runtime(root["runtime"], &parsed.runtime, error);
    }
    if (error->empty()) {
      read_optional(root, "log_level", &parsed.log_level);
      read_optional(root, "log_file", &parsed.log_file);
    }
  } catch (const YAML::Exception& e) {
    *error = std::string("invalid value in configuration: ") + e.what();
    return false;
  }

  if (!error->empty()) {
    return false;
  }
  if (!validate(parsed, error)) {
    return false;
  }
  *config = std::move(parsed);
  return true;
}

}  // namespace edgevision

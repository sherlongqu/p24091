#pragma once

#include <string>

#include "edgevision/core/logging.hpp"

namespace edgevision {

/// The network we deploy on the Nano: YOLO-Fastest, 320x320, single class or
/// the 80 class COCO head. The post-processor needs to know which output
/// layout the TensorRT engine exposes.
enum class OutputLayout {
  kEfficientNms,  ///< num_dets/boxes/scores/classes, produced by the NMS plugin
  kRawYolo,       ///< [1, N, 5 + num_classes] with decoded xywh in input pixels
};

struct ModelConfig {
  std::string engine_path = "models/yolo_fastest.engine";
  int input_width = 320;
  int input_height = 320;
  int num_classes = 1;
  float score_threshold = 0.35F;
  float nms_iou_threshold = 0.45F;
  int max_detections = 100;
  OutputLayout layout = OutputLayout::kEfficientNms;
  bool fp16 = true;
  int workspace_mb = 256;
};

struct CameraConfig {
  std::string source = "csi://0";
  int width = 1280;
  int height = 720;
  int fps = 30;
  std::string pixel_format = "UYVY";
  int buffer_count = 4;
  int capture_timeout_ms = 1000;
};

struct TrackerConfig {
  float high_score_threshold = 0.5F;
  float low_score_threshold = 0.1F;
  float new_track_threshold = 0.6F;
  float match_iou_threshold = 0.3F;
  float low_match_iou_threshold = 0.5F;
  int max_age = 30;
  int n_init = 3;
  float appearance_weight = 0.4F;
  float appearance_threshold = 0.35F;
  bool enable_appearance = true;
  bool enable_low_score_association = true;
  int max_trajectory_length = 120;
};

struct RuntimeConfig {
  int capture_queue_size = 3;
  int inference_workers = 1;
  bool enable_display = false;
  bool enable_recording = false;
  std::string recording_path = "recordings/session.mp4";
  int recording_fps = 30;
  std::string metrics_csv;
  int metrics_interval_ms = 1000;
  double run_seconds = 0.0;
  int warmup_frames = 10;
  bool enable_hot_reload = true;
  int hot_reload_interval_ms = 2000;
};

struct Config {
  ModelConfig model;
  CameraConfig camera;
  TrackerConfig tracker;
  RuntimeConfig runtime;
  std::string log_level = "info";
  std::string log_file;
};

/// Loads a YAML configuration file. Missing keys keep their defaults; unknown
/// keys are rejected so that a typo cannot silently disable a feature.
bool load_config(const std::string& path, Config* config, std::string* error);

/// Applies the string form of a log level. Returns false for unknown names.
bool parse_log_level(const std::string& name, LogLevel* level);

}  // namespace edgevision

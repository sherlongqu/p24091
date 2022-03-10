#pragma once

#include <memory>
#include <string>

#include <opencv2/core.hpp>

#include "edgevision/core/config.hpp"
#include "edgevision/core/types.hpp"

namespace edgevision {

/// Owns the capture device and hands out frames on demand.
///
/// The concrete implementations return frames from a V4L2 device (USB camera or
/// the Nano's CSI sensor exposed through the tegra V4L2 driver) and from a
/// GStreamer pipeline. The interface keeps the rest of the pipeline agnostic of
/// where the pixels come from.
class FrameSource {
 public:
  virtual ~FrameSource() = default;

  /// Opens the device. `error` receives a human readable reason on failure.
  virtual bool open(std::string* error) = 0;
  virtual void close() = 0;

  /// Grabs the next frame. The returned matrix is a new reference to the same
  /// buffer for as long as the caller holds it.
  virtual bool next(cv::Mat* frame, std::string* error) = 0;

  /// Tears the device down and opens it again. Used after a run of failed
  /// reads, which the tegra driver produces after a suspend/resume cycle.
  virtual bool reopen(std::string* error) = 0;

  virtual int width() const = 0;
  virtual int height() const = 0;
  virtual int fps() const = 0;
  virtual std::string description() const = 0;
};

/// Creates a source from the `camera.source` URI:
///   csi://0     GStreamer nvarguscamerasrc pipeline (Jetson CSI sensor)
///   v4l2:///dev/video0  plain Video4Linux capture
///   file:///path/to.mp4  file or RTSP/GStreamer pipeline for offline testing
std::unique_ptr<FrameSource> create_frame_source(const CameraConfig& config);

}  // namespace edgevision

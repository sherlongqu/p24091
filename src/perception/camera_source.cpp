#include "edgevision/perception/camera_source.hpp"

#include <algorithm>
#include <sstream>
#include <utility>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "edgevision/core/logging.hpp"

namespace edgevision {
namespace {

bool starts_with(const std::string& value, const std::string& prefix) {
  return value.size() >= prefix.size() && value.compare(0, prefix.size(), prefix) == 0;
}

/// OpenCV expects the four character code as an integer. The config stores it
/// as a string ("MJPG", "YUYV") because that is what users type, so it is
/// validated here once rather than silently defaulting to Motion JPEG.
bool fourcc_from_string(const std::string& name, int* code) {
  if (name.size() != 4) {
    return false;
  }
  *code = cv::VideoWriter::fourcc(name[0], name[1], name[2], name[3]);
  return *code != 0;
}

/// Thin wrapper around cv::VideoCapture. Both the CSI sensor and USB cameras end
/// up here; the difference is only the pipeline string and the backend.
class OpenCvSource final : public FrameSource {
 public:
  explicit OpenCvSource(const CameraConfig& config) : config_(config) {}

  bool open(std::string* error) override {
    if (starts_with(config_.source, "csi://")) {
      if (!open_csi(error)) {
        return false;
      }
    } else if (starts_with(config_.source, "v4l2://")) {
      if (!open_v4l2(config_.source.substr(7), error)) {
        return false;
      }
    } else if (starts_with(config_.source, "file://")) {
      if (!open_file(config_.source.substr(7), error)) {
        return false;
      }
    } else {
      *error = "unsupported camera source '" + config_.source +
               "' (expected csi://, v4l2:// or file://)";
      return false;
    }

    width_ = static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_WIDTH));
    height_ = static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_HEIGHT));
    fps_ = static_cast<int>(capture_.get(cv::CAP_PROP_FPS));
    LOG_INFO("camera ready: %dx%d @ %d fps (%s)", width_, height_, fps_,
             description().c_str());
    return true;
  }

  void close() override {
    if (capture_.isOpened()) {
      capture_.release();
    }
  }

  bool next(cv::Mat* frame, std::string* error) override {
    if (!capture_.read(*frame) || frame->empty()) {
      *error = "capture read failed";
      return false;
    }
    return true;
  }

  bool reopen(std::string* error) override {
    LOG_WARN("reopening camera after read failures");
    close();
    return open(error);
  }

  int width() const override { return width_; }
  int height() const override { return height_; }
  int fps() const override { return fps_; }

  std::string description() const override {
    std::ostringstream stream;
    stream << config_.source << " " << width_ << "x" << height_ << "@" << fps_;
    return stream.str();
  }

 private:
  /// The IMX219/IMX477 sensors on the Nano only negotiate the modes they
  /// advertise, so the requested resolution and frame rate go straight into the
  /// caps filter. `appsink drop=1` is essential: without it GStreamer queues
  /// frames when the consumer stalls and the latency grows without bound.
  bool open_csi(std::string* error) {
    const std::string sensor_id =
        config_.source.size() > 6 ? config_.source.substr(6) : std::string("0");

    std::ostringstream pipeline;
    pipeline << "nvarguscamerasrc sensor-id=" << sensor_id << " ! "
             << "video/x-raw(memory:NVMM),width=" << config_.width << ",height=" << config_.height
             << ",framerate=" << config_.fps << "/1,format=NV12 ! "
             << "nvvidconv ! video/x-raw,format=BGRx ! "
             << "videoconvert ! video/x-raw,format=BGR ! "
             << "appsink drop=1 max-buffers=" << config_.buffer_count << " sync=false";

    LOG_INFO("opening CSI camera: %s", pipeline.str().c_str());
    if (!capture_.open(pipeline.str(), cv::CAP_GSTREAMER)) {
      *error = "cannot open CSI pipeline for '" + config_.source + "'";
      return false;
    }
    return true;
  }

  bool open_v4l2(const std::string& device, std::string* error) {
    int code = 0;
    if (!fourcc_from_string(config_.pixel_format, &code)) {
      *error = "camera.pixel_format must be a four character code, got '" +
               config_.pixel_format + "'";
      return false;
    }
    LOG_INFO("opening V4L2 device %s", device.c_str());
    // The backend is passed as the second argument so that OpenCV does not try
    // GStreamer first and print a misleading warning on a plain USB camera.
    if (!capture_.open(device, cv::CAP_V4L2)) {
      *error = "cannot open V4L2 device '" + device + "'";
      return false;
    }
    capture_.set(cv::CAP_PROP_FOURCC, code);
    capture_.set(cv::CAP_PROP_FRAME_WIDTH, config_.width);
    capture_.set(cv::CAP_PROP_FRAME_HEIGHT, config_.height);
    capture_.set(cv::CAP_PROP_FPS, config_.fps);
    capture_.set(cv::CAP_PROP_BUFFERSIZE, config_.buffer_count);
    return true;
  }

  bool open_file(const std::string& path, std::string* error) {
    if (!capture_.open(path)) {
      *error = "cannot open video file '" + path + "'";
      return false;
    }
    return true;
  }

  CameraConfig config_;
  cv::VideoCapture capture_;
  int width_ = 0;
  int height_ = 0;
  int fps_ = 0;
};

}  // namespace

std::unique_ptr<FrameSource> create_frame_source(const CameraConfig& config) {
  return std::unique_ptr<FrameSource>(new OpenCvSource(config));
}

}  // namespace edgevision

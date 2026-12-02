// WebRTC AGC2 离线批处理 CLI（16 kHz 单声道 float32 PCM）
//
// 只调用 WebRTC Audio Processing 的 AGC2 子模块（gain_controller2），
// 关闭 HPF / NS / AEC / AGC1 / TransientSuppression / 采集电平调整，
// 保证本实验测到的是纯 AGC 的作用。
//
// 处理粒度：10 ms 一帧（160 samples @16k），逐帧因果处理，不使用任何未来样本。
// 每条录音重建一个 APM 实例（状态复位），与部署端“每条音频从静默开始”一致；
// --continuous 则让整份 manifest 复用同一个 APM，用于对照常开设备的状态连续性。
//
// 用法：
//   agc2_cli --manifest jobs.tsv --headroom-db 8 --max-gain-db 6
//            --initial-gain-db 0 --max-gain-change-db-s 3
//            --max-output-noise-dbfs -50 [--fixed-gain-db 0] [--sample-rate 16000]
//
// manifest 每行（制表符分隔）：
//   <input.f32>  <output.f32>  <stats.csv>  [tag]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "api/audio/audio_processing.h"
#include "api/scoped_refptr.h"

namespace {

struct Args {
  std::string manifest;
  int sample_rate = 16000;
  float headroom_db = 8.0f;
  float max_gain_db = 6.0f;
  float initial_gain_db = 0.0f;
  float max_gain_change_db_per_second = 3.0f;
  float max_output_noise_level_dbfs = -50.0f;
  float fixed_gain_db = 0.0f;
  bool high_pass = false;
  bool continuous = false;
};

struct Job {
  std::string in_path;
  std::string out_path;
  std::string stats_path;
  std::string tag;
};

double RmsDbfs(const float* x, size_t n) {
  double acc = 0.0;
  for (size_t i = 0; i < n; ++i) {
    acc += static_cast<double>(x[i]) * x[i];
  }
  const double rms = std::sqrt(acc / static_cast<double>(n));
  return 20.0 * std::log10(rms + 1e-12);  // 1.0 满刻度 = 0 dBFS
}

double PeakDbfs(const float* x, size_t n) {
  double peak = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double a = std::fabs(static_cast<double>(x[i]));
    if (a > peak) peak = a;
  }
  return 20.0 * std::log10(peak + 1e-12);
}

rtc::scoped_refptr<webrtc::AudioProcessing> MakeApm(const Args& a) {
  auto apm = webrtc::AudioProcessingBuilder().Create();

  webrtc::AudioProcessing::Config cfg;
  // 只开 AGC2（自适应数字增益 + 固定数字增益 + 限幅器），其余全部关闭。
  cfg.gain_controller2.enabled = true;
  cfg.gain_controller2.adaptive_digital.enabled = true;
  cfg.gain_controller2.adaptive_digital.headroom_db = a.headroom_db;
  cfg.gain_controller2.adaptive_digital.max_gain_db = a.max_gain_db;
  cfg.gain_controller2.adaptive_digital.initial_gain_db = a.initial_gain_db;
  cfg.gain_controller2.adaptive_digital.max_gain_change_db_per_second =
      a.max_gain_change_db_per_second;
  cfg.gain_controller2.adaptive_digital.max_output_noise_level_dbfs =
      a.max_output_noise_level_dbfs;
  cfg.gain_controller2.fixed_digital.gain_db = a.fixed_gain_db;
  // AGC2 的限幅器是 gain_controller2 内部固定环节，无法单独关闭（见源码
  // gain_controller2.h / limiter.h），因此 “Limiter 开” 等价于 AGC2 开。
  cfg.gain_controller1.enabled = false;
  cfg.high_pass_filter.enabled = a.high_pass;
  cfg.noise_suppression.enabled = false;
  cfg.echo_canceller.enabled = false;
  cfg.transient_suppression.enabled = false;
  cfg.capture_level_adjustment.enabled = false;
  cfg.pre_amplifier.enabled = false;

  // APM 2.x 的 ApplyConfig 返回 void；配置校验在 audio_processing_impl 内部完成，
  // 若参数越界会被 clamp 或忽略，因此这里再回读一次确认关键字段真正生效。
  apm->ApplyConfig(cfg);
  const webrtc::AudioProcessing::Config applied = apm->GetConfig();
  const auto& ad = applied.gain_controller2.adaptive_digital;
  if (std::fabs(ad.headroom_db - a.headroom_db) > 1e-3f ||
      std::fabs(ad.max_gain_db - a.max_gain_db) > 1e-3f ||
      std::fabs(ad.max_gain_change_db_per_second -
                 a.max_gain_change_db_per_second) > 1e-3f) {
    std::cerr << "[fatal] AGC2 参数未生效: headroom=" << ad.headroom_db
              << " max_gain=" << ad.max_gain_db
              << " max_change=" << ad.max_gain_change_db_per_second << std::endl;
    std::exit(2);
  }
  if (!applied.gain_controller2.enabled) {
    std::cerr << "[fatal] AGC2 未启用" << std::endl;
    std::exit(2);
  }
  return apm;
}

bool ReadRaw(const std::string& path, std::vector<float>* out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const std::streamsize bytes = f.tellg();
  if (bytes <= 0 || bytes % 4 != 0) return false;
  f.seekg(0);
  out->resize(static_cast<size_t>(bytes) / sizeof(float));
  f.read(reinterpret_cast<char*>(out->data()), bytes);
  return static_cast<bool>(f);
}

bool WriteRaw(const std::string& path, const std::vector<float>& x) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) return false;
  f.write(reinterpret_cast<const char*>(x.data()),
          static_cast<std::streamsize>(x.size() * sizeof(float)));
  return static_cast<bool>(f);
}

// 处理一条音频；返回 0 表示成功。
int RunJob(webrtc::AudioProcessing* apm, const Job& job, const Args& a) {
  std::vector<float> in;
  if (!ReadRaw(job.in_path, &in)) {
    std::cerr << "[error] 读取失败: " << job.in_path << std::endl;
    return 3;
  }

  const size_t block = static_cast<size_t>(a.sample_rate) / 100;  // 10 ms
  std::vector<float> out(in.size(), 0.0f);
  std::vector<float> frame_in(block, 0.0f);
  std::vector<float> frame_out(block, 0.0f);

  std::ofstream stats;
  if (!job.stats_path.empty()) {
    stats.open(job.stats_path, std::ios::trunc);
    stats << "frame,time_ms,rms_in_dbfs,rms_out_dbfs,gain_db,peak_in_dbfs,"
             "peak_out_dbfs,proc_us\n";
    stats.setf(std::ios::fixed);
    stats.precision(4);
  }

  const webrtc::StreamConfig sc(a.sample_rate, 1);
  const size_t n_frames = (in.size() + block - 1) / block;
  for (size_t fi = 0; fi < n_frames; ++fi) {
    const size_t begin = fi * block;
    const size_t n = std::min(static_cast<size_t>(block), in.size() - begin);
    std::fill(frame_in.begin(), frame_in.end(), 0.0f);
    std::memcpy(frame_in.data(), in.data() + begin, n * sizeof(float));

    // 输入若含 NaN/Inf，直接判为异常样本，不做静默修补。
    bool bad = false;
    for (size_t i = 0; i < block; ++i) {
      if (!std::isfinite(frame_in[i])) { bad = true; break; }
    }
    if (bad) {
      std::cerr << "[error] 非有限样本: " << job.in_path << " frame=" << fi
                << std::endl;
      return 4;
    }

    const float* src[1] = {frame_in.data()};
    float* dst[1] = {frame_out.data()};
    const auto t0 = std::chrono::steady_clock::now();
    const int err = apm->ProcessStream(src, sc, sc, dst);
    const auto t1 = std::chrono::steady_clock::now();
    if (err != webrtc::AudioProcessing::kNoError) {
      std::cerr << "[error] ProcessStream 返回 " << err << ": " << job.in_path
                << " frame=" << fi << std::endl;
      return 5;
    }
    const double proc_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    // 尾部不足一帧时只回写有效长度
    std::memcpy(out.data() + begin, frame_out.data(), n * sizeof(float));

    if (stats.is_open()) {
      const double ri = RmsDbfs(frame_in.data(), n);
      const double ro = RmsDbfs(frame_out.data(), n);
      stats << fi << ',' << (fi * 10) << ',' << ri << ',' << ro << ','
            << (ro - ri) << ',' << PeakDbfs(frame_in.data(), n) << ','
            << PeakDbfs(frame_out.data(), n) << ',' << proc_us << '\n';
    }
  }

  if (!WriteRaw(job.out_path, out)) {
    std::cerr << "[error] 写出失败: " << job.out_path << std::endl;
    return 6;
  }
  return 0;
}

std::vector<Job> LoadManifest(const std::string& path) {
  std::vector<Job> jobs;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    Job j;
    std::istringstream ss(line);
    if (!std::getline(ss, j.in_path, '\t')) continue;
    std::getline(ss, j.out_path, '\t');
    std::getline(ss, j.stats_path, '\t');
    std::getline(ss, j.tag);
    if (j.out_path.empty()) continue;
    jobs.push_back(j);
  }
  return jobs;
}

void Usage() {
  std::cerr
      << "usage: agc2_cli --manifest jobs.tsv [--sample-rate 16000]\n"
         "                [--headroom-db 8] [--max-gain-db 6]\n"
         "                [--initial-gain-db 0] [--max-gain-change-db-s 3]\n"
         "                [--max-output-noise-dbfs -50] [--fixed-gain-db 0]\n"
         "                [--high-pass] [--continuous]\n";
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "缺少参数值: " << name << std::endl;
        std::exit(1);
      }
      return argv[++i];
    };
    if (k == "--manifest") a.manifest = next("--manifest");
    else if (k == "--sample-rate") a.sample_rate = std::stoi(next("--sample-rate"));
    else if (k == "--headroom-db") a.headroom_db = std::stof(next("--headroom-db"));
    else if (k == "--max-gain-db") a.max_gain_db = std::stof(next("--max-gain-db"));
    else if (k == "--initial-gain-db") a.initial_gain_db = std::stof(next("--initial-gain-db"));
    else if (k == "--max-gain-change-db-s") a.max_gain_change_db_per_second = std::stof(next("--max-gain-change-db-s"));
    else if (k == "--max-output-noise-dbfs") a.max_output_noise_level_dbfs = std::stof(next("--max-output-noise-dbfs"));
    else if (k == "--fixed-gain-db") a.fixed_gain_db = std::stof(next("--fixed-gain-db"));
    else if (k == "--high-pass") a.high_pass = true;
    else if (k == "--continuous") a.continuous = true;
    else if (k == "-h" || k == "--help") { Usage(); return 0; }
    else { std::cerr << "未知参数: " << k << "\n"; Usage(); return 1; }
  }
  if (a.manifest.empty()) { Usage(); return 1; }

  const std::vector<Job> jobs = LoadManifest(a.manifest);
  if (jobs.empty()) { std::cerr << "manifest 为空" << std::endl; return 1; }

  int failures = 0;
  if (a.continuous) {
    auto apm = MakeApm(a);
    for (const auto& j : jobs) {
      if (RunJob(apm.get(), j, a) != 0) ++failures;
    }
  } else {
    for (const auto& j : jobs) {
      auto apm = MakeApm(a);  // 每条音频重建 → AGC 状态完全复位
      if (RunJob(apm.get(), j, a) != 0) ++failures;
    }
  }
  std::cout << "done: jobs=" << jobs.size() << " failures=" << failures
            << std::endl;
  return failures == 0 ? 0 : 1;
}

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 *
 * MODIFIED from executorch/examples/models/llama/main.cpp (release/1.5):
 * added a --serve mode that keeps the model loaded and reads one prompt-file
 * path per line from stdin, printing <<ET_READY>> / <<ET_DONE>> / <<ET_ERROR>>
 * markers. The event-tracer (ETDump) code was removed for simplicity.
 */

#include <executorch/examples/models/llama/runner/runner.h>
#include <gflags/gflags.h>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if defined(ET_USE_THREADPOOL)
#include <executorch/extension/threadpool/cpuinfo_utils.h>
#include <executorch/extension/threadpool/threadpool.h>
#endif

DEFINE_string(model_path, "llama2.pte", "Model serialized in flatbuffer format.");
DEFINE_string(data_paths, "", "Data files for the model, comma separated.");
DEFINE_string(tokenizer_path, "tokenizer.bin", "Tokenizer stuff.");
DEFINE_string(prompt, "The answer to the ultimate question is", "Prompt.");
DEFINE_string(prompt_file, "", "Optional path to a file containing the prompt.");
DEFINE_double(temperature, 0.8f, "Temperature; 0 = greedy.");
DEFINE_int32(seq_len, 128, "DEPRECATED: use max_new_tokens.");
DEFINE_int32(max_new_tokens, -1, "Total number of tokens to generate.");
DEFINE_int32(cpu_threads, -1, "Number of CPU threads; -1 = heuristic.");
DEFINE_int32(num_bos, 0, "Number of BOS tokens to prepend.");
DEFINE_int32(num_eos, 0, "Number of EOS tokens to append.");
DEFINE_bool(warmup, false, "Whether to run a warmup run.");
DEFINE_bool(ignore_eos, false, "Ignore EOS and generate until max_new_tokens.");
DEFINE_string(method_name, "forward", "Method name to execute.");
DEFINE_bool(serve, false,
            "Keep the model loaded. Read one prompt-file path per line from stdin.");

std::vector<std::string> parseStringList(const std::string& input) {
  std::vector<std::string> result;
  if (input.empty()) {
    return result;
  }
  std::stringstream ss(input);
  std::string item;
  while (std::getline(ss, item, ',')) {
    item.erase(0, item.find_first_not_of(" \t"));
    item.erase(item.find_last_not_of(" \t") + 1);
    if (!item.empty()) {
      result.push_back(item);
    }
  }
  return result;
}

bool readFileToString(const std::string& path, std::string& out) {
  std::ifstream file(path, std::ios::in | std::ios::binary);
  if (!file) {
    return false;
  }
  std::ostringstream ss;
  ss << file.rdbuf();
  out = ss.str();
  return true;
}

int32_t main(int32_t argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);

  const char* model_path = FLAGS_model_path.c_str();
  std::vector<std::string> data_paths = parseStringList(FLAGS_data_paths);
  const char* tokenizer_path = FLAGS_tokenizer_path.c_str();

  std::string prompt_storage;
  const char* prompt = FLAGS_prompt.c_str();
  if (!FLAGS_prompt_file.empty()) {
    if (!readFileToString(FLAGS_prompt_file, prompt_storage)) {
      ET_LOG(Error, "Failed to read prompt file at path: %s",
             FLAGS_prompt_file.c_str());
      return 1;
    }
    prompt = prompt_storage.c_str();
  }

  float temperature = FLAGS_temperature;
  int32_t seq_len = FLAGS_seq_len;
  int32_t cpu_threads = FLAGS_cpu_threads;
  bool warmup = FLAGS_warmup;

#if defined(ET_USE_THREADPOOL)
  uint32_t num_performant_cores = cpu_threads == -1
      ? ::executorch::extension::cpuinfo::get_num_performant_cores()
      : static_cast<uint32_t>(cpu_threads);
  ET_LOG(Info, "Resetting threadpool with num threads = %d", num_performant_cores);
  if (num_performant_cores > 0) {
    ::executorch::extension::threadpool::get_threadpool()
        ->_unsafe_reset_threadpool(num_performant_cores);
  }
#endif

  std::unique_ptr<::executorch::extension::llm::TextLLMRunner> runner =
      example::create_llama_runner(
          model_path, tokenizer_path, data_paths, temperature, nullptr,
          FLAGS_method_name);

  if (runner == nullptr) {
    ET_LOG(Error, "Failed to create llama runner");
    return 1;
  }

  if (warmup) {
    int32_t warmup_max_new_tokens =
        FLAGS_max_new_tokens != -1 ? FLAGS_max_new_tokens : seq_len;
    auto error = runner->warmup(prompt, warmup_max_new_tokens);
    if (error != executorch::runtime::Error::Ok) {
      ET_LOG(Error, "Failed to warmup llama runner");
      return 1;
    }
  }

  executorch::extension::llm::GenerationConfig config{};
  config.temperature = temperature;
  config.ignore_eos = FLAGS_ignore_eos;
  config.num_bos = FLAGS_num_bos;
  config.num_eos = FLAGS_num_eos;
  if (FLAGS_max_new_tokens != -1) {
    config.max_new_tokens = FLAGS_max_new_tokens;
  } else {
    config.seq_len = seq_len;
  }

  if (FLAGS_serve) {
    std::printf("<<ET_READY>>\n");
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) {
        continue;
      }
      if (line == "quit") {
        break;
      }
      std::string p;
      if (!readFileToString(line, p)) {
        std::printf("\n<<ET_ERROR>>\n");
        std::fflush(stdout);
        continue;
      }
      runner->reset();
      auto err = runner->generate(p, config);
      std::fflush(stdout);
      if (err == executorch::runtime::Error::Ok) {
        std::printf("\n<<ET_DONE>>\n");
      } else {
        std::printf("\n<<ET_ERROR>>\n");
      }
      std::fflush(stdout);
    }
    return 0;
  }

  auto error = runner->generate(prompt, config);
  if (error != executorch::runtime::Error::Ok) {
    ET_LOG(Error, "Failed to run llama runner");
    return 1;
  }
  return 0;
}

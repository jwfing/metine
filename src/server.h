#pragma once
#include <cstdint>
#include <map>
#include <string>

int serve(const std::map<std::string, std::string> &models, const std::string &first, uint32_t ctx, int port, double cache_gb, const std::string &dspark,
          const std::string &dspine);

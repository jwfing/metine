#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Null;
    bool b = false;
    bool is_int = false;
    int64_t i = 0;
    double d = 0;
    std::string s;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    const Json *find(std::string_view key) const;
    const Json &at(std::string_view key) const;
    int64_t as_int() const;
    double as_double() const;
    const std::string &as_string() const;
};

Json json_parse(std::string_view text);
Json json_parse_file(const std::string &path);
std::string json_dump(const Json &j, bool compact, bool sort_keys);

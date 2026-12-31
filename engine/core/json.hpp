#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "engine/core/error.hpp"

namespace aurel {

struct JsonLimits {
    size_t max_input_bytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB default
    size_t max_depth = 64;
    size_t max_string_bytes = 4ULL * 1024ULL * 1024ULL;
    size_t max_container_elements = 1000000;
};

class JsonValue {
public:
    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue>;
    using Storage = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;

    JsonValue() : value_(nullptr) {}
    JsonValue(std::nullptr_t) : value_(nullptr) {}
    JsonValue(bool b) : value_(b) {}
    JsonValue(int64_t i) : value_(i) {}
    JsonValue(double d) : value_(d) {}
    JsonValue(const char* s) : value_(s != nullptr ? Storage(std::string(s)) : Storage(nullptr)) {}
    JsonValue(std::string s) : value_(std::move(s)) {}
    JsonValue(Array a) : value_(std::move(a)) {}
    JsonValue(Object o) : value_(std::move(o)) {}

    bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(value_); }
    bool is_bool() const noexcept { return std::holds_alternative<bool>(value_); }
    bool is_int() const noexcept { return std::holds_alternative<int64_t>(value_); }
    bool is_double() const noexcept { return std::holds_alternative<double>(value_); }
    bool is_number() const noexcept { return is_int() || is_double(); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(value_); }
    bool is_array() const noexcept { return std::holds_alternative<Array>(value_); }
    bool is_object() const noexcept { return std::holds_alternative<Object>(value_); }

    bool as_bool() const;
    int64_t as_int64() const;
    double as_double() const;
    const std::string& as_string() const;
    const Array& as_array() const;
    const Object& as_object() const;

    bool contains(const std::string& key) const;
    const JsonValue& at(const std::string& key) const;

private:
    Storage value_;
};

JsonValue parse_json(std::string_view input, const JsonLimits& limits = {});

} // namespace aurel

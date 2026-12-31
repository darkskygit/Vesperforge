#pragma once

#include <mlx/device.h>

#include <cstdlib>
#include <optional>
#include <string>

namespace vf::testing {

struct ScopedEnvVar {
    std::string name;
    std::optional<std::string> prev;

    ScopedEnvVar(const char* key, const char* value) : name(key) {
        if (const char* cur = std::getenv(key)) {
            prev = std::string(cur);
        }
        if (value) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ~ScopedEnvVar() {
        if (prev) {
            setenv(name.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
};

struct ScopedDefaultDevice {
    mlx::core::Device prev;

    explicit ScopedDefaultDevice(mlx::core::Device target) : prev(mlx::core::default_device()) {
        mlx::core::set_default_device(target);
    }

    ~ScopedDefaultDevice() {
        mlx::core::set_default_device(prev);
    }

    ScopedDefaultDevice(const ScopedDefaultDevice&) = delete;
    ScopedDefaultDevice& operator=(const ScopedDefaultDevice&) = delete;
};

}  // namespace vf::testing

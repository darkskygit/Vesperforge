#pragma once

// Process-wide results of one-time device probes. A probe checks that a kernel launches and
// matches its reference on the running GPU, so its result holds for every thread. The model
// loads and prewarms on one thread, and a request may run on another, so a request must see
// the verdicts of the load without probing again. Request statistics stay per thread.

#include <map>
#include <mutex>
#include <optional>

namespace vf {

template <class Key, class Value>
class DeviceVerdicts {
public:
    // The verdict for `key`. The first call runs `probe` under the lock and keeps its result.
    template <class Probe>
    Value get(const Key& key, Probe&& probe) {
        const std::lock_guard lock(mutex_);
        if (const auto it = table_.find(key); it != table_.end()) {
            return it->second;
        }
        const Value value = probe();
        table_.emplace(key, value);
        return value;
    }

    // The verdict for `key` if a probe already ran. Never probes.
    std::optional<Value> find(const Key& key) {
        const std::lock_guard lock(mutex_);
        const auto it = table_.find(key);
        return it == table_.end() ? std::nullopt : std::optional<Value>(it->second);
    }

private:
    std::mutex mutex_;
    std::map<Key, Value> table_;
};

} // namespace vf

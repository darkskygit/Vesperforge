#pragma once

#include <mlx/stream.h>

#include <exception>
#include <string_view>

namespace vf {

// MLX's get_streams() returns streams created on every thread, while
// synchronize(Stream) only accepts streams owned by the calling thread.
// Drain all streams owned by the current thread plus its default stream,
// skipping foreign-thread streams and propagating any real backend error.
inline void sync_current_thread_streams() {
    for (const auto& stream : mlx::core::get_streams()) {
        try {
            mlx::core::synchronize(stream);
        } catch (const std::exception& e) {
            if (std::string_view(e.what()).find("in current thread") == std::string_view::npos) {
                throw;
            }
        }
    }
    mlx::core::synchronize();
}

}  // namespace vf

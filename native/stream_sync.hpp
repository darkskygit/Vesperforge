#pragma once

#include <mlx/backend/metal/device.h>
#include <mlx/mlx.h>

#include <exception>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf {

namespace stream_sync {

using Queue = NS::SharedPtr<MTL::CommandQueue>;
using Buffer = NS::SharedPtr<MTL::CommandBuffer>;

struct Registry {
    // A snapshot excludes submissions that start later and includes submissions
    // in progress when the barrier starts. GPU waits run outside both locks.
    std::shared_mutex submissions;
    std::mutex mutex;
    std::unordered_map<int, Queue> queues;
    std::vector<Queue> retired_unfenced;
    size_t retired_removed = 0;
    std::exception_ptr exit_error;
};

inline Registry& registry() {
    static auto* state = new Registry;
    return *state;
}

inline Buffer enqueue_fence(const Queue& queue) {
    auto buffer = NS::RetainPtr(queue->commandBuffer());
    if (!buffer) {
        throw std::runtime_error("Could not enqueue a Metal stream fence");
    }
    buffer->commit();
    return buffer;
}

inline void wait_fence(const Buffer& buffer) {
    buffer->waitUntilCompleted();
    if (buffer->status() != MTL::CommandBufferStatusCompleted) {
        throw std::runtime_error("Metal stream fence failed");
    }
}

inline void sync_queues(const std::vector<Queue>& queues) {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    std::vector<Buffer> fences;
    fences.reserve(queues.size());
    for (const auto& queue : queues) {
        fences.push_back(enqueue_fence(queue));
    }
    for (const auto& fence : fences) {
        wait_fence(fence);
    }
}

class ThreadQueues {
public:
    void track(mlx::core::Stream stream) {
        if (queues_.contains(stream.index)) {
            return;
        }
        if (stream.device == mlx::core::Device::cpu) {
            queues_.emplace(stream.index, std::pair{stream, Queue{}});
            return;
        }
        auto& encoder = mlx::core::metal::get_command_encoder(stream);
        auto queue = NS::RetainPtr(encoder.get_command_buffer()->commandQueue());
        auto& state = registry();
        std::lock_guard lock(state.mutex);
        state.queues.emplace(stream.index, queue);
        queues_.emplace(stream.index, std::pair{stream, std::move(queue)});
    }

    void synchronize() const {
        std::exception_ptr error;
        for (const auto& [id, entry] : queues_) {
            try {
                mlx::core::synchronize(entry.first);
            } catch (...) {
                if (!error) {
                    error = std::current_exception();
                }
            }
        }
        if (error) {
            std::rethrow_exception(error);
        }
    }

    void retire(bool owner_alive = true) {
        if (retired_) {
            return;
        }
        std::exception_ptr error;
        try {
            if (owner_alive) {
                if (auto stream = mlx::core::peek_default_stream(mlx::core::Device::gpu)) {
                    track(*stream);
                }
            }
        } catch (...) {
            error = std::current_exception();
        }
        std::vector<Queue> queues;
        for (const auto& [id, entry] : queues_) {
            if (entry.second) {
                queues.push_back(entry.second);
            }
        }
        bool fenced = false;
        try {
            sync_queues(queues);
            fenced = true;
        } catch (...) {
            if (!error) {
                error = std::current_exception();
            }
        }
        auto& state = registry();
        std::lock_guard lock(state.mutex);
        if (!fenced) {
            state.retired_unfenced.insert(state.retired_unfenced.end(), queues.begin(), queues.end());
        }
        for (const auto& [id, entry] : queues_) {
            state.queues.erase(id);
        }
        if (error) {
            state.exit_error = error;
        }
        queues_.clear();
        retired_ = true;
    }

    ~ThreadQueues() {
        try {
            // MLX can destroy its thread-local encoder before this destructor.
            // The registry retains the Metal queues independently.
            retire(false);
        } catch (...) {
            auto& state = registry();
            std::lock_guard lock(state.mutex);
            state.exit_error = std::current_exception();
        }
    }

private:
    std::unordered_map<int, std::pair<mlx::core::Stream, Queue>> queues_;
    bool retired_ = false;
};

inline ThreadQueues& thread_queues() {
    thread_local ThreadQueues queues;
    return queues;
}

}  // namespace stream_sync

inline void track_default_gpu_stream() {
    if (mlx::core::default_device() == mlx::core::Device::gpu) {
        auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
        stream_sync::thread_queues().track(stream);
    }
}

inline void set_default_device(mlx::core::Device device) {
    mlx::core::set_default_device(device);
    stream_sync::thread_queues().track(mlx::core::default_stream(device));
}

inline mlx::core::Stream new_stream(mlx::core::Device device) {
    auto stream = mlx::core::new_stream(device);
    stream_sync::thread_queues().track(stream);
    return stream;
}

// MLX commits each stream it uses before async_eval returns. Track the
// implicit default on the owner so foreign threads can fence that queue.
template <typename... Args>
void async_eval(Args&&... args) {
    auto& state = stream_sync::registry();
    std::shared_lock submission(state.submissions);
    mlx::core::async_eval(std::forward<Args>(args)...);
    if (auto stream = mlx::core::peek_default_stream(mlx::core::Device::gpu)) {
        stream_sync::thread_queues().track(*stream);
    }
}

inline void async_eval(std::vector<mlx::core::array> outputs) {
    async_eval<std::vector<mlx::core::array>>(std::move(outputs));
}

inline void sync_current_thread_streams() {
    auto& queues = stream_sync::thread_queues();
    if (auto stream = mlx::core::peek_default_stream(mlx::core::Device::gpu)) {
        queues.track(*stream);
    }
    if (auto stream = mlx::core::peek_default_stream(mlx::core::Device::cpu)) {
        queues.track(*stream);
    }
    queues.synchronize();
}

inline void sync_all_streams() {
    std::exception_ptr local_error;
    try {
        sync_current_thread_streams();
    } catch (...) {
        local_error = std::current_exception();
    }
    auto& state = stream_sync::registry();
    std::vector<stream_sync::Queue> queues;
    size_t retired_end;
    std::exception_ptr exit_error;
    {
        std::unique_lock submissions(state.submissions);
        std::lock_guard lock(state.mutex);
        queues.reserve(state.queues.size() + state.retired_unfenced.size());
        for (const auto& [id, queue] : state.queues) {
            queues.push_back(queue);
        }
        queues.insert(queues.end(), state.retired_unfenced.begin(), state.retired_unfenced.end());
        retired_end = state.retired_removed + state.retired_unfenced.size();
        exit_error = state.exit_error;
    }
    stream_sync::sync_queues(queues);
    {
        std::lock_guard lock(state.mutex);
        // Another caller may have already drained a prefix of this snapshot.
        if (retired_end > state.retired_removed) {
            const auto count = retired_end - state.retired_removed;
            state.retired_unfenced.erase(state.retired_unfenced.begin(), state.retired_unfenced.begin() + count);
            state.retired_removed = retired_end;
        }
        if (state.exit_error == exit_error) {
            state.exit_error = nullptr;
        }
    }
    if (local_error) {
        std::rethrow_exception(local_error);
    }
    if (exit_error) {
        std::rethrow_exception(exit_error);
    }
}

inline void clear_thread_streams() {
    try {
        sync_current_thread_streams();
    } catch (...) {
        auto& state = stream_sync::registry();
        std::lock_guard lock(state.mutex);
        state.exit_error = std::current_exception();
    }
    stream_sync::thread_queues().retire();
    mlx::core::clear_streams();
}

}  // namespace vf

// clang++ -std=c++20 -I"$MLX_ROOT/include" -I"$MLX_ROOT/include/metal_cpp" \
//   -Inative tests/native_stream_sync.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//   -lmlx -lobjc -framework Foundation -framework Metal -o /tmp/native_stream_sync

#include "stream_sync.hpp"

#include <future>
#include <iostream>
#include <thread>

namespace mx = mlx::core;

int main() {
    std::promise<std::vector<mx::array>> submitted;
    auto output = submitted.get_future();
    std::promise<void> release;
    std::jthread worker([&] {
        try {
            const auto stream = vf::new_stream(mx::Device::gpu);
            vf::set_default_device(mx::Device::gpu);
            auto input = mx::arange(0, 256, mx::float32, stream);
            auto result = mx::sum(mx::multiply(input, input, stream), false, stream);
            auto default_output = mx::arange(0, 256, mx::float32) + 1.0f;
            vf::async_eval(result, default_output);
            submitted.set_value({std::move(result), std::move(default_output)});
        } catch (...) {
            submitted.set_exception(std::current_exception());
        }
        release.get_future().wait();
    });
    try {
        auto results = output.get();
        auto& state = vf::stream_sync::registry();
        {
            std::lock_guard lock(state.mutex);
            if (state.queues.size() != 2) {
                throw std::runtime_error("The worker did not register both Metal queues");
            }
        }
        vf::sync_all_streams();
        if (!results[0].is_available() || !results[1].is_available()
            || results[0].item<float>() != 5559680.0f
            || results[1].data<float>()[255] != 256.0f) {
            throw std::runtime_error("The cross-thread fence left GPU work outstanding");
        }
        release.set_value();
        worker.join();
        std::lock_guard lock(state.mutex);
        if (!state.queues.empty() || state.exit_error) {
            throw std::runtime_error("The worker did not retire its Metal queues");
        }
        std::cout << "Cross-thread Metal fences drained the explicit and default streams\n";
    } catch (const std::exception& error) {
        if (worker.joinable()) {
            release.set_value();
        }
        std::cerr << error.what() << '\n';
        return 1;
    }
}

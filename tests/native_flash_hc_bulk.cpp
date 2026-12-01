#include "flash_hc_bulk.hpp"

#include <iostream>

int main() {
    try {
        vf::mx::set_default_device(vf::mx::Device::gpu);
        const bool exact = vf::flash_hc_bulk::exact_probe(vf::mx::new_stream(vf::mx::Device::gpu));
        std::cout << "{\"norm_residual_and_next_norm_bitwise\":" << (exact ? "true" : "false")
                  << ",\"rows\":1024,\"weight_dtypes\":2}\n";
        return exact ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

#include "flash_prefill_moe.hpp"

#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    const std::string_view mode(argv[1]);
    try {
        if (mode == "--check-headers") {
            vf::mx::set_default_device(vf::mx::Device::cpu);
            const auto source = vf::flash_prefill_moe::metal_header();
            const bool ready = source.find("struct BaseNAXFrag") != std::string::npos &&
                               source.find("void gather_db") != std::string::npos &&
                               source.find("#include \"mlx/") == std::string::npos;
            std::cout << "{\"header_ready\":" << (ready ? "true" : "false") << "}\n";
            return ready ? 0 : 1;
        }
        if (mode == "--verify") {
            vf::mx::set_default_device(vf::mx::Device::gpu);
            const bool exact = vf::mx::metal::is_nax_available() &&
                vf::flash_prefill_moe::exact_probe(vf::mx::new_stream(vf::mx::Device::gpu));
            std::cout << "{\"split_gate_up_bits_exact\":" << (exact ? "true" : "false")
                      << ",\"routed_rows\":301}\n";
            return exact ? 0 : 1;
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 2;
}

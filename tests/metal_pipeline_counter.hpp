#pragma once

// Records the name of every Metal compute pipeline this process builds, so a test can assert
// that a step reuses compiled pipelines without reading a clock.

#include <mutex>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

extern "C" void* MTLCreateSystemDefaultDevice(void);

namespace pipeline_counter {

inline std::mutex mutex;
inline std::vector<std::string> built;
inline IMP from_function = nullptr;
inline IMP from_descriptor = nullptr;

inline void record(id function) {
    const auto name = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(function, sel_registerName("name"));
    const std::lock_guard lock(mutex);
    built.emplace_back(reinterpret_cast<const char* (*)(id, SEL)>(objc_msgSend)(name, sel_registerName("UTF8String")));
}

inline id build_from_function(id device, SEL selector, id function, id* error) {
    record(function);
    return reinterpret_cast<id (*)(id, SEL, id, id*)>(from_function)(device, selector, function, error);
}

inline id build_from_descriptor(id device, SEL selector, id descriptor, unsigned long options,
                                void* reflection, id* error) {
    record(reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(descriptor, sel_registerName("computeFunction")));
    return reinterpret_cast<id (*)(id, SEL, id, unsigned long, void*, id*)>(from_descriptor)(
        device, selector, descriptor, options, reflection, error);
}

inline IMP replace(Class type, const char* name, IMP replacement) {
    const auto selector = sel_registerName(name);
    const auto method = class_getInstanceMethod(type, selector);
    if (!method) {
        throw std::runtime_error(std::string("Metal device lacks ") + name);
    }
    const auto previous = method_getImplementation(method);
    if (!class_addMethod(type, selector, replacement, method_getTypeEncoding(method))) {
        method_setImplementation(method, replacement);
    }
    return previous;
}

// Call before the first kernel runs. A second call has no effect.
inline void install() {
    if (from_function) {
        return;
    }
    const auto device = static_cast<id>(MTLCreateSystemDefaultDevice());
    const auto type = object_getClass(device);
    from_function = replace(type, "newComputePipelineStateWithFunction:error:",
                            reinterpret_cast<IMP>(build_from_function));
    from_descriptor = replace(type, "newComputePipelineStateWithDescriptor:options:reflection:error:",
                              reinterpret_cast<IMP>(build_from_descriptor));
}

// Names of the pipelines built since the last call.
inline std::vector<std::string> take() {
    const std::lock_guard lock(mutex);
    return std::exchange(built, {});
}

} // namespace pipeline_counter

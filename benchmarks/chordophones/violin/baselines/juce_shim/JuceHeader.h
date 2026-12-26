// Minimal non-GUI header shim to compile UNMODIFIED upstream
// benchmarks/_upstream/EfficientBowedString/RealTimeImpl/EfficientBowedString/Source/ModalStiffStringProcessor.cpp
// directly in headless CLI mode without JUCE GUI/VST dependencies.
#pragma once
#include <atomic>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace juce {
template <typename T>
struct MathConstants {
    static constexpr T pi = static_cast<T>(3.14159265358979323846);
};
using String = std::string;
} // namespace juce

#ifndef jassertfalse
#define jassertfalse ((void)0)
#endif

#ifndef JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR
#define JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(ClassName) \
    ClassName(const ClassName&) = delete; \
    ClassName& operator=(const ClassName&) = delete;
#endif

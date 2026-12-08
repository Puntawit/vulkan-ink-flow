#include "compare_display.hpp"
#include "wob_projection.hpp"
#include "../shaders/wob_layout.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>

namespace {

// Five-by-seven glyph rows for the window labels.
constexpr std::string_view glyphs = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-+,.:/=";
constexpr uint8_t font[][7] = {
    {14,17,17,31,17,17,17}, {30,17,17,30,17,17,30}, {14,17,16,16,16,17,14},
    {30,17,17,17,17,17,30}, {31,16,16,30,16,16,31}, {31,16,16,30,16,16,16},
    {14,17,16,23,17,17,15}, {17,17,17,31,17,17,17}, {14,4,4,4,4,4,14},
    {7,2,2,2,18,18,12}, {17,18,20,24,20,18,17}, {16,16,16,16,16,16,31},
    {17,27,21,21,17,17,17}, {17,25,21,19,17,17,17}, {14,17,17,17,17,17,14},
    {30,17,17,30,16,16,16}, {14,17,17,17,21,18,13}, {30,17,17,30,20,18,17},
    {15,16,16,14,1,1,30}, {31,4,4,4,4,4,4}, {17,17,17,17,17,17,14},
    {17,17,17,17,17,10,4}, {17,17,17,21,21,21,10}, {17,17,10,4,10,17,17},
    {17,17,10,4,4,4,4}, {31,1,2,4,8,16,31}, {14,17,19,21,25,17,14},
    {4,12,4,4,4,4,14}, {14,17,1,2,4,8,31}, {30,1,1,14,1,1,30},
    {2,6,10,18,31,2,2}, {31,16,16,30,1,1,30}, {14,16,16,30,17,17,14},
    {31,1,2,4,8,8,8}, {14,17,17,14,17,17,14}, {14,17,17,15,1,1,14},
    {0,0,0,31,0,0,0}, {0,4,4,31,4,4,0}, {0,0,0,0,0,4,8},
    {0,0,0,0,0,0,4}, {0,0,4,0,0,4,0}, {1,1,2,4,8,16,16}, {0,0,31,0,31,0,0},
};
static_assert(std::size(font) == glyphs.size());

uint32_t pixel(uint32_t rgb, bool bgra) {
    const uint32_t reversed = ((rgb & 0xff) << 16) | (rgb & 0xff00) | (rgb >> 16);
    return 0xff000000 | (bgra ? rgb : reversed);
}

std::string countText(unsigned count) {
    std::string text = std::to_string(count);
    if (text.size() > 3) {
        text.insert(text.size() - 3, ",");
    }
    return text;
}

void textAt(uint32_t* pixels, VkExtent2D extent, std::string_view text, int center, int top,
            int scale, uint32_t color) {
    int left = center - (6 * int(text.size()) - 1) * scale / 2;
    for (char letter : text) {
        const size_t glyph = glyphs.find(letter);
        if (glyph != std::string_view::npos) {
            for (int y = 0; y < 7 * scale; ++y) {
                const int row = top + y;
                if (row < 0 || row >= int(extent.height)) {
                    continue;
                }
                const uint8_t bits = font[glyph][y / scale];
                for (int x = 0; x < 5 * scale; ++x) {
                    const int col = left + x;
                    if (col >= 0 && col < int(extent.width) && ((bits >> (4 - x / scale)) & 1)) {
                        pixels[size_t(row) * extent.width + col] = color;
                    }
                }
            }
        }
        left += 6 * scale;
    }
}

} // namespace

CompareDisplay::~CompareDisplay() {
    vkDestroyBuffer(context.device, canvas, nullptr);
    vkFreeMemory(context.device, memory, nullptr);
}

void CompareDisplay::initialize(VkExtent2D imageExtent, bool imageBgra, unsigned simulationGrid) {
    extent = imageExtent;
    bgra = imageBgra;
    grid = simulationGrid;
    const uint32_t column = extent.width / regions.size();
    scale = std::clamp(std::min(column / 150, extent.height / 170), 1u, 3u);
    const uint32_t labelSpace = (grid > 64 ? 80 : 55) * scale;
    const uint32_t gutter = std::min(8 * scale, column / 3);
    const uint32_t side = std::max(1u, std::min(column - gutter, extent.height > labelSpace ?
        extent.height - labelSpace : extent.height));
    const int top = (extent.height - side) / 2;
    for (unsigned i = 0; i < regions.size(); ++i) {
        const int center = static_cast<int>(extent.width * (2 * i + 1) / 6);
        regions[i] = {{std::max(0, center - int(side / 2)), top}, {side, side}};
    }

    const VkDeviceSize bytes = VkDeviceSize(extent.width) * extent.height * sizeof(uint32_t);
    VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer.size = bytes;
    buffer.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    check(vkCreateBuffer(context.device, &buffer, nullptr, &canvas), "Create comparison labels buffer");
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(context.device, canvas, &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = findMemoryType(context.gpu, requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    check(vkAllocateMemory(context.device, &allocation, nullptr, &memory), "Allocate comparison labels");
    check(vkBindBufferMemory(context.device, canvas, memory, 0), "Bind comparison labels");
}

void CompareDisplay::drawLabels(CompareJacobiSetting jacobi) {
    const std::string settings[]{
        countText(jacobi.iterations) + " ITERATIONS", countText(WOB_PATHS_64) + " PATHS",
        countText(WobProjection::hybridPaths) + " PATHS + " + countText(compareCleanupSweeps) + " SWEEPS"
    };
    constexpr std::string_view titles[]{"A / JACOBI", "B / UNIFORM WOB", "HYBRID / WOB + JACOBI"};
    constexpr uint32_t accents[]{0x83d9fc, 0xbed2fe, 0x80f3cc};
    void* mapped = nullptr;
    check(vkMapMemory(context.device, memory, 0, VK_WHOLE_SIZE, 0, &mapped), "Map comparison labels");
    auto* pixels = static_cast<uint32_t*>(mapped);
    const uint32_t secondary = pixel(0xaebfd7, bgra);
    std::fill_n(pixels, size_t(extent.width) * extent.height, pixel(0x101a2b, bgra));
    const bool hasPresets = grid > 64;
    const int top = regions.front().offset.y;
    const int side = regions.front().extent.width;
    const int firstLabel = hasPresets ? 34 : 23;
    for (unsigned i = 0; i < regions.size(); ++i) {
        const int center = regions[i].offset.x + side / 2;
        textAt(pixels, extent, titles[i], center, top - firstLabel * int(scale), scale, pixel(accents[i], bgra));
        textAt(pixels, extent, settings[i], center, top - (firstLabel - 11) * int(scale), scale, secondary);
    }
    if (hasPresets) {
        const std::string active = jacobi.fixture.empty() ? "BASELINE" : "B CAP FIXTURE: " + std::string(jacobi.fixture);
        textAt(pixels, extent, active, regions.front().offset.x + side / 2, top - 12 * int(scale),
               scale, pixel(accents[0], bgra));
    }
    const int center = extent.width / 2;
    const int bottom = top + side;
    const std::string diagnostic = std::to_string(grid) + " X " + std::to_string(grid) +
        "   DIVERGENCE: BLUE -0.5 / WHITE 0 / ORANGE +0.5";
    const int controls = hasPresets ? 20 : 8;
    if (hasPresets) {
        textAt(pixels, extent, "JACOBI: 1 BASELINE / 2 MANUFACTURED / 3 NEAR-WALL",
               center, bottom + 8 * int(scale), scale, pixel(accents[0], bgra));
    }
    textAt(pixels, extent, "DRAG: LEFT TEAL / RIGHT ORANGE   R: RESET   P: WALL STROKE   D: VIEW",
           center, bottom + controls * int(scale), scale, pixel(0xe6f0ff, bgra));
    textAt(pixels, extent, diagnostic, center, bottom + (controls + 12) * int(scale), scale, secondary);
    vkUnmapMemory(context.device, memory);
}

#pragma once

#include <iostream>
#include <stdexcept>
#include <vector>

#ifdef INK_FLOW_RENDERDOC_API
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <renderdoc_app.h>
#endif

class RenderDocCapture {
public:
    void attach() {
#ifdef INK_FLOW_RENDERDOC_API
        const HMODULE module = GetModuleHandleA("renderdoc.dll");
        if (!module) {
            throw std::runtime_error("Launch --capture-d2 through RenderDoc");
        }
        const auto getApi = reinterpret_cast<pRENDERDOC_GetAPI>(GetProcAddress(module, "RENDERDOC_GetAPI"));
        void* table = nullptr;
        if (!getApi || !getApi(eRENDERDOC_API_Version_1_1_2, &table)) {
            throw std::runtime_error("The injected RenderDoc app API is unavailable");
        }
        api = static_cast<RENDERDOC_API_1_1_2*>(table);
        api->MaskOverlayBits(0, 0);
#else
        throw std::runtime_error("Build with INK_FLOW_RENDERDOC_INCLUDE_DIR to use --capture-d2");
#endif
    }

    void begin() const {
#ifdef INK_FLOW_RENDERDOC_API
        api->StartFrameCapture(nullptr, nullptr);
        if (!api->IsFrameCapturing()) {
            throw std::runtime_error("RenderDoc did not start a frame capture");
        }
#endif
    }

    void finish() const {
#ifdef INK_FLOW_RENDERDOC_API
        if (!api->EndFrameCapture(nullptr, nullptr) || api->GetNumCaptures() == 0) {
            throw std::runtime_error("RenderDoc did not save the D2 capture");
        }
        const uint32_t index = api->GetNumCaptures() - 1;
        uint32_t length = 0;
        if (!api->GetCapture(index, nullptr, &length, nullptr) || !length) {
            throw std::runtime_error("RenderDoc did not report a capture filename");
        }
        std::vector<char> path(length);
        if (!api->GetCapture(index, path.data(), &length, nullptr)) {
            throw std::runtime_error("Could not read the RenderDoc capture filename");
        }
        std::cout << "D2 frame 31 captured: " << path.data() << std::endl;
#endif
    }

private:
#ifdef INK_FLOW_RENDERDOC_API
    RENDERDOC_API_1_1_2* api = nullptr;
#endif
};

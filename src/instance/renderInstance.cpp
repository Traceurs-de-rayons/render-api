#include "renderInstance.hpp"

#include "renderDevice.hpp"
#include "utils/extMeshShaderCompat.hpp"

#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>

using namespace renderApi::instance;
using namespace renderApi::device;

RenderInstance::RenderInstance(const Config& config) : config_(config) {
	VkApplicationInfo	 appInfo{};
	VkInstanceCreateInfo createInfo{};

	appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
	appInfo.pApplicationName = config_.appName.c_str();
	appInfo.applicationVersion = config_.appVersion;
	appInfo.pEngineName = config_.engineName.c_str();
	appInfo.engineVersion = config_.engineVersion;
	appInfo.apiVersion = config_.apiVersion;

	createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
	createInfo.pApplicationInfo = &appInfo;

	std::vector<const char*> instanceExtensions = config_.extensions;
	bool					 hasSurface = false;

	for (const auto& ext : instanceExtensions) {
		if (std::string(ext) == VK_KHR_SURFACE_EXTENSION_NAME) {
			hasSurface = true;
			break;
		}
	}

	if (!hasSurface)
		instanceExtensions.push_back(VK_KHR_SURFACE_EXTENSION_NAME);

#ifdef _WIN32
	const std::vector<const char*> platformSurfaces = {"VK_KHR_win32_surface"};
#else
	const std::vector<const char*> platformSurfaces = {"VK_KHR_xlib_surface", "VK_KHR_xcb_surface", "VK_KHR_wayland_surface"};
#endif
	uint32_t availableCount = 0;
	vkEnumerateInstanceExtensionProperties(nullptr, &availableCount, nullptr);
	std::vector<VkExtensionProperties> available(availableCount);
	vkEnumerateInstanceExtensionProperties(nullptr, &availableCount, available.data());
	available.resize(availableCount);

	for (const char* platformSurface : platformSurfaces) {
		bool offered = false;
		for (const auto& ext : available) {
			if (std::string(ext.extensionName) == platformSurface) {
				offered = true;
				break;
			}
		}
		bool requested = false;
		for (const auto& ext : instanceExtensions) {
			if (std::string(ext) == platformSurface) {
				requested = true;
				break;
			}
		}
		if (offered && !requested) {
			instanceExtensions.push_back(platformSurface);
		}
	}

	createInfo.enabledExtensionCount   = static_cast<uint32_t>(instanceExtensions.size());
	createInfo.ppEnabledExtensionNames = instanceExtensions.data();
	createInfo.enabledLayerCount	   = static_cast<uint32_t>(config_.layers.size());
	createInfo.ppEnabledLayerNames	   = config_.layers.data();
	createInfo.flags				   = config_.flags;

	if (vkCreateInstance(&createInfo, nullptr, instance_.replace()) != VK_SUCCESS) throw std::runtime_error("Failed to create Vulkan instance!");
}


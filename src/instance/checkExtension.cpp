#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace renderApi::instance {

	// The list does not change while the program runs: it is read once.
	static const std::vector<VkExtensionProperties>& instanceExtensions() {
		static const std::vector<VkExtensionProperties> extensions = [] {
			uint32_t count = 0;
			if (vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) != VK_SUCCESS)
				throw std::runtime_error("Failed to get Vulkan instance extensions!");
			std::vector<VkExtensionProperties> list(count);
			if (vkEnumerateInstanceExtensionProperties(nullptr, &count, list.data()) != VK_SUCCESS)
				throw std::runtime_error("Failed to get Vulkan instance extensions!");
			return list;
		}();
		return extensions;
	}

	bool isInstanceExtensionAvailable(const char* extensionName) {
		for (const auto& ext : instanceExtensions())
			if (extensionName == std::string(ext.extensionName)) return true;
		return false;
	}

}

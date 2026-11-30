#include "utils/shaderModule.hpp"

namespace renderApi {

	bool createShaderModule(VkDevice device, const std::vector<uint32_t>& spirv, vk::ShaderModule& module) {
		if (spirv.empty()) {
			module.reset();
			return false;
		}
		VkShaderModuleCreateInfo createInfo{};
		createInfo.sType	= VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
		createInfo.codeSize = spirv.size() * sizeof(uint32_t);
		createInfo.pCode	= spirv.data();
		if (vkCreateShaderModule(device, &createInfo, nullptr, module.replace(device)) != VK_SUCCESS) {
			module.reset();
			return false;
		}
		return true;
	}

}

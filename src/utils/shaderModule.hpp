#ifndef RENDER_API_SHADER_MODULE_HPP
#define RENDER_API_SHADER_MODULE_HPP

#include <cstdint>
#include <vector>
#include <vulkan/vulkan_core.h>

#include "utils/vkHandle.hpp"

namespace renderApi {

	// Makes a module from SPIR-V into `module` (the one it held is destroyed). False on failure,
	// `module` then being empty.
	bool createShaderModule(VkDevice device, const std::vector<uint32_t>& spirv, vk::ShaderModule& module);

}

#endif

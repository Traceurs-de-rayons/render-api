#ifndef COMPUTE_PIPELINE_HPP
#define COMPUTE_PIPELINE_HPP

#include <cstdint>
#include <string>
#include <vector>
#include <vulkan/vulkan_core.h>

#include "utils/vkHandle.hpp"

namespace renderApi::device {
	struct GPU;
}

namespace renderApi::gpuTask {

	class GpuTask;

	class ComputePipeline {
	  public:
		ComputePipeline(device::GPU* gpu, const std::string& name);

	  private:
		device::GPU* gpu_ = nullptr;
		std::string	 name_;

		// Declared in the order they are made, so they are destroyed in the reverse one.
		vk::ShaderModule   shaderModule_;
		vk::PipelineLayout pipelineLayout_;
		vk::Pipeline	   pipeline_;

		bool enabled_ = true;

		uint32_t groupCountX_ = 1; // workgroups dispatched (their size is in the shader)
		uint32_t groupCountY_ = 1;
		uint32_t groupCountZ_ = 1;

		VkPipelineShaderStageCreateInfo shaderStage_{};
		
		std::vector<VkPushConstantRange> pushConstantRanges_;

		friend class GpuTask;

	  public:
		ComputePipeline(const ComputePipeline&)			   = delete;
		ComputePipeline& operator=(const ComputePipeline&) = delete;
		// Owned by their GpuTask and handed out by pointer: never moved.
		ComputePipeline(ComputePipeline&&)			= delete;
		ComputePipeline& operator=(ComputePipeline&&) = delete;

		void setShader(const std::vector<uint32_t>& spvCode);
		// Number of workgroups dispatched on each axis (vkCmdDispatch), not their size.
		void setGroupCount(uint32_t x, uint32_t y = 1, uint32_t z = 1);
		void addPushConstantRange(VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size);

		const std::string& getName() const { return name_; }
		VkPipeline		   getPipeline() const { return pipeline_; }
		VkPipelineLayout   getLayout() const { return pipelineLayout_; }

		void setEnabled(bool enabled) { enabled_ = enabled; }
		bool isEnabled() const { return enabled_; }

		// Releases what build() made; the shader and the settings stay for the next build().
		void destroy();

		bool build(VkDescriptorSetLayout descriptorSetLayout);
	};

} // namespace renderApi::gpuTask

#endif

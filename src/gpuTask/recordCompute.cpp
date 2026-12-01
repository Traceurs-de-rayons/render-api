#include "descriptor/descriptorSetManager.hpp"
#include "gpuTask.hpp"
#include "pipeline/computePipeline.hpp"
#include "renderDevice.hpp"

#include <cstdint>
#include <vulkan/vulkan.h>

using namespace renderApi::gpuTask;

// The compute pipelines use set 0 of the descriptor manager (see build()).
void GpuTask::recordCompute(VkCommandBuffer commandBuffer) {
	auto*				  set			= usesDescriptorManager() ? descriptorManager_.getSet(0) : nullptr;
	const VkDescriptorSet descriptorSet = set ? set->getHandle() : VK_NULL_HANDLE;

	for (auto& pipeline : pipelines_) {
		if (!pipeline->isEnabled())
			continue;
		vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->getPipeline());
		if (descriptorSet != VK_NULL_HANDLE)
			vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->getLayout(), 0, 1, &descriptorSet, 0, nullptr);
		gpu_->bindless.bind(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->getLayout());
		for (const auto& pc : pushConstants_)
			vkCmdPushConstants(commandBuffer, pipeline->getLayout(), pc.stageFlags, pc.offset, pc.size, pc.data.data());
		vkCmdDispatch(commandBuffer, pipeline->groupCountX_, pipeline->groupCountY_, pipeline->groupCountZ_);
	}
}

#include "pipeline/computePipeline.hpp"

#include "device/renderDevice.hpp"
#include "utils/shaderModule.hpp"

#include <cstdint>
#include <iostream>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>

namespace renderApi::gpuTask {

	ComputePipeline::ComputePipeline(device::GPU* gpu, const std::string& name) : gpu_(gpu), name_(name) {}

	void ComputePipeline::setShader(const std::vector<uint32_t>& spvCode) {
		if (!gpu_) {
			std::cerr << "ComputePipeline: GPU not initialized" << std::endl;
			return;
		}

		if (!createShaderModule(gpu_->device, spvCode, shaderModule_)) {
			std::cerr << "ComputePipeline: Failed to create shader module" << std::endl;
			return;
		}

		shaderStage_.sType	= VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		shaderStage_.stage	= VK_SHADER_STAGE_COMPUTE_BIT;
		shaderStage_.module = shaderModule_;
		shaderStage_.pName	= "main";
	}

	void ComputePipeline::setGroupCount(uint32_t x, uint32_t y, uint32_t z) {
		groupCountX_ = x;
		groupCountY_ = y;
		groupCountZ_ = z;
	}

	void ComputePipeline::addPushConstantRange(VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size) {
		VkPushConstantRange range{};
		range.stageFlags = stageFlags;
		range.offset = offset;
		range.size = size;
		pushConstantRanges_.push_back(range);
	}

	bool ComputePipeline::build(VkDescriptorSetLayout descriptorSetLayout) {
		if (!gpu_ || !gpu_->device) {
			std::cerr << "ComputePipeline: GPU not initialized" << std::endl;
			return false;
		}

		if (shaderModule_ == VK_NULL_HANDLE) {
			std::cerr << "ComputePipeline: No shader set" << std::endl;
			return false;
		}

		// Set 0: the task's set, set 1: the bindless table of the GPU.
		const auto setLayouts = gpu_->bindless.pipelineSetLayouts(descriptorSetLayout);

		VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
		pipelineLayoutInfo.sType		  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		pipelineLayoutInfo.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
		pipelineLayoutInfo.pSetLayouts	  = setLayouts.empty() ? nullptr : setLayouts.data();
		pipelineLayoutInfo.pushConstantRangeCount = static_cast<uint32_t>(pushConstantRanges_.size());
		pipelineLayoutInfo.pPushConstantRanges = pushConstantRanges_.empty() ? nullptr : pushConstantRanges_.data();

		if (vkCreatePipelineLayout(gpu_->device, &pipelineLayoutInfo, nullptr, pipelineLayout_.replace(gpu_->device)) != VK_SUCCESS) {
			std::cerr << "ComputePipeline: Failed to create pipeline layout" << std::endl;
			return false;
		}

		VkComputePipelineCreateInfo pipelineInfo{};
		pipelineInfo.sType				= VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
		pipelineInfo.stage				= shaderStage_;
		pipelineInfo.layout				= pipelineLayout_;
		pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;

		if (vkCreateComputePipelines(gpu_->device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, pipeline_.replace(gpu_->device)) != VK_SUCCESS) {
			std::cerr << "ComputePipeline: Failed to create compute pipeline" << std::endl;
			pipelineLayout_.reset();
			return false;
		}

		return true;
	}

	void ComputePipeline::destroy() {
		pipeline_.reset();
		pipelineLayout_.reset();
	}

} // namespace renderApi::gpuTask

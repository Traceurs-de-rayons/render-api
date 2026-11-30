#include "pipeline/graphicsPipeline.hpp"

#include "buffer/buffer.hpp"
#include "device/renderDevice.hpp"
#include "graphicsPipeline.hpp"
#include "utils/extMeshShaderCompat.hpp"
#include "utils/shaderModule.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <optional>
#include <vector>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>

using namespace renderApi::gpuTask;
using namespace renderApi;

GraphicsPipeline::GraphicsPipeline(device::GPU* gpu, const std::string& name) : gpu_(gpu), name_(name) {
	colorFormats_.push_back(VK_FORMAT_R8G8B8A8_UNORM);
	colorAttachmentCount_ = 1;

	vertexInputInfo_.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

	inputAssemblyInfo_.sType				  = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	inputAssemblyInfo_.topology				  = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	inputAssemblyInfo_.primitiveRestartEnable = VK_FALSE;

	viewport_.x		   = 0.0f;
	viewport_.y		   = 0.0f;
	viewport_.minDepth = 0.0f;
	viewport_.maxDepth = 1.0f;

	scissor_.offset = {0, 0};

	viewportInfo_.sType			= VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	viewportInfo_.viewportCount = 1;
	viewportInfo_.pViewports	= &viewport_;
	viewportInfo_.scissorCount	= 1;
	viewportInfo_.pScissors		= &scissor_;

	rasterizer_.sType					= VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	rasterizer_.depthClampEnable		= VK_FALSE;
	rasterizer_.rasterizerDiscardEnable = VK_FALSE;
	rasterizer_.polygonMode				= VK_POLYGON_MODE_FILL;
	rasterizer_.lineWidth				= 1.0f;
	rasterizer_.cullMode				= VK_CULL_MODE_BACK_BIT;
	rasterizer_.frontFace				= VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rasterizer_.depthBiasEnable			= VK_FALSE;
	rasterizer_.depthBiasConstantFactor = 0.0f;
	rasterizer_.depthBiasClamp			= 0.0f;
	rasterizer_.depthBiasSlopeFactor	= 0.0f;

	multisampling_.sType				 = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	multisampling_.sampleShadingEnable	 = VK_FALSE;
	multisampling_.rasterizationSamples	 = VK_SAMPLE_COUNT_1_BIT;
	multisampling_.minSampleShading		 = 1.0f;
	multisampling_.pSampleMask			 = nullptr;
	multisampling_.alphaToCoverageEnable = VK_FALSE;
	multisampling_.alphaToOneEnable		 = VK_FALSE;

	depthStencil_.sType					= VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	depthStencil_.depthTestEnable		= VK_TRUE;
	depthStencil_.depthWriteEnable		= VK_TRUE;
	depthStencil_.depthCompareOp		= VK_COMPARE_OP_LESS;
	depthStencil_.depthBoundsTestEnable = VK_FALSE;
	depthStencil_.stencilTestEnable		= VK_FALSE;
	depthStencil_.front					= {};
	depthStencil_.back					= {};
	depthStencil_.minDepthBounds		= 0.0f;
	depthStencil_.maxDepthBounds		= 1.0f;

	colorBlending_.sType			 = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
	colorBlending_.logicOpEnable	 = VK_FALSE;
	colorBlending_.logicOp			 = VK_LOGIC_OP_COPY;
	colorBlending_.attachmentCount	 = 1;
	colorBlending_.pAttachments		 = nullptr;
	colorBlending_.blendConstants[0] = 0.0f;
	colorBlending_.blendConstants[1] = 0.0f;
	colorBlending_.blendConstants[2] = 0.0f;
	colorBlending_.blendConstants[3] = 0.0f;
}

// A shader set again replaces the one before: the stages are made from the modules by build().
static void setShader(renderApi::device::GPU* gpu, const std::vector<uint32_t>& spvCode, renderApi::vk::ShaderModule& module, const char* kind) {
	if (!gpu || !gpu->device) {
		std::cerr << "GraphicsPipeline: GPU not initialized" << std::endl;
		return;
	}
	if (!renderApi::createShaderModule(gpu->device, spvCode, module))
		std::cerr << "GraphicsPipeline: Failed to create " << kind << " shader module" << std::endl;
}

void GraphicsPipeline::setVertexShader(const std::vector<uint32_t>& spvCode) { setShader(gpu_, spvCode, vertexShader_, "vertex"); }

void GraphicsPipeline::setFragmentShader(const std::vector<uint32_t>& spvCode) { setShader(gpu_, spvCode, fragmentShader_, "fragment"); }

void GraphicsPipeline::setTaskShader(const std::vector<uint32_t>& spvCode) {
	if (gpu_ && !gpu_->meshShaderSupported) {
		std::cerr << "GraphicsPipeline: Task shader not supported on this device" << std::endl;
		return;
	}
	setShader(gpu_, spvCode, taskShader_, "task");
	useMeshShader_ = meshShader_ != VK_NULL_HANDLE || taskShader_ != VK_NULL_HANDLE;
}

void GraphicsPipeline::setMeshShader(const std::vector<uint32_t>& spvCode) {
	if (gpu_ && !gpu_->meshShaderSupported) {
		std::cerr << "GraphicsPipeline: Mesh shader not supported on this device" << std::endl;
		return;
	}
	setShader(gpu_, spvCode, meshShader_, "mesh");
	useMeshShader_ = meshShader_ != VK_NULL_HANDLE || taskShader_ != VK_NULL_HANDLE;
}

void GraphicsPipeline::waitFramesInFlight() {
	if (!gpu_ || !gpu_->device || inFlightFences_.empty())
		return;
	std::vector<VkFence> fences;
	for (const auto& fence : inFlightFences_)
		if (fence != VK_NULL_HANDLE)
			fences.push_back(fence);
	if (!fences.empty())
		vkWaitForFences(gpu_->device, static_cast<uint32_t>(fences.size()), fences.data(), VK_TRUE, UINT64_MAX);
}

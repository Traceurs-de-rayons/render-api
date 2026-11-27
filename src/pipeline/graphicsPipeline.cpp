#include "pipeline/graphicsPipeline.hpp"

#include "buffer/buffer.hpp"
#include "device/renderDevice.hpp"
#include "graphicsPipeline.hpp"
#include "utils/extMeshShaderCompat.hpp"

#include <SDL2/SDL_vulkan.h>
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

GraphicsPipeline::~GraphicsPipeline() { destroy(); }

GraphicsPipeline::GraphicsPipeline(GraphicsPipeline&& other) noexcept
	: gpu_(other.gpu_), name_(std::move(other.name_)), vertexShader_(other.vertexShader_), fragmentShader_(other.fragmentShader_),
	  pipeline_(other.pipeline_), pipelineLayout_(other.pipelineLayout_), renderPass_(other.renderPass_), framebuffer_(other.framebuffer_),
	  vertexInputInfo_(other.vertexInputInfo_), inputAssemblyInfo_(other.inputAssemblyInfo_), viewportInfo_(other.viewportInfo_),
	  rasterizer_(other.rasterizer_), multisampling_(other.multisampling_), depthStencil_(other.depthStencil_), colorBlending_(other.colorBlending_),
	  shaderStages_(std::move(other.shaderStages_)), viewport_(other.viewport_), scissor_(other.scissor_), depthFormat_(other.depthFormat_),
	  depthImage_(other.depthImage_), depthImageView_(other.depthImageView_), depthImageMemory_(other.depthImageMemory_), width_(other.width_),
	  height_(other.height_), colorFormats_(std::move(other.colorFormats_)), colorImages_(std::move(other.colorImages_)),
	  colorImageViews_(std::move(other.colorImageViews_)), colorImageMemories_(std::move(other.colorImageMemories_)),
	  colorAttachmentCount_(other.colorAttachmentCount_), outputTarget_(other.outputTarget_), window_(other.window_), surface_(other.surface_),
	  swapchain_(other.swapchain_), swapchainImages_(std::move(other.swapchainImages_)), swapchainImageViews_(std::move(other.swapchainImageViews_)),
	  swapchainFramebuffers_(std::move(other.swapchainFramebuffers_)), imageAvailableSemaphores_(std::move(other.imageAvailableSemaphores_)),
	  renderFinishedSemaphores_(std::move(other.renderFinishedSemaphores_)), inFlightFences_(std::move(other.inFlightFences_)),
	  currentFrame_(other.currentFrame_), maxFramesInFlight_(other.maxFramesInFlight_), renderFence_(other.renderFence_),
	  vertexAttributes_(std::move(other.vertexAttributes_)), vertexBindings_(std::move(other.vertexBindings_)),
	  pushConstantRanges_(std::move(other.pushConstantRanges_)) {
	other.vertexShader_		= VK_NULL_HANDLE;
	other.fragmentShader_	= VK_NULL_HANDLE;
	other.pipeline_			= VK_NULL_HANDLE;
	other.pipelineLayout_	= VK_NULL_HANDLE;
	other.renderPass_		= VK_NULL_HANDLE;
	other.framebuffer_		= VK_NULL_HANDLE;
	other.depthImage_		= VK_NULL_HANDLE;
	other.depthImageView_	= VK_NULL_HANDLE;
	other.depthImageMemory_ = VK_NULL_HANDLE;
}

GraphicsPipeline& GraphicsPipeline::operator=(GraphicsPipeline&& other) noexcept {
	if (this != &other) {
		destroy();
		gpu_					  = other.gpu_;
		name_					  = std::move(other.name_);
		vertexShader_			  = other.vertexShader_;
		fragmentShader_			  = other.fragmentShader_;
		pipeline_				  = other.pipeline_;
		pipelineLayout_			  = other.pipelineLayout_;
		renderPass_				  = other.renderPass_;
		framebuffer_			  = other.framebuffer_;
		vertexInputInfo_		  = other.vertexInputInfo_;
		inputAssemblyInfo_		  = other.inputAssemblyInfo_;
		viewportInfo_			  = other.viewportInfo_;
		rasterizer_				  = other.rasterizer_;
		multisampling_			  = other.multisampling_;
		depthStencil_			  = other.depthStencil_;
		colorBlending_			  = other.colorBlending_;
		shaderStages_			  = std::move(other.shaderStages_);
		viewport_				  = other.viewport_;
		scissor_				  = other.scissor_;
		depthFormat_			  = other.depthFormat_;
		depthImage_				  = other.depthImage_;
		depthImageView_			  = other.depthImageView_;
		depthImageMemory_		  = other.depthImageMemory_;
		width_					  = other.width_;
		height_					  = other.height_;
		colorFormats_			  = std::move(other.colorFormats_);
		colorImages_			  = std::move(other.colorImages_);
		colorImageViews_		  = std::move(other.colorImageViews_);
		colorImageMemories_		  = std::move(other.colorImageMemories_);
		colorAttachmentCount_	  = other.colorAttachmentCount_;
		outputTarget_			  = other.outputTarget_;
		window_					  = other.window_;
		surface_				  = other.surface_;
		swapchain_				  = other.swapchain_;
		swapchainImages_		  = std::move(other.swapchainImages_);
		swapchainImageViews_	  = std::move(other.swapchainImageViews_);
		swapchainFramebuffers_	  = std::move(other.swapchainFramebuffers_);
		imageAvailableSemaphores_ = std::move(other.imageAvailableSemaphores_);
		renderFinishedSemaphores_ = std::move(other.renderFinishedSemaphores_);
		inFlightFences_			  = std::move(other.inFlightFences_);
		currentFrame_			  = other.currentFrame_;
		maxFramesInFlight_		  = other.maxFramesInFlight_;
		renderFence_			  = other.renderFence_;
		vertexAttributes_		  = std::move(other.vertexAttributes_);
		vertexBindings_			  = std::move(other.vertexBindings_);
		pushConstantRanges_		  = std::move(other.pushConstantRanges_);

		other.vertexShader_		= VK_NULL_HANDLE;
		other.fragmentShader_	= VK_NULL_HANDLE;
		other.pipeline_			= VK_NULL_HANDLE;
		other.pipelineLayout_	= VK_NULL_HANDLE;
		other.renderPass_		= VK_NULL_HANDLE;
		other.framebuffer_		= VK_NULL_HANDLE;
		other.depthImage_		= VK_NULL_HANDLE;
		other.depthImageView_	= VK_NULL_HANDLE;
		other.depthImageMemory_ = VK_NULL_HANDLE;
		other.surface_			= VK_NULL_HANDLE;
		other.swapchain_		= VK_NULL_HANDLE;
		other.renderFence_		= VK_NULL_HANDLE;
	}
	return *this;
}

void GraphicsPipeline::setVertexShader(const std::vector<uint32_t>& spvCode) {
	if (!gpu_) {
		std::cerr << "GraphicsPipeline: GPU not initialized" << std::endl;
		return;
	}

	VkShaderModuleCreateInfo createInfo{};
	createInfo.sType	= VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	createInfo.codeSize = spvCode.size() * sizeof(uint32_t);
	createInfo.pCode	= spvCode.data();

	if (vkCreateShaderModule(gpu_->device, &createInfo, nullptr, &vertexShader_) != VK_SUCCESS) {
		std::cerr << "GraphicsPipeline: Failed to create vertex shader module" << std::endl;
		return;
	}

	VkPipelineShaderStageCreateInfo stageInfo{};
	stageInfo.sType	 = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stageInfo.stage	 = VK_SHADER_STAGE_VERTEX_BIT;
	stageInfo.module = vertexShader_;
	stageInfo.pName	 = "main";

	shaderStages_.push_back(stageInfo);
}

void GraphicsPipeline::setFragmentShader(const std::vector<uint32_t>& spvCode) {
	if (!gpu_) {
		std::cerr << "GraphicsPipeline: GPU not initialized" << std::endl;
		return;
	}

	VkShaderModuleCreateInfo createInfo{};
	createInfo.sType	= VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	createInfo.codeSize = spvCode.size() * sizeof(uint32_t);
	createInfo.pCode	= spvCode.data();

	if (vkCreateShaderModule(gpu_->device, &createInfo, nullptr, &fragmentShader_) != VK_SUCCESS) {
		std::cerr << "GraphicsPipeline: Failed to create fragment shader module" << std::endl;
		return;
	}

	VkPipelineShaderStageCreateInfo stageInfo{};
	stageInfo.sType	 = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stageInfo.stage	 = VK_SHADER_STAGE_FRAGMENT_BIT;
	stageInfo.module = fragmentShader_;
	stageInfo.pName	 = "main";

	shaderStages_.push_back(stageInfo);
}

void GraphicsPipeline::setTaskShader(const std::vector<uint32_t>& spvCode) {
	if (!gpu_) {
		std::cerr << "GraphicsPipeline: GPU not initialized" << std::endl;
		return;
	}

	if (!gpu_->meshShaderSupported) {
		std::cerr << "GraphicsPipeline: Task shader not supported on this device" << std::endl;
		return;
	}

	VkShaderModuleCreateInfo createInfo{};
	createInfo.sType	= VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	createInfo.codeSize = spvCode.size() * sizeof(uint32_t);
	createInfo.pCode	= spvCode.data();

	if (vkCreateShaderModule(gpu_->device, &createInfo, nullptr, &taskShader_) != VK_SUCCESS) {
		std::cerr << "GraphicsPipeline: Failed to create task shader module" << std::endl;
		return;
	}

	VkPipelineShaderStageCreateInfo stageInfo{};
	stageInfo.sType	 = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stageInfo.stage	 = VK_SHADER_STAGE_TASK_BIT_EXT;
	stageInfo.module = taskShader_;
	stageInfo.pName	 = "main";

	shaderStages_.push_back(stageInfo);
	useMeshShader_ = true;
}

void GraphicsPipeline::setMeshShader(const std::vector<uint32_t>& spvCode) {
	if (!gpu_) {
		std::cerr << "GraphicsPipeline: GPU not initialized" << std::endl;
		return;
	}

	if (!gpu_->meshShaderSupported) {
		std::cerr << "GraphicsPipeline: Mesh shader not supported on this device" << std::endl;
		return;
	}

	VkShaderModuleCreateInfo createInfo{};
	createInfo.sType	= VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	createInfo.codeSize = spvCode.size() * sizeof(uint32_t);
	createInfo.pCode	= spvCode.data();

	if (vkCreateShaderModule(gpu_->device, &createInfo, nullptr, &meshShader_) != VK_SUCCESS) {
		std::cerr << "GraphicsPipeline: Failed to create mesh shader module" << std::endl;
		return;
	}

	VkPipelineShaderStageCreateInfo stageInfo{};
	stageInfo.sType	 = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stageInfo.stage	 = VK_SHADER_STAGE_MESH_BIT_EXT;
	stageInfo.module = meshShader_;
	stageInfo.pName	 = "main";

	shaderStages_.push_back(stageInfo);
	useMeshShader_ = true;
}

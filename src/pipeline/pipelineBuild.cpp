#include "buffer/buffer.hpp"
#include "device/renderDevice.hpp"
#include "pipeline/graphicsPipeline.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <optional>
#include <vector>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>

using namespace renderApi::gpuTask;

bool GraphicsPipeline::build(VkDescriptorSetLayout descriptorSetLayout, uint32_t width, uint32_t height) {
	if (!gpu_ || !gpu_->device) {
		std::cerr << "GraphicsPipeline: GPU not initialized" << std::endl;
		return false;
	}

	const bool meshPath = useMeshShader_ && meshShader_ != VK_NULL_HANDLE;
	if (useMeshShader_ && !gpu_->meshShaderSupported) {
		std::cerr << "GraphicsPipeline: Mesh shader requested but not supported by device, using the vertex shader" << std::endl;
		useMeshShader_ = false;
	}
	if (!(meshPath && gpu_->meshShaderSupported) && vertexShader_ == VK_NULL_HANDLE) {
		std::cerr << "GraphicsPipeline: No shaders set" << std::endl;
		return false;
	}

	if (passOwner_) {
		if (passOwner_->renderPass_ == VK_NULL_HANDLE) {
			std::cerr << "GraphicsPipeline: " << name_ << " shares a render pass that is not built" << std::endl;
			return false;
		}
		width_				  = passOwner_->width_;
		height_				  = passOwner_->height_;
		colorAttachmentCount_ = passOwner_->colorAttachmentCount_;
		colorFormats_		  = passOwner_->colorFormats_;
		multisampling_.rasterizationSamples = passOwner_->multisampling_.rasterizationSamples;
		depthEnabled_		  = passOwner_->depthEnabled_; // the attachments of its render pass
		dynamicViewport_	  = true;
		setViewport(width_, height_);
		return createLayoutAndPipeline(descriptorSetLayout);
	}

	if (outputTarget_ == OutputTarget::SURFACE) {
		if (colorAttachmentCount_ != 1) {
			std::cerr << "GraphicsPipeline: a SURFACE target has one color attachment (the swapchain image)" << std::endl;
			return false;
		}
		if (surface_ == VK_NULL_HANDLE) {
			std::cerr << "GraphicsPipeline: SURFACE target without a surface (setSurface)" << std::endl;
			return false;
		}
		if (!createSwapchain())
			return false;
	} else {
		width_	= width;
		height_ = height;
	}

	setViewport(width_, height_);

	std::vector<VkAttachmentDescription> colorAttachments(colorAttachmentCount_);
	std::vector<VkAttachmentReference>	 colorAttachmentRefs(colorAttachmentCount_);

	for (uint32_t i = 0; i < colorAttachmentCount_; ++i) {
		colorAttachments[i].format		   = colorFormats_[i];
		colorAttachments[i].samples		   = multisampling_.rasterizationSamples;
		colorAttachments[i].loadOp		   = VK_ATTACHMENT_LOAD_OP_CLEAR;
		colorAttachments[i].storeOp		   = VK_ATTACHMENT_STORE_OP_STORE;
		colorAttachments[i].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		colorAttachments[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
		colorAttachments[i].initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED;
		colorAttachments[i].finalLayout	   = (outputTarget_ == OutputTarget::SURFACE) ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR : VK_IMAGE_LAYOUT_GENERAL;

		colorAttachmentRefs[i].attachment = i;
		colorAttachmentRefs[i].layout	  = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	}

	VkAttachmentDescription depthAttachment{};
	depthAttachment.format		   = depthFormat_;
	depthAttachment.samples		   = multisampling_.rasterizationSamples;
	depthAttachment.loadOp		   = preserveDepth_ ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
	// Stored so the depth image can be sampled by later passes (shadow maps, depth-based effects)
	depthAttachment.storeOp		   = VK_ATTACHMENT_STORE_OP_STORE;
	depthAttachment.stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	depthAttachment.initialLayout  = preserveDepth_ ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
	depthAttachment.finalLayout	   = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

	// The color attachments, then the depth one when the pipeline has depth.
	std::vector<VkAttachmentDescription> attachments;
	attachments.insert(attachments.end(), colorAttachments.begin(), colorAttachments.end());
	if (depthEnabled_)
		attachments.push_back(depthAttachment);

	VkAttachmentReference depthAttachmentRef{};
	depthAttachmentRef.attachment = colorAttachmentCount_;
	depthAttachmentRef.layout	  = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

	VkSubpassDescription subpass{};
	subpass.pipelineBindPoint		= VK_PIPELINE_BIND_POINT_GRAPHICS;
	subpass.colorAttachmentCount	= colorAttachmentCount_;
	subpass.pColorAttachments		= colorAttachmentRefs.data();
	subpass.pDepthStencilAttachment = depthEnabled_ ? &depthAttachmentRef : nullptr;

	VkSubpassDependency dependency{};
	dependency.srcSubpass	 = VK_SUBPASS_EXTERNAL;
	dependency.dstSubpass	 = 0;
	dependency.srcStageMask	 = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
	dependency.dstStageMask	 = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
	dependency.srcAccessMask = 0;
	dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	if (depthEnabled_) {
		dependency.srcStageMask |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
		dependency.dstStageMask |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
		dependency.dstAccessMask |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	}

	VkRenderPassCreateInfo renderPassInfo{};
	renderPassInfo.sType		   = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
	renderPassInfo.attachmentCount = static_cast<uint32_t>(attachments.size());
	renderPassInfo.pAttachments	   = attachments.data();
	renderPassInfo.subpassCount	   = 1;
	renderPassInfo.pSubpasses	   = &subpass;
	renderPassInfo.dependencyCount = 1;
	renderPassInfo.pDependencies   = &dependency;

	if (vkCreateRenderPass(gpu_->device, &renderPassInfo, nullptr, renderPass_.replace(gpu_->device)) != VK_SUCCESS) {
		std::cerr << "GraphicsPipeline: Failed to create render pass" << std::endl;
		return false;
	}

	// The swapchain framebuffers use the swapchain images and a depth image; the offscreen ones their own images.
	if (outputTarget_ == OutputTarget::SURFACE) {
		if (!createDepthResources() || !createSwapchainFramebuffers())
			return false;
	} else if (!createAttachments(width_, height_)) {
		return false;
	}
	return createLayoutAndPipeline(descriptorSetLayout);
}

bool GraphicsPipeline::createLayoutAndPipeline(VkDescriptorSetLayout descriptorSetLayout) {
	// Set 0: the set given by the task, set 1: the bindless table of the GPU.
	const auto setLayouts = gpu_->bindless.pipelineSetLayouts(descriptorSetLayout);

	VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
	pipelineLayoutInfo.sType		  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	pipelineLayoutInfo.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
	pipelineLayoutInfo.pSetLayouts	  = setLayouts.empty() ? nullptr : setLayouts.data();
	pipelineLayoutInfo.pushConstantRangeCount = static_cast<uint32_t>(pushConstantRanges_.size());
	pipelineLayoutInfo.pPushConstantRanges	  = pushConstantRanges_.empty() ? nullptr : pushConstantRanges_.data();

	if (vkCreatePipelineLayout(gpu_->device, &pipelineLayoutInfo, nullptr, pipelineLayout_.replace(gpu_->device)) != VK_SUCCESS) {
		std::cerr << "GraphicsPipeline: Failed to create pipeline layout" << std::endl;
		return false;
	}

	if (!createPipelineObject()) {
		pipelineLayout_.reset();
		return false;
	}
	return true;
}

bool GraphicsPipeline::createPipelineObject() {
	vertexInputInfo_.vertexAttributeDescriptionCount = static_cast<uint32_t>(vertexAttributes_.size());
	vertexInputInfo_.pVertexAttributeDescriptions	 = vertexAttributes_.empty() ? nullptr : vertexAttributes_.data();
	vertexInputInfo_.vertexBindingDescriptionCount	 = static_cast<uint32_t>(vertexBindings_.size());
	vertexInputInfo_.pVertexBindingDescriptions		 = vertexBindings_.empty() ? nullptr : vertexBindings_.data();

	colorBlendAttachments_.assign(colorAttachmentCount_, colorBlendAttachment_);
	colorBlending_.attachmentCount = colorAttachmentCount_;
	colorBlending_.pAttachments	   = colorBlendAttachments_.data();

	viewportInfo_.pViewports = &viewport_;
	viewportInfo_.pScissors	 = &scissor_;

	// The stages come from the modules set now: a shader set twice is in once.
	std::vector<VkPipelineShaderStageCreateInfo> stages;
	auto addStage = [&](VkShaderStageFlagBits stage, VkShaderModule module) {
		if (module == VK_NULL_HANDLE)
			return;
		VkPipelineShaderStageCreateInfo info{};
		info.sType	= VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		info.stage	= stage;
		info.module = module;
		info.pName	= "main";
		stages.push_back(info);
	};
	if (useMeshShader_ && meshShader_ != VK_NULL_HANDLE) {
		addStage(VK_SHADER_STAGE_TASK_BIT_EXT, taskShader_);
		addStage(VK_SHADER_STAGE_MESH_BIT_EXT, meshShader_);
	} else {
		addStage(VK_SHADER_STAGE_VERTEX_BIT, vertexShader_);
	}
	addStage(VK_SHADER_STAGE_FRAGMENT_BIT, fragmentShader_);

	VkGraphicsPipelineCreateInfo pipelineInfo{};
	pipelineInfo.sType		= VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	pipelineInfo.stageCount = static_cast<uint32_t>(stages.size());
	pipelineInfo.pStages	= stages.data();

	const bool meshPipeline			 = useMeshShader_ && meshShader_ != VK_NULL_HANDLE;
	pipelineInfo.pVertexInputState	 = meshPipeline ? nullptr : &vertexInputInfo_;
	pipelineInfo.pInputAssemblyState = meshPipeline ? nullptr : &inputAssemblyInfo_;
	pipelineInfo.pViewportState		 = &viewportInfo_;
	pipelineInfo.pRasterizationState = &rasterizer_;
	pipelineInfo.pMultisampleState	 = &multisampling_;
	pipelineInfo.pDepthStencilState	 = depthEnabled_ ? &depthStencil_ : nullptr; // no depth attachment: no state
	pipelineInfo.pColorBlendState	 = &colorBlending_;

	const VkDynamicState			 dynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
	VkPipelineDynamicStateCreateInfo dynamicState{};
	dynamicState.sType			   = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dynamicState.dynamicStateCount = 2;
	dynamicState.pDynamicStates	   = dynamicStates;
	pipelineInfo.pDynamicState	   = dynamicViewport_ ? &dynamicState : nullptr;

	pipelineInfo.layout				= pipelineLayout_;
	pipelineInfo.renderPass			= getRenderPass();
	pipelineInfo.subpass			= 0;
	pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;

	if (vkCreateGraphicsPipelines(gpu_->device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, pipeline_.replace(gpu_->device)) != VK_SUCCESS) {
		std::cerr << "GraphicsPipeline: Failed to create graphics pipeline " << name_ << std::endl;
		return false;
	}
	return true;
}

void GraphicsPipeline::destroy() {
	destroyAttachments();
	releaseDepthSlot();
	pipeline_.reset();
	pipelineLayout_.reset();
	renderPass_.reset();
	destroySwapchain();
	imageAvailableSemaphores_.clear();
	renderFinishedSemaphores_.clear();
	inFlightFences_.clear();
	imagesInFlight_.clear();
	currentFrame_ = 0;
}

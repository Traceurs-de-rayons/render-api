#ifndef GRAPHICS_PIPELINE_HPP
#define GRAPHICS_PIPELINE_HPP

#include "device/renderDevice.hpp"
#include "image/image.hpp"
#include "utils/vkHandle.hpp"

#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace renderApi {
	class Buffer;
	enum class BufferType;
}

namespace renderApi::gpuTask {

	class GpuTask;

	enum class OutputTarget { BUFFER, SURFACE };

	class GraphicsPipeline {
	  public:
		GraphicsPipeline(device::GPU* gpu, const std::string& name);

	  private:
		device::GPU* gpu_ = nullptr;
		std::string	 name_;

		vk::ShaderModule   vertexShader_;
		vk::ShaderModule   fragmentShader_;
		vk::ShaderModule   taskShader_;
		vk::ShaderModule   meshShader_;
		vk::RenderPass	   renderPass_;
		vk::PipelineLayout pipelineLayout_;
		vk::Pipeline	   pipeline_;

		VkPipelineVertexInputStateCreateInfo   vertexInputInfo_{};
		VkPipelineInputAssemblyStateCreateInfo inputAssemblyInfo_{};
		VkPipelineViewportStateCreateInfo	   viewportInfo_{};
		VkPipelineRasterizationStateCreateInfo rasterizer_{};
		VkPipelineMultisampleStateCreateInfo   multisampling_{};
		VkPipelineDepthStencilStateCreateInfo  depthStencil_{};
		VkPipelineColorBlendStateCreateInfo	   colorBlending_{};
		VkPipelineColorBlendAttachmentState	   colorBlendAttachment_{};
		std::vector<VkPipelineColorBlendAttachmentState> colorBlendAttachments_; // one per color attachment, made by build()

		std::vector<VkVertexInputAttributeDescription> vertexAttributes_;
		std::vector<VkVertexInputBindingDescription>   vertexBindings_;

		std::vector<VkPushConstantRange> pushConstantRanges_;

		VkViewport viewport_{};
		VkRect2D   scissor_{};

		VkFormat depthFormat_ = VK_FORMAT_D32_SFLOAT;
		Image	 depthImage_;
		bool	 depthEnabled_ = true; // off: no depth image, no depth attachment, no depth test
		// Slot of the depth image in the bindless table of the GPU; kept when the image is made again.
		uint32_t depthBindlessIndex_ = descriptor::BINDLESS_INVALID_INDEX;
		uint32_t width_	 = 0;
		uint32_t height_ = 0;

		std::vector<VkFormat> colorFormats_;
		std::vector<Image>	  colorImages_;
		uint32_t			  colorAttachmentCount_ = 1;
		vk::Framebuffer		  framebuffer_; // offscreen target: the color images and the depth image

		bool enabled_		= true;
		bool useMeshShader_ = false;

		OutputTarget			   outputTarget_ = OutputTarget::BUFFER;
		std::function<VkExtent2D()> getDrawableSize_; // window size in pixels, given with the surface
		vk::Surface					 surface_; // given by the caller, destroyed with the pipeline
		vk::Swapchain				 swapchain_;
		std::vector<VkImage>		 swapchainImages_; // owned by the swapchain
		std::vector<vk::ImageView>	 swapchainImageViews_;
		std::vector<vk::Framebuffer> swapchainFramebuffers_;

		std::vector<vk::Semaphore> imageAvailableSemaphores_; // Per frame for acquire
		std::vector<vk::Semaphore> renderFinishedSemaphores_; // Per image for present
		std::vector<vk::Fence>	   inFlightFences_;
		std::vector<VkFence>	   imagesInFlight_; // Track which fence is using which image (not owned)
		uint32_t				 currentFrame_		= 0;
		uint32_t				 maxFramesInFlight_ = 3;

		VkPresentModeKHR preferredPresentMode_ = VK_PRESENT_MODE_FIFO_KHR; // vsync, always available
		uint32_t		 requestedImageCount_  = 0;
		VkExtent2D		 windowExtent_{}; // drawable size of the window when the swapchain was made

		// Optional overrides applied by GpuTask::build
		std::optional<uint32_t> descriptorSetIndex_; // use this descriptor manager set instead of set 0
		uint32_t				fixedWidth_	 = 0;	 // 0 = task render size
		uint32_t				fixedHeight_ = 0;
		bool					dynamicViewport_ = false; // viewport/scissor set with vkCmdSet* while recording
		bool					preserveDepth_	 = false; // depth attachment loaded instead of cleared

		// The VkPipeline alone, from the render pass, the layout and the current state (viewport included).
		bool createPipelineObject();
		bool createLayoutAndPipeline(VkDescriptorSetLayout descriptorSetLayout);
		// Set by GpuTask::build for the pipelines drawn in the render pass of the first one.
		GraphicsPipeline* passOwner_ = nullptr;
		bool createDepthResources();
		void destroyDepthResources();
		// Puts the depth image in its bindless slot (taken the first time), or gives the slot back without one.
		void registerDepth();
		void releaseDepthSlot();
		bool createSwapchainFramebuffers();
		bool createAttachments(uint32_t width, uint32_t height);
		void destroyAttachments();

		friend class GpuTask;

	  public:
		~GraphicsPipeline() { destroy(); }

		GraphicsPipeline(const GraphicsPipeline&)			 = delete;
		GraphicsPipeline& operator=(const GraphicsPipeline&) = delete;
		// Owned by their GpuTask and handed out by pointer: never moved.
		GraphicsPipeline(GraphicsPipeline&&)			= delete;
		GraphicsPipeline& operator=(GraphicsPipeline&&) = delete;

		void setVertexShader(const std::vector<uint32_t>& spvCode);
		void setFragmentShader(const std::vector<uint32_t>& spvCode);
		void setTaskShader(const std::vector<uint32_t>& spvCode);
		void setMeshShader(const std::vector<uint32_t>& spvCode);

		void setVertexInputState(const VkPipelineVertexInputStateCreateInfo& vertexInputInfo);
		void addVertexBinding(uint32_t binding, uint32_t stride, VkVertexInputRate inputRate = VK_VERTEX_INPUT_RATE_VERTEX);
		void addVertexAttribute(uint32_t location, uint32_t binding, VkFormat format, uint32_t offset);
		void setInputAssemblyState(const VkPipelineInputAssemblyStateCreateInfo& inputAssemblyInfo);
		void setViewport(uint32_t width, uint32_t height, float x = 0.0f, float y = 0.0f);
		void setRasterizer(VkPolygonMode   polygonMode = VK_POLYGON_MODE_FILL,
						   VkCullModeFlags cullMode	   = VK_CULL_MODE_BACK_BIT,
						   VkFrontFace	   frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE);
		void setMultisampling(VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT);
		void setDepthStencil(bool depthTestEnable = true, bool depthWriteEnable = true, VkCompareOp depthCompareOp = VK_COMPARE_OP_LESS);
		void setColorBlendAttachment(bool				   blendEnable	  = false,
									 VkColorComponentFlags colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
																			VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT);
		void setColorFormat(VkFormat format);
		void setDepthFormat(VkFormat format);
		// Without depth (fullscreen passes): no depth image is made and the render pass has no depth
		// attachment. Set before build(); a pipeline drawing in the pass of another follows that one.
		void setDepthEnabled(bool enabled) { depthEnabled_ = enabled; }
		bool hasDepth() const { return depthEnabled_; }
		void addPushConstantRange(VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size);

		void setColorAttachmentCount(uint32_t count);
		void setColorAttachmentFormat(uint32_t index, VkFormat format);

		void setOutputTarget(OutputTarget target);
		void setSurface(VkSurfaceKHR surface, std::function<VkExtent2D()> getDrawableSize);

		void setPresentMode(VkPresentModeKHR mode);
		void setSwapchainImageCount(uint32_t count);

		// Build this pipeline against the given descriptor manager set (default: first set)
		void setDescriptorSetIndex(uint32_t setIndex) { descriptorSetIndex_ = setIndex; }
		// Render at a fixed resolution instead of the task render size (e.g. shadow maps)
		void setFixedExtent(uint32_t width, uint32_t height) {
			fixedWidth_	 = width;
			fixedHeight_ = height;
		}
		// Viewport and scissor become dynamic state (e.g. to render several views into an atlas)
		void setDynamicViewport(bool dynamic) { dynamicViewport_ = dynamic; }
		// The depth attachment keeps its content between frames (cached shadow maps): the render pass
		// loads it, so the image must be in DEPTH_STENCIL_ATTACHMENT_OPTIMAL when the pass begins.
		void setPreserveDepth(bool preserve) { preserveDepth_ = preserve; }
		// Hardware depth bias (shadow maps); zero factors disable it
		void setDepthBias(float constantFactor, float slopeFactor) {
			rasterizer_.depthBiasEnable			= (constantFactor != 0.0f || slopeFactor != 0.0f) ? VK_TRUE : VK_FALSE;
			rasterizer_.depthBiasConstantFactor = constantFactor;
			rasterizer_.depthBiasSlopeFactor	= slopeFactor;
		}

		// Offscreen targets with a dynamic viewport only: new attachments, same pipeline
		bool resize(uint32_t width, uint32_t height);

		// oldSwapchain: the one being replaced (presentation goes on with its images until the new one is used).
		bool createSwapchain(VkSwapchainKHR oldSwapchain = VK_NULL_HANDLE);
		bool recreateSwapchain();
		// Rebuilds the swapchain when the window changed size; false while it has no area (minimized).
		bool followWindowSize();
		void destroySwapchain();

		VkFramebuffer  getSwapchainFramebuffer(uint32_t index) const;
		uint32_t	   getSwapchainImageCount() const;
		VkImage		   getSwapchainImage(uint32_t index) const;
		VkSwapchainKHR getSwapchain() const { return swapchain_; }
		VkSurfaceKHR   getSurface() const { return surface_; }
		VkSemaphore	   getImageAvailableSemaphore() const {
			   return !imageAvailableSemaphores_.empty() ? imageAvailableSemaphores_[currentFrame_].get() : VK_NULL_HANDLE;
		}
		VkSemaphore getRenderFinishedSemaphore(uint32_t imageIndex) const {
			return imageIndex < renderFinishedSemaphores_.size() ? renderFinishedSemaphores_[imageIndex].get() : VK_NULL_HANDLE;
		}
		VkFence	 getInFlightFence() const { return !inFlightFences_.empty() ? inFlightFences_[currentFrame_].get() : VK_NULL_HANDLE; }
		uint32_t getCurrentFrame() const { return currentFrame_; }
		void	 advanceFrame() { currentFrame_ = (currentFrame_ + 1) % maxFramesInFlight_; }

		const std::string& getName() const { return name_; }
		VkPipeline		   getPipeline() const { return pipeline_; }
		VkPipelineLayout   getLayout() const { return pipelineLayout_; }
		// Its own, or that of the pipeline it draws in (sharePassOf).
		VkRenderPass	   getRenderPass() const { return passOwner_ ? passOwner_->getRenderPass() : renderPass_.get(); }
		VkFramebuffer	   getFramebuffer() const { return framebuffer_; }
		VkImage			   getColorImage(uint32_t index = 0) const { return index < colorImages_.size() ? colorImages_[index].getHandle() : VK_NULL_HANDLE; }
		VkImageView		   getColorImageView(uint32_t index = 0) const { return index < colorImages_.size() ? colorImages_[index].getView() : VK_NULL_HANDLE; }
		VkImage			   getDepthImage() const { return depthImage_.getHandle(); }
		VkImageView		   getDepthImageView() const { return depthImage_.getView(); }
		// Index of the depth image in the bindless table (descriptor::BINDLESS_SET), read in
		// SHADER_READ_ONLY_OPTIMAL; BINDLESS_INVALID_INDEX without depth. Stays the same after resize().
		uint32_t		   getDepthBindlessIndex() const { return depthBindlessIndex_; }
		VkFormat	 getColorFormat(uint32_t index = 0) const { return index < colorFormats_.size() ? colorFormats_[index] : VK_FORMAT_UNDEFINED; }
		uint32_t	 getColorAttachmentCount() const { return colorAttachmentCount_; }
		uint32_t	 getWidth() const { return width_; }
		uint32_t	 getHeight() const { return height_; }
		device::GPU* getGPU() const { return gpu_; }

		void setEnabled(bool enabled) { enabled_ = enabled; }
		bool isEnabled() const { return enabled_; }

		bool isUsingMeshShader() const { return useMeshShader_; }
		bool isMeshShaderSupported() const { return gpu_ && gpu_->meshShaderSupported; }

		// Waits for the swapchain frames still in flight.
		void waitFramesInFlight();

		// Copy of color attachment 0 (offscreen target), read after the frames already submitted to the
		// graphics queue. Formats of 1 to 16 bytes per pixel.
		std::optional<Buffer> getOutputImageToBuffer();
		void destroy();
		bool build(VkDescriptorSetLayout descriptorSetLayout, uint32_t width, uint32_t height);
	};

} // namespace renderApi::gpuTask

#endif

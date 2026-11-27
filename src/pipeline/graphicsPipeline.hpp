#ifndef GRAPHICS_PIPELINE_HPP
#define GRAPHICS_PIPELINE_HPP

#include "device/renderDevice.hpp"

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include <vulkan/vulkan_core.h>

struct SDL_Window;

namespace renderApi {
	class Buffer;
	enum class BufferType;
} // namespace renderApi

namespace renderApi::gpuTask {

	class GpuTask;

	enum class OutputTarget { BUFFER, SDL_SURFACE };

	class GraphicsPipeline {
	  public:
		GraphicsPipeline(device::GPU* gpu, const std::string& name);

	  private:
		device::GPU* gpu_ = nullptr;
		std::string	 name_;

		VkShaderModule	 vertexShader_	 = VK_NULL_HANDLE;
		VkShaderModule	 fragmentShader_ = VK_NULL_HANDLE;
		VkShaderModule	 taskShader_	 = VK_NULL_HANDLE;
		VkShaderModule	 meshShader_	 = VK_NULL_HANDLE;
		VkPipeline		 pipeline_		 = VK_NULL_HANDLE;
		VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
		VkRenderPass	 renderPass_	 = VK_NULL_HANDLE;
		VkFramebuffer	 framebuffer_	 = VK_NULL_HANDLE;
		VkFence			 renderFence_	 = VK_NULL_HANDLE;
		std::mutex		 imageMutex_;

		VkPipelineVertexInputStateCreateInfo   vertexInputInfo_{};
		VkPipelineInputAssemblyStateCreateInfo inputAssemblyInfo_{};
		VkPipelineViewportStateCreateInfo	   viewportInfo_{};
		VkPipelineRasterizationStateCreateInfo rasterizer_{};
		VkPipelineMultisampleStateCreateInfo   multisampling_{};
		VkPipelineDepthStencilStateCreateInfo  depthStencil_{};
		VkPipelineColorBlendStateCreateInfo	   colorBlending_{};
		VkPipelineColorBlendAttachmentState	   colorBlendAttachment_{};

		std::vector<VkPipelineShaderStageCreateInfo> shaderStages_;

		std::vector<VkVertexInputAttributeDescription> vertexAttributes_;
		std::vector<VkVertexInputBindingDescription>   vertexBindings_;

		std::vector<VkPushConstantRange> pushConstantRanges_;

		VkViewport viewport_{};
		VkRect2D   scissor_{};

		VkFormat	   depthFormat_		 = VK_FORMAT_D32_SFLOAT;
		VkImage		   depthImage_		 = VK_NULL_HANDLE;
		VkImageView	   depthImageView_	 = VK_NULL_HANDLE;
		VkDeviceMemory depthImageMemory_ = VK_NULL_HANDLE;
		uint32_t	   width_			 = 0;
		uint32_t	   height_			 = 0;

		std::vector<VkFormat>		colorFormats_;
		std::vector<VkImage>		colorImages_;
		std::vector<VkImageView>	colorImageViews_;
		std::vector<VkDeviceMemory> colorImageMemories_;
		uint32_t					colorAttachmentCount_ = 1;

		bool enabled_		= true;
		bool useMeshShader_ = false;

		OutputTarget			   outputTarget_ = OutputTarget::BUFFER;
		SDL_Window*				   window_		 = nullptr;
		VkSurfaceKHR			   surface_		 = VK_NULL_HANDLE;
		VkSwapchainKHR			   swapchain_	 = VK_NULL_HANDLE;
		std::vector<VkImage>	   swapchainImages_;
		std::vector<VkImageView>   swapchainImageViews_;
		std::vector<VkFramebuffer> swapchainFramebuffers_;

		std::vector<VkSemaphore> imageAvailableSemaphores_; // Per frame for acquire
		std::vector<VkSemaphore> renderFinishedSemaphores_; // Per image for present
		std::vector<VkFence>	 inFlightFences_;
		std::vector<VkFence>	 imagesInFlight_; // Track which fence is using which image
		uint32_t				 currentFrame_		= 0;
		uint32_t				 maxFramesInFlight_ = 3;

		VkPresentModeKHR preferredPresentMode_ = VK_PRESENT_MODE_IMMEDIATE_KHR;
		uint32_t		 requestedImageCount_  = 0;
		VkExtent2D		 windowExtent_{}; // drawable size of the window when the swapchain was made

		// Optional overrides applied by GpuTask::build
		std::optional<uint32_t> descriptorSetIndex_; // use this descriptor manager set instead of set 0
		uint32_t				fixedWidth_	 = 0;	 // 0 = task render size
		uint32_t				fixedHeight_ = 0;
		bool					dynamicViewport_ = false; // viewport/scissor set with vkCmdSet* while recording
		bool					preserveDepth_	 = false; // depth attachment loaded instead of cleared

		bool createDepthResources();
		void destroyDepthResources();
		bool createSwapchainFramebuffers();
		bool createAttachments(uint32_t width, uint32_t height);
		void destroyAttachments();

		friend class GpuTask;

	  public:
		~GraphicsPipeline();

		GraphicsPipeline(const GraphicsPipeline&)			 = delete;
		GraphicsPipeline& operator=(const GraphicsPipeline&) = delete;
		GraphicsPipeline(GraphicsPipeline&& other) noexcept;
		GraphicsPipeline& operator=(GraphicsPipeline&& other) noexcept;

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
		void addPushConstantRange(VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size);

		void setColorAttachmentCount(uint32_t count);
		void setColorAttachmentFormat(uint32_t index, VkFormat format);

		void setOutputTarget(OutputTarget target);
		void setSDLWindow(SDL_Window* window);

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

		bool createSwapchain();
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
			   return !imageAvailableSemaphores_.empty() ? imageAvailableSemaphores_[currentFrame_] : VK_NULL_HANDLE;
		}
		VkSemaphore getRenderFinishedSemaphore(uint32_t imageIndex) const {
			return imageIndex < renderFinishedSemaphores_.size() ? renderFinishedSemaphores_[imageIndex] : VK_NULL_HANDLE;
		}
		VkFence	 getInFlightFence() const { return !inFlightFences_.empty() ? inFlightFences_[currentFrame_] : VK_NULL_HANDLE; }
		uint32_t getCurrentFrame() const { return currentFrame_; }
		void	 advanceFrame() { currentFrame_ = (currentFrame_ + 1) % maxFramesInFlight_; }

		const std::string& getName() const { return name_; }
		VkPipeline		   getPipeline() const { return pipeline_; }
		VkPipelineLayout   getLayout() const { return pipelineLayout_; }
		VkRenderPass	   getRenderPass() const { return renderPass_; }
		VkFramebuffer	   getFramebuffer() const { return framebuffer_; }
		VkImage			   getColorImage(uint32_t index = 0) const { return index < colorImages_.size() ? colorImages_[index] : VK_NULL_HANDLE; }
		VkImageView		   getColorImageView(uint32_t index = 0) const { return index < colorImageViews_.size() ? colorImageViews_[index] : VK_NULL_HANDLE; }
		VkImage			   getDepthImage() const { return depthImage_; }
		VkImageView		   getDepthImageView() const { return depthImageView_; }
		VkFormat	 getColorFormat(uint32_t index = 0) const { return index < colorFormats_.size() ? colorFormats_[index] : VK_FORMAT_UNDEFINED; }
		uint32_t	 getColorAttachmentCount() const { return colorAttachmentCount_; }
		uint32_t	 getWidth() const { return width_; }
		uint32_t	 getHeight() const { return height_; }
		device::GPU* getGPU() const { return gpu_; }

		void setEnabled(bool enabled) { enabled_ = enabled; }
		bool isEnabled() const { return enabled_; }

		bool isUsingMeshShader() const { return useMeshShader_; }
		bool isMeshShaderSupported() const { return gpu_ && gpu_->meshShaderSupported; }

		VkFence getRenderFence() const { return renderFence_; }

		std::optional<Buffer> getOutputImageToBuffer();

		void destroy();

		bool build(VkDescriptorSetLayout descriptorSetLayout, uint32_t width, uint32_t height);
	};

} // namespace renderApi::gpuTask

#endif

#ifndef GPUTASK_HPP
#define GPUTASK_HPP

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <vulkan/vulkan_core.h>

#include "descriptor/descriptorSetManager.hpp"
#include "query/queryPool.hpp"
#include "utils/vkHandle.hpp"

namespace renderApi {
	class Buffer;
	enum class BufferType;
}

namespace renderApi::device {
	struct GPU;
}

namespace renderApi::gpuTask {

	class ComputePipeline;
	class GraphicsPipeline;

	class GpuTask {
		friend class ComputePipeline;

	  public:
		using RecordingCallback = std::function<void(VkCommandBuffer, uint32_t frameIndex, uint32_t imageIndex)>;

	  private:
		std::string	 name_;
		device::GPU* gpu_;

		descriptor::DescriptorSetManager descriptorManager_;
		bool							 useDescriptorManager_ = false;
		bool							 setFromBuffers_	   = false; // set 0 was made by build() from addBuffer()
		bool usesDescriptorManager() const { return useDescriptorManager_ && descriptorManager_.getSetCount() > 0; }
		// The set a pipeline uses, bound as its set 0, or VK_NULL_HANDLE.
		VkDescriptorSet descriptorSetFor(const GraphicsPipeline& pipeline);

		query::QueryPool queryPool_;

		vk::CommandPool				 commandPool_;
		std::vector<VkCommandBuffer> commandBuffers_; // freed with their pool
		vk::Fence					 fence_;		 // the frame in flight, without a swapchain
		uint32_t					 currentFrame_ = 0; // frame in flight being recorded
		// With a swapchain, frames follow the swapchain's (up to its frames in flight); without one, a
		// frame is waited for before the next one, and frame 0 is always used.
		static constexpr uint32_t	 maxFramesInFlight_ = 3;
		uint32_t					 framesInFlight_	= 1; // set by build(): maxFramesInFlight_ with a swapchain

		// One buffer per frame in flight for those recorded every frame (one per pipeline, made by
		// build()), a single one for those the user records once.
		struct SecondaryCommandBuffer {
			std::string					 name;
			std::vector<VkCommandBuffer> buffers;
			bool						 enabled   = true;
			bool						 automatic = false;
		};
		std::vector<SecondaryCommandBuffer> secondaryCommandBuffers_;

		std::vector<RecordingCallback> recordingCallbacks_;
		std::vector<RecordingCallback> renderPassCallbacks_;
		std::atomic_bool			   useCustomRecording_ = false;

		std::vector<Buffer*>			buffers_;
		std::vector<VkShaderStageFlags> bufferStages_;

		std::vector<Buffer*> vertexBuffers_;
		Buffer*				 indexBuffer_	= nullptr;
		VkIndexType			 indexType_		= VK_INDEX_TYPE_UINT32;
		uint32_t			 indexCount_	= 0;
		uint32_t			 vertexCount_	= 3;
		uint32_t			 instanceCount_ = 1;
		uint32_t			 firstVertex_	= 0;
		uint32_t			 firstIndex_	= 0;
		int32_t				 vertexOffset_	= 0;
		uint32_t			 firstInstance_ = 0;

		Buffer*				 indirectBuffer_	= nullptr;
		uint32_t			 indirectDrawCount_	= 0;

		uint32_t meshTaskCountX_ = 0;
		uint32_t meshTaskCountY_ = 0;
		uint32_t meshTaskCountZ_ = 0;

		std::vector<std::unique_ptr<ComputePipeline>>  pipelines_;
		std::vector<std::unique_ptr<GraphicsPipeline>> graphicsPipelines_;

		struct PushConstantData {
			VkShaderStageFlags	 stageFlags;
			uint32_t			 offset;
			uint32_t			 size;
			std::vector<uint8_t> data;
		};
		std::vector<PushConstantData> pushConstants_;
		VkClearColorValue			  clearColor_ = {{0.0f, 0.0f, 0.0f, 1.0f}};

		std::atomic_bool isBuilt_ = false;
		std::atomic_bool enabled_	  = true;
		std::atomic_bool autoExecute_ = false;
		std::atomic_bool paced_			 = false;
		std::atomic_bool frameRequested_ = false;

		std::mutex executionMutex_;
		// What the GPU thread reads while recording, and the command pool: the setters take it too.
		// Recursive: callbacks run while recording may call the setters.
		std::recursive_mutex stateMutex_;

		// build() and destroy() run under executionMutex_, so never while the task executes.
		bool buildUnlocked(uint32_t renderWidth, uint32_t renderHeight);
		void destroyUnlocked();

		bool acquireFrame(bool usesSwapchain, uint32_t& imageIndex);
		void recordCommands(VkCommandBuffer commandBuffer, uint32_t imageIndex, bool usesSwapchain);
		bool submitFrame(VkCommandBuffer commandBuffer, uint32_t imageIndex, bool usesSwapchain);
		// An acquired swapchain image that will not be drawn is given back: presented unchanged.
		void abortFrame(uint32_t imageIndex);
		VkQueue queue() const;
		bool	usesSecondaries() const;

		void recordGraphicsInline(VkCommandBuffer commandBuffer, uint32_t imageIndex, bool usesSwapchain);
		void recordGraphicsSecondary(VkCommandBuffer commandBuffer, uint32_t imageIndex, bool usesSwapchain);
		void recordPipelineSecondary(VkCommandBuffer secondaryBuffer, GraphicsPipeline& pipeline);
		void bindGeometry(VkCommandBuffer commandBuffer);
		void drawPipeline(VkCommandBuffer commandBuffer, GraphicsPipeline& pipeline);
		void recordCompute(VkCommandBuffer commandBuffer);
		void beginGraphicsRenderPass(VkCommandBuffer commandBuffer, uint32_t imageIndex, bool usesSwapchain, VkSubpassContents contents);
		void drawMeshTasks(VkCommandBuffer commandBuffer);

	  public:
		GpuTask(const std::string& name, device::GPU* gpu);
		~GpuTask();

		GpuTask(const GpuTask&)			   = delete;
		GpuTask& operator=(const GpuTask&) = delete;

		// Buffer i is binding i of descriptor set 0 (uniform buffers as uniform, the others as storage).
		// Not with sets of the descriptor manager: use one or the other.
		void addBuffer(Buffer* buffer, VkShaderStageFlags stageFlags = VK_SHADER_STAGE_COMPUTE_BIT);
		void addVertexBuffer(Buffer* buffer);
		void setIndexBuffer(Buffer* buffer, VkIndexType indexType = VK_INDEX_TYPE_UINT32);
		void setDrawParams(uint32_t vertexCount, uint32_t instanceCount = 1, uint32_t firstVertex = 0, uint32_t firstInstance = 0);
		void setIndexedDrawParams(
				uint32_t indexCount, uint32_t instanceCount = 1, uint32_t firstIndex = 0, int32_t vertexOffset = 0, uint32_t firstInstance = 0);
		void setIndirectDrawBuffer(Buffer* buffer, uint32_t drawCount);
		void setMeshTaskCount(uint32_t x, uint32_t y = 1, uint32_t z = 1);
		void removeBuffer(Buffer* buffer);
		void clearBuffers();

		// Kept for every frame until changed. A range with the same stages and offset is replaced, others are added.
		void pushConstants(VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size, const void* data);
		void clearPushConstants();
		void setClearColor(float r, float g, float b, float a = 1.0f);

		void addRecordingCallback(RecordingCallback callback);
		void clearRecordingCallbacks();
		void addRenderPassCallback(RecordingCallback callback);
		void clearRenderPassCallbacks();
		void setUseCustomRecording(bool useCustom) { useCustomRecording_ = useCustom; }
		bool isUsingCustomRecording() const { return useCustomRecording_; }

		// For recording callbacks: the render pass of the first pipeline, on the swapchain image when there is one.
		void beginDefaultRenderPass(VkCommandBuffer commandBuffer, uint32_t imageIndex);
		void endDefaultRenderPass(VkCommandBuffer commandBuffer);

		GraphicsPipeline* getGraphicsPipeline(size_t index = 0) const {
			return index < graphicsPipelines_.size() ? graphicsPipelines_[index].get() : nullptr;
		}

		// Recorded once by recordSecondaryCommandBuffer() (in the render pass of the first pipeline), then
		// run every frame after the pipelines while enabled.
		VkCommandBuffer createSecondaryCommandBuffer(const std::string& name);
		void			recordSecondaryCommandBuffer(const std::string& name, RecordingCallback callback);
		// Runs the enabled secondary buffers the user recorded (for recording callbacks).
		void			executeSecondaryCommandBuffers(VkCommandBuffer primaryCmd);
		void			enableSecondaryCommandBuffer(const std::string& name, bool enable = true);
		void			destroySecondaryCommandBuffer(const std::string& name);

		descriptor::DescriptorSetManager* getDescriptorManager();
		void							  enableDescriptorManager(bool enable = true);

		query::QueryPool* createQueryPool(uint32_t queryCount = 64);
		query::QueryPool* getQueryPool() { return queryPool_.isValid() ? &queryPool_ : nullptr; }

		// Before build() only (nullptr after): the GPU thread goes through the pipelines.
		ComputePipeline*  createComputePipeline(const std::string& name);
		GraphicsPipeline* createGraphicsPipeline(const std::string& name);

		bool build(uint32_t renderWidth = 0, uint32_t renderHeight = 0);
		// Releases what build() made, once no frame of the task is running. The pipelines, buffers,
		// descriptor sets and query pool stay as they were set up, so the task can be changed and
		// built again; the secondary buffers the user made are gone and must be made again.
		void destroy();

		void execute();
		// Waits for every frame still in flight, swapchain frames included.
		void wait();
		// Waits for the frame without swapchain only: swapchain frames stay in flight, their fences
		// being waited for before they are reused (what the GPU thread does after each run).
		void waitOffscreenFrame();
		// Stops the task: once it returns, no frame of it runs or is in flight.
		void pause();

		bool			   isBuilt() const { return isBuilt_; }
		VkCommandBuffer	   getCommandBuffer() const { return !commandBuffers_.empty() ? commandBuffers_[currentFrame_] : VK_NULL_HANDLE; }
		const std::string&	  getName() const { return name_; }
		device::GPU*		  getGPU() const { return gpu_; }

		void setEnabled(bool enabled) { enabled_ = enabled; }
		bool isEnabled() const { return enabled_; }

		void setAutoExecute(bool autoExecute) { autoExecute_ = autoExecute; }
		bool isAutoExecute() const { return autoExecute_; }
		// A paced task is run by the GPU thread only when a frame was asked for, once per request
		// (requests made before it ran count once); one that is not runs on every turn of the GPU
		// thread, as fast as the GPU goes.
		void setPaced(bool paced) { paced_ = paced; }
		void requestFrame() { frameRequested_ = true; }
		// Whether the GPU thread runs it now: always unpaced, else when a frame is asked for (taken).
		bool takeFrame() { return !paced_ || frameRequested_.exchange(false); }

		void registerWithGPU();
		// Once it returns, the GPU thread no longer runs the task (it runs tasks under the task lock).
		void unregisterFromGPU();
	};

}

#endif

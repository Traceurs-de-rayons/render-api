#ifndef VK_HANDLE_HPP
#define VK_HANDLE_HPP

#include <utility>
#include <vulkan/vulkan_core.h>

namespace renderApi::vk {

	// Owns one Vulkan object and destroys it with the device (or instance) that made it.
	// Move-only: the moved-from handle is empty, so the object is destroyed exactly once.
	//
	//   vk::Fence fence;
	//   vkCreateFence(device, &info, nullptr, fence.replace(device));
	//   vkWaitForFences(device, 1, fence.ptr(), VK_TRUE, UINT64_MAX);
	template <typename T, typename Owner, void (*Destroy)(Owner, T, const VkAllocationCallbacks*)>
	class Handle {
	  public:
		Handle() = default;
		Handle(Owner owner, T handle) noexcept : owner_(owner), handle_(handle) {}
		~Handle() { reset(); }

		Handle(const Handle&)			 = delete;
		Handle& operator=(const Handle&) = delete;

		Handle(Handle&& other) noexcept : owner_(other.owner_), handle_(std::exchange(other.handle_, VK_NULL_HANDLE)) {}
		Handle& operator=(Handle&& other) noexcept {
			if (this != &other) {
				reset();
				owner_	= other.owner_;
				handle_ = std::exchange(other.handle_, VK_NULL_HANDLE);
			}
			return *this;
		}

		// Destroys what it held and gives the slot a vkCreate* / vkAllocate* call fills.
		T* replace(Owner owner) noexcept {
			reset();
			owner_ = owner;
			return &handle_;
		}

		void reset() noexcept {
			if (handle_ != VK_NULL_HANDLE) {
				Destroy(owner_, handle_, nullptr);
				handle_ = VK_NULL_HANDLE;
			}
		}

		T		 get() const noexcept { return handle_; }
		operator T() const noexcept { return handle_; }
		// For the Vulkan calls that take an array: a single handle is an array of one.
		const T* ptr() const noexcept { return &handle_; }

	  private:
		Owner owner_  = VK_NULL_HANDLE;
		T	  handle_ = VK_NULL_HANDLE;
	};

	template <typename T, void (*Destroy)(VkDevice, T, const VkAllocationCallbacks*)>
	using DeviceHandle = Handle<T, VkDevice, Destroy>;

	using Buffer			  = DeviceHandle<VkBuffer, vkDestroyBuffer>;
	using DeviceMemory		  = DeviceHandle<VkDeviceMemory, vkFreeMemory>; // unmaps it too
	using Image				  = DeviceHandle<VkImage, vkDestroyImage>;
	using ImageView			  = DeviceHandle<VkImageView, vkDestroyImageView>;
	using Sampler			  = DeviceHandle<VkSampler, vkDestroySampler>;
	using Fence				  = DeviceHandle<VkFence, vkDestroyFence>;
	using Semaphore			  = DeviceHandle<VkSemaphore, vkDestroySemaphore>;
	using CommandPool		  = DeviceHandle<VkCommandPool, vkDestroyCommandPool>; // frees its command buffers
	using DescriptorPool	  = DeviceHandle<VkDescriptorPool, vkDestroyDescriptorPool>; // frees its sets
	using DescriptorSetLayout = DeviceHandle<VkDescriptorSetLayout, vkDestroyDescriptorSetLayout>;
	using QueryPool			  = DeviceHandle<VkQueryPool, vkDestroyQueryPool>;
	using ShaderModule		  = DeviceHandle<VkShaderModule, vkDestroyShaderModule>;
	using PipelineLayout	  = DeviceHandle<VkPipelineLayout, vkDestroyPipelineLayout>;
	using Pipeline			  = DeviceHandle<VkPipeline, vkDestroyPipeline>;
	using RenderPass		  = DeviceHandle<VkRenderPass, vkDestroyRenderPass>;
	using Framebuffer		  = DeviceHandle<VkFramebuffer, vkDestroyFramebuffer>;
	using Swapchain			  = DeviceHandle<VkSwapchainKHR, vkDestroySwapchainKHR>;

	using Surface = Handle<VkSurfaceKHR, VkInstance, vkDestroySurfaceKHR>;

	// Owns a VkInstance or a VkDevice, which nothing else made them: everything made from it
	// must be destroyed before it is.
	template <typename T, void (*Destroy)(T, const VkAllocationCallbacks*)>
	class RootHandle {
	  public:
		RootHandle() = default;
		~RootHandle() { reset(); }

		RootHandle(const RootHandle&)			 = delete;
		RootHandle& operator=(const RootHandle&) = delete;

		RootHandle(RootHandle&& other) noexcept : handle_(std::exchange(other.handle_, VK_NULL_HANDLE)) {}
		RootHandle& operator=(RootHandle&& other) noexcept {
			if (this != &other) {
				reset();
				handle_ = std::exchange(other.handle_, VK_NULL_HANDLE);
			}
			return *this;
		}

		// Destroys what it held and gives the slot vkCreateInstance / vkCreateDevice fills.
		T* replace() noexcept {
			reset();
			return &handle_;
		}

		void reset() noexcept {
			if (handle_ != VK_NULL_HANDLE) {
				Destroy(handle_, nullptr);
				handle_ = VK_NULL_HANDLE;
			}
		}

		T get() const noexcept { return handle_; }
		operator T() const noexcept { return handle_; }

	  private:
		T handle_ = VK_NULL_HANDLE;
	};

	using Instance = RootHandle<VkInstance, vkDestroyInstance>;
	using Device   = RootHandle<VkDevice, vkDestroyDevice>;

}

#endif

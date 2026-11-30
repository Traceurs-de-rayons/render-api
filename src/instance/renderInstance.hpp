#ifndef RENDER_INSTANCE_HPP
#define RENDER_INSTANCE_HPP

#include "renderDevice.hpp"
#include "utils.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace renderApi::instance {

	enum InitInstanceResult {
		INIT_VK_INSTANCE_SUCCESS  = 0,
		EXTENSIONS_NOT_AVAILABLE  = 1,
		VK_GET_EXTENSION_FAILED	  = 2,
		VK_CREATE_INSTANCE_FAILED = 3
	};

	struct Config {
		std::string appName		  = "Default";
		uint32_t	appVersion	  = VK_MAKE_VERSION(0, 0, 0);
		std::string engineName	  = "Default";
		uint32_t	engineVersion = VK_MAKE_VERSION(0, 0, 0);
		uint32_t	apiVersion	  = VK_API_VERSION_1_3;
		std::string instanceName  = generateRandomString();

		std::vector<const char*> extensions;
		std::vector<const char*> layers;

		VkInstanceCreateFlags flags = 0;

		static Config DebugDefault(std::string appName) {
			Config c;
			c.appName = appName + "Debug";
			c.layers  = {"VK_LAYER_KHRONOS_validation"};
			return (c);
		}

		static Config ReleaseDefault(std::string appName) {
			Config c;
			c.appName = appName;
			return (c);
		}
	};

	class RenderInstance {
	  private:
		vk::Instance							  instance_; // declared first: destroyed after the GPUs
		Config									  config_;
		std::vector<std::unique_ptr<device::GPU>> gpus_; // a GPU holds a thread and mutexes: it never moves

	  public:
		// Throws std::runtime_error when Vulkan cannot make the instance.
		explicit RenderInstance(const Config& config);

		RenderInstance(const RenderInstance&)			 = delete;
		RenderInstance& operator=(const RenderInstance&) = delete;

		// Handed out by pointer (getInstance()) and holding GPUs that point back to it: never moved.
		RenderInstance(RenderInstance&&)			= delete;
		RenderInstance& operator=(RenderInstance&&) = delete;

		device::InitDeviceResult addGPU(const device::Config& config = device::Config());

		VkInstance										 getInstance() const { return instance_; }
		const Config&									 getConfig() const { return config_; }
		const std::vector<std::unique_ptr<device::GPU>>& getGPUs() const { return gpus_; }
		device::GPU* getGPU(int index) const { return gpus_.size() <= static_cast<size_t>(index) ? nullptr : gpus_[index].get(); }
		device::GPU* getGPU(const std::string& name) const {
			for (const auto& gpu : gpus_)
				if (gpu->name == name)
					return gpu.get();
			return nullptr;
		}
	};

	bool isInstanceExtensionAvailable(const char* extensionName);
};

#endif

#include "renderInstance.hpp"

#include "renderDevice.hpp"
#include "utils/extMeshShaderCompat.hpp"

#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>

using namespace renderApi::instance;
using namespace renderApi::device;

InitDeviceResult RenderInstance::addGPU(const device::Config& config) {
	if (!instance_) return RENDER_INSTANCE_NULL;

	auto gpu = std::make_unique<GPU>();

	gpu->instance		= instance_;
	gpu->physicalDevice = config.physicalDevice;
	gpu->name			= config.name;

	if (gpu->physicalDevice == VK_NULL_HANDLE) {
		gpu->physicalDevice = renderApi::device::selectBestPhysicalDevice(instance_);
		if (gpu->physicalDevice == VK_NULL_HANDLE) return NO_PHYSICAL_DEVICE_FOUND;
	}

	// The features read and enabled below are those of Vulkan 1.2.
	VkPhysicalDeviceProperties deviceProperties;
	vkGetPhysicalDeviceProperties(gpu->physicalDevice, &deviceProperties);
	if (deviceProperties.apiVersion < VK_API_VERSION_1_2) {
		std::cerr << "GPU Error: " << deviceProperties.deviceName << " supports Vulkan " << VK_API_VERSION_MAJOR(deviceProperties.apiVersion) << "."
				  << VK_API_VERSION_MINOR(deviceProperties.apiVersion) << ", 1.2 is needed" << std::endl;
		return FEATURES_NOT_SUPPORTED;
	}

	const QueueFamilies families = findQueueFamilies(gpu->physicalDevice);
	gpu->queueFamilies			 = families;

	// What each role asks for, and where its queues go once the device exists.
	struct Role {
		int					  family;
		uint32_t			  count;
		std::vector<VkQueue>* queues;
	};
	// A GPU without a graphics or compute queue could run nothing: it gets one graphics queue.
	uint32_t graphicsCount = config.graphics;
	if (graphicsCount == 0 && config.compute == 0 && families.graphicsFamily >= 0)
		graphicsCount = 1;
	const Role roles[] = {
			{families.graphicsFamily, graphicsCount, &gpu->graphicsQueues},
			{families.computeFamily, config.compute, &gpu->computeQueues},
			{families.transferFamily, config.transfer, &gpu->transferQueues},
	};

	// Roles on the same family share it: the family gives them all their queues, or the device fails.
	std::map<int, uint32_t> familyQueueCount;
	for (const Role& role : roles)
		if (role.family >= 0 && role.count > 0)
			familyQueueCount[role.family] += role.count;

	uint32_t queueFamilyCount = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(gpu->physicalDevice, &queueFamilyCount, nullptr);
	std::vector<VkQueueFamilyProperties> queueFamilyProperties(queueFamilyCount);
	vkGetPhysicalDeviceQueueFamilyProperties(gpu->physicalDevice, &queueFamilyCount, queueFamilyProperties.data());

	for (const auto& [familyIndex, requested] : familyQueueCount) {
		const uint32_t available = queueFamilyProperties[familyIndex].queueCount;
		if (requested > available) {
			std::cerr << "GPU Error: Requested " << requested << " queues for family " << familyIndex << " but only " << available
					  << " available." << std::endl;
			std::cerr << "  Reduce your queue request or use a GPU with more queues." << std::endl;
			return VK_CREATE_DEVICE_FAILED;
		}
	}

	std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;
	std::vector<std::vector<float>>		 queuePriorities;
	queuePriorities.reserve(familyQueueCount.size()); // the create infos point into it

	for (const auto& [familyIndex, count] : familyQueueCount) {
		queuePriorities.emplace_back(count, 1.0f);

		VkDeviceQueueCreateInfo queueInfo{};
		queueInfo.sType			   = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
		queueInfo.queueFamilyIndex = familyIndex;
		queueInfo.queueCount	   = count;
		queueInfo.pQueuePriorities = queuePriorities.back().data();
		queueCreateInfos.push_back(queueInfo);
	}

	uint32_t availableExtCount = 0;
	vkEnumerateDeviceExtensionProperties(gpu->physicalDevice, nullptr, &availableExtCount, nullptr);
	std::vector<VkExtensionProperties> availableExts(availableExtCount);
	vkEnumerateDeviceExtensionProperties(gpu->physicalDevice, nullptr, &availableExtCount, availableExts.data());

	bool						hasMeshShaderExt = false;
	std::vector<const char*> deviceExtensions;
	for (const auto& ext : availableExts) {
		if (std::string(ext.extensionName) == VK_KHR_SWAPCHAIN_EXTENSION_NAME)
			deviceExtensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
		if (std::string(ext.extensionName) == VK_EXT_MESH_SHADER_EXTENSION_NAME)
			hasMeshShaderExt = true;
	}

	// What the card supports: a feature is only turned on when it is there.
	VkPhysicalDeviceMeshShaderFeaturesEXT supportedMesh{};
	supportedMesh.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
	VkPhysicalDeviceVulkan12Features supported12{};
	supported12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
	supported12.pNext = hasMeshShaderExt ? &supportedMesh : nullptr;
	VkPhysicalDeviceVulkan11Features supported11{};
	supported11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
	supported11.pNext = &supported12;
	VkPhysicalDeviceFeatures2 supported{};
	supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
	supported.pNext = &supported11;
	vkGetPhysicalDeviceFeatures2(gpu->physicalDevice, &supported);

	// The library cannot work without these: buffers are read by address, textures through bindless arrays.
	const std::pair<VkBool32, const char*> required[] = {
			{supported12.bufferDeviceAddress, "bufferDeviceAddress"},
			{supported12.descriptorIndexing, "descriptorIndexing"},
			{supported12.runtimeDescriptorArray, "runtimeDescriptorArray"},
			{supported12.descriptorBindingPartiallyBound, "descriptorBindingPartiallyBound"},
			{supported12.descriptorBindingSampledImageUpdateAfterBind, "descriptorBindingSampledImageUpdateAfterBind"},
			{supported12.shaderSampledImageArrayNonUniformIndexing, "shaderSampledImageArrayNonUniformIndexing"},
			// The bindless table is written while frames that bind it are in flight.
			{supported12.descriptorBindingUpdateUnusedWhilePending, "descriptorBindingUpdateUnusedWhilePending"},
	};
	for (const auto& [has, featureName] : required) {
		if (!has) {
			std::cerr << "GPU Error: the device does not support " << featureName << std::endl;
			return FEATURES_NOT_SUPPORTED;
		}
	}

	VkPhysicalDeviceVulkan12Features vulkan12Features{};
	vulkan12Features.sType										  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
	vulkan12Features.bufferDeviceAddress						  = VK_TRUE;
	vulkan12Features.descriptorIndexing							  = VK_TRUE;
	vulkan12Features.runtimeDescriptorArray						  = VK_TRUE;
	vulkan12Features.descriptorBindingPartiallyBound			  = VK_TRUE;
	vulkan12Features.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
	vulkan12Features.shaderSampledImageArrayNonUniformIndexing	  = VK_TRUE;
	vulkan12Features.descriptorBindingUpdateUnusedWhilePending	  = VK_TRUE;
	vulkan12Features.descriptorBindingVariableDescriptorCount	  = supported12.descriptorBindingVariableDescriptorCount;

	VkPhysicalDeviceVulkan11Features vulkan11Features{};
	vulkan11Features.sType				  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
	vulkan11Features.shaderDrawParameters = supported11.shaderDrawParameters;
	vulkan11Features.pNext				  = &vulkan12Features;

	// Chained only when the extension is enabled: the structure is invalid without it.
	VkPhysicalDeviceMeshShaderFeaturesEXT meshShaderFeatures{};
	meshShaderFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
	if (hasMeshShaderExt && supportedMesh.meshShader) {
		meshShaderFeatures.meshShader = VK_TRUE;
		meshShaderFeatures.taskShader = supportedMesh.taskShader;
		deviceExtensions.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
		vulkan12Features.pNext = &meshShaderFeatures;
	}

	VkPhysicalDeviceFeatures deviceFeatures{};
	deviceFeatures.samplerAnisotropy		 = supported.features.samplerAnisotropy; // textures seen at a grazing angle stay sharp
	deviceFeatures.multiDrawIndirect		 = supported.features.multiDrawIndirect;
	deviceFeatures.drawIndirectFirstInstance = supported.features.drawIndirectFirstInstance; // the scene draws say which draw they are by their first instance
	if (!deviceFeatures.multiDrawIndirect || !deviceFeatures.drawIndirectFirstInstance)
		std::cerr << "GPU Warning: multiDrawIndirect or drawIndirectFirstInstance is not supported, indirect draws are limited" << std::endl;

	VkPhysicalDeviceFeatures2 deviceFeatures2{};
	deviceFeatures2.sType	 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
	deviceFeatures2.pNext	 = &vulkan11Features;
	deviceFeatures2.features = deviceFeatures;

	VkDeviceCreateInfo deviceCreateInfo{};
	deviceCreateInfo.sType					 = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
	deviceCreateInfo.pNext					 = &deviceFeatures2;
	deviceCreateInfo.queueCreateInfoCount	 = static_cast<uint32_t>(queueCreateInfos.size());
	deviceCreateInfo.pQueueCreateInfos		 = queueCreateInfos.data();
	deviceCreateInfo.pEnabledFeatures		 = nullptr;
	deviceCreateInfo.enabledExtensionCount	 = static_cast<uint32_t>(deviceExtensions.size());
	deviceCreateInfo.ppEnabledExtensionNames = deviceExtensions.empty() ? nullptr : deviceExtensions.data();

	VkResult result = vkCreateDevice(gpu->physicalDevice, &deviceCreateInfo, nullptr, gpu->device.replace());
	if (result != VK_SUCCESS) {
		return VK_CREATE_DEVICE_FAILED;
	}

	gpu->meshShaderSupported = meshShaderFeatures.meshShader == VK_TRUE;
	if (gpu->meshShaderSupported)
		gpu->cmdDrawMeshTasks = reinterpret_cast<PFN_vkCmdDrawMeshTasksEXT>(vkGetDeviceProcAddr(gpu->device, "vkCmdDrawMeshTasksEXT"));
	gpu->features			 = deviceFeatures;

	std::map<int, uint32_t> nextQueueIndex;
	for (const Role& role : roles) {
		if (role.family < 0)
			continue;
		for (uint32_t i = 0; i < role.count; i++) {
			VkQueue queue;
			vkGetDeviceQueue(gpu->device, role.family, nextQueueIndex[role.family]++, &queue);
			role.queues->push_back(queue);
		}
	}

	auto initResult = finishDeviceInitialization(*gpu, config.bindlessCapacity);
	if (initResult != INIT_DEVICE_SUCCESS) return initResult;

	std::cout << "GPU created: " << gpu->name << std::endl;
	std::cout << "  Graphics queues: " << gpu->graphicsQueues.size() << " (requested: " << config.graphics << ")" << std::endl;
	std::cout << "  Mesh shader: " << (gpu->meshShaderSupported ? "yes" : "no") << std::endl;
	std::cout << "  Compute queues: " << gpu->computeQueues.size() << " (requested: " << config.compute << ")" << std::endl;
	std::cout << "  Transfer queues: " << gpu->transferQueues.size() << " (requested: " << config.transfer << ")" << std::endl;

	try {
		gpu->running	= true;
		gpu->finishCode = std::async(std::launch::async, renderApi::device::gpuThreadLoop, std::ref(*gpu));
	} catch (const std::exception& e) {
		std::cerr << "Failed to initialize thread: " << e.what() << std::endl;
		return THREAD_INIT_FAILED;
	}

	gpus_.push_back(std::move(gpu));
	return INIT_DEVICE_SUCCESS;
}

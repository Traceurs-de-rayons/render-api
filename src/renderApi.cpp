#include "renderApi.hpp"

#include "renderDevice.hpp"
#include "renderInstance.hpp"

#include <deque>
#include <exception>
#include <iostream>
#include <string>
#include <vulkan/vulkan_core.h>

using namespace renderApi;
using namespace renderApi::instance;

namespace {
	std::deque<RenderInstance>& instances() {
		static std::deque<RenderInstance> instances;
		return instances;
	}
}

InitInstanceResult renderApi::initNewInstance(const Config& config) {
	try {
		for (const char* extension : config.extensions)
			if (!isInstanceExtensionAvailable(extension)) return EXTENSIONS_NOT_AVAILABLE;
	} catch (const std::exception& e) {
		std::cerr << "Error initializing render instance: " << e.what() << std::endl;
		return VK_GET_EXTENSION_FAILED;
	}

	try {
		instances().emplace_back(config);
	} catch (const std::exception& e) {
		std::cerr << "Error initializing render instance: " << e.what() << std::endl;
		return VK_CREATE_INSTANCE_FAILED;
	}
	return INIT_VK_INSTANCE_SUCCESS;
}

std::deque<instance::RenderInstance>& renderApi::getInstances() { return instances(); }

instance::RenderInstance* renderApi::getInstance(int index) {
	auto& all = instances();
	return index >= 0 && static_cast<size_t>(index) < all.size() ? &all[index] : nullptr;
}

instance::RenderInstance* renderApi::getInstance(const std::string& name) {
	for (auto& instance : instances()) {
		if (instance.getConfig().instanceName == name)
			return &instance;
	}

	return nullptr;
}

void renderApi::Api::cleanup() {
	instances().clear();
}

void renderApi::toggleRender() {
	for (auto& instance : instances()) {
	    for (auto& gpu : instance.getGPUs()) {
			gpu->renderEnabled = !gpu->renderEnabled;
		}
	}
}

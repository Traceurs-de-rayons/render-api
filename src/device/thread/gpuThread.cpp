#include "renderDevice.hpp"

#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <vulkan/vulkan_core.h>

using namespace renderApi::device;

// The tasks run under the task lock: code that changes what a task records (RenderGraph::resize in
// raster-core) takes that lock to be sure no frame is being recorded. Only the frames without a
// swapchain are waited for; swapchain frames stay in flight, their fences waited before reuse.
gpuLoopThreadResult renderApi::device::gpuThreadLoop(GPU& gpu) {
	while (gpu.running) {
		std::vector<renderApi::gpuTask::GpuTask*> tasksToWait;

		while (gpu.tasksLockRequests.load() > 0 && gpu.running)
			std::this_thread::yield();

		{
			std::lock_guard<std::mutex> lock(gpu.GpuTasksMutex);
			if (gpu.renderEnabled) {
				for (auto* task : gpu.GpuTasks) {
					if (task && task->isBuilt() && task->isEnabled() && task->isAutoExecute() && task->takeFrame()) {
						task->execute();
						tasksToWait.push_back(task);
					}
				}
				for (auto* task : tasksToWait)
					task->waitOffscreenFrame();
			}
		}

		if (tasksToWait.empty()) {
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		} else {
			std::this_thread::yield();
		}
	}
	return THREAD_LOOP_SUCCESS;
}

#include "queryPool.hpp"

#include "renderDevice.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vulkan/vulkan_core.h>

using namespace renderApi::query;

VkQueryType QueryPool::convertQueryType(QueryType type) const {
	switch (type) {
	case QueryType::TIMESTAMP:
		return VK_QUERY_TYPE_TIMESTAMP;
	case QueryType::OCCLUSION:
		return VK_QUERY_TYPE_OCCLUSION;
	case QueryType::PIPELINE_STATISTICS:
		return VK_QUERY_TYPE_PIPELINE_STATISTICS;
	}
	return VK_QUERY_TYPE_TIMESTAMP;
}

QueryPool::QueryPool(device::GPU* gpu, QueryType type, uint32_t queryCount, uint32_t frameCount)
	: gpu_(gpu), queryCount_(queryCount), type_(type) {
	if (!gpu_ || !gpu_->device)
		throw std::runtime_error("QueryPool: GPU not initialized");
	if (queryCount == 0 || frameCount == 0)
		throw std::runtime_error("QueryPool: no query");

	// Get timestamp period from physical device properties
	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(gpu_->physicalDevice, &properties);
	timestampPeriod_ = properties.limits.timestampPeriod;

	VkQueryPoolCreateInfo poolInfo{};
	poolInfo.sType		= VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
	poolInfo.queryType	= convertQueryType(type_);
	poolInfo.queryCount = queryCount_ * frameCount;

	if (type_ == QueryType::PIPELINE_STATISTICS) {
		poolInfo.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
									  VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
									  VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
									  VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
									  VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
	}

	if (vkCreateQueryPool(gpu_->device, &poolInfo, nullptr, queryPool_.replace(gpu_->device)) != VK_SUCCESS)
		throw std::runtime_error("QueryPool: failed to create the pool");

	frames_.resize(frameCount);
}

QueryPool renderApi::query::createTimestampPool(device::GPU* gpu, uint32_t maxTimestamps, uint32_t frameCount) {
	try {
		return QueryPool(gpu, QueryType::TIMESTAMP, maxTimestamps, frameCount);
	} catch (const std::exception& e) {
		std::cerr << e.what() << std::endl;
		return QueryPool();
	}
}

void QueryPool::destroy() {
	queryPool_.reset();

	std::lock_guard<std::mutex> lock(*mutex_);
	queryCount_	   = 0;
	frames_.clear();
	current_	   = 0;
	lastSubmitted_ = -1;
	tracked_	   = false;
}

void QueryPool::writeTimestamp(VkCommandBuffer cmd, uint32_t queryIndex, VkPipelineStageFlagBits pipelineStage) {
	if (!isValid() || type_ != QueryType::TIMESTAMP) {
		std::cerr << "Cannot write timestamp: invalid query pool or wrong type" << std::endl;
		return;
	}
	if (queryIndex >= queryCount_) {
		std::cerr << "Query index out of bounds: " << queryIndex << " >= " << queryCount_ << std::endl;
		return;
	}

	std::lock_guard<std::mutex> lock(*mutex_);
	vkCmdWriteTimestamp(cmd, pipelineStage, queryPool_, base(current_) + queryIndex);
	auto& frame = frames_[current_];
	frame.used	= std::max(frame.used, queryIndex + 1);
}

void QueryPool::beginTimestamp(VkCommandBuffer cmd, const std::string& name) {
	if (!isValid() || type_ != QueryType::TIMESTAMP) {
		std::cerr << "Cannot begin timestamp: invalid query pool or wrong type" << std::endl;
		return;
	}

	std::lock_guard<std::mutex> lock(*mutex_);
	auto& frame = frames_[current_];
	if (frame.used >= queryCount_) {
		std::cerr << "Query pool full: cannot begin timestamp '" << name << "'" << std::endl;
		return;
	}

	frame.openScopes.push_back(frame.scopes.size());
	frame.scopes.push_back({name, frame.used, UINT32_MAX});
	vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool_, base(current_) + frame.used);
	frame.used++;
}

void QueryPool::endTimestamp(VkCommandBuffer cmd) {
	if (!isValid() || type_ != QueryType::TIMESTAMP) {
		std::cerr << "Cannot end timestamp: invalid query pool or wrong type" << std::endl;
		return;
	}

	std::lock_guard<std::mutex> lock(*mutex_);
	auto& frame = frames_[current_];
	if (frame.openScopes.empty()) {
		std::cerr << "No timestamp to end: beginTimestamp() not called" << std::endl;
		return;
	}
	if (frame.used >= queryCount_) {
		std::cerr << "Query pool full: cannot end timestamp" << std::endl;
		return;
	}

	frame.scopes[frame.openScopes.back()].end = frame.used;
	frame.openScopes.pop_back();
	vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool_, base(current_) + frame.used);
	frame.used++;
}

void QueryPool::beginFrame(VkCommandBuffer cmd, uint32_t frameIndex) {
	if (!isValid()) return;

	std::lock_guard<std::mutex> lock(*mutex_);
	current_ = frameIndex % static_cast<uint32_t>(frames_.size());
	vkCmdResetQueryPool(cmd, queryPool_, base(current_), queryCount_);
	frames_[current_] = Frame{};
	if (lastSubmitted_ == static_cast<int>(current_))
		lastSubmitted_ = -1; // its results are gone
}

void QueryPool::markSubmitted() {
	if (!isValid()) return;
	std::lock_guard<std::mutex> lock(*mutex_);
	frames_[current_].submitted = true;
	lastSubmitted_				= static_cast<int>(current_);
	tracked_					= true;
}

void QueryPool::reset(VkCommandBuffer cmd) { beginFrame(cmd, 0); }

void QueryPool::resetRange(VkCommandBuffer cmd, uint32_t firstQuery, uint32_t queryCount) {
	if (!isValid()) return;

	if (firstQuery + queryCount > queryCount_ * frames_.size()) {
		std::cerr << "Query range out of bounds" << std::endl;
		return;
	}

	vkCmdResetQueryPool(cmd, queryPool_, firstQuery, queryCount);
}

// The last submitted frame; without markSubmitted ever called, the frame being recorded.
const QueryPool::Frame* QueryPool::readableFrame(uint32_t& frameIndex) const {
	if (!tracked_) {
		frameIndex = current_;
		return &frames_[current_];
	}
	if (lastSubmitted_ < 0 || !frames_[lastSubmitted_].submitted)
		return nullptr;
	frameIndex = static_cast<uint32_t>(lastSubmitted_);
	return &frames_[frameIndex];
}

// Only the queries written in the frame: waiting on one never written would never return.
bool QueryPool::readResults(uint32_t frame, uint32_t count, std::vector<uint64_t>& results, bool wait) {
	results.assign(count, 0);
	if (count == 0)
		return true;

	VkQueryResultFlags flags = VK_QUERY_RESULT_64_BIT;
	if (wait)
		flags |= VK_QUERY_RESULT_WAIT_BIT;

	VkResult result = vkGetQueryPoolResults(gpu_->device, queryPool_, base(frame), count, results.size() * sizeof(uint64_t), results.data(),
											sizeof(uint64_t), flags);
	if (result == VK_NOT_READY)
		return false;
	if (result != VK_SUCCESS) {
		std::cerr << "Failed to get query pool results" << std::endl;
		return false;
	}
	return true;
}

bool QueryPool::getResults(std::vector<uint64_t>& results, bool wait) {
	if (!isValid()) return false;
	std::lock_guard<std::mutex> lock(*mutex_);
	uint32_t	 index = 0;
	const Frame* frame = readableFrame(index);
	if (!frame)
		return false;
	return readResults(index, frame->used, results, wait);
}

bool QueryPool::getTimestampResults(std::vector<TimestampResult>& results) {
	if (!isValid() || type_ != QueryType::TIMESTAMP) {
		return false;
	}

	std::lock_guard<std::mutex> lock(*mutex_);
	results.clear();
	uint32_t	 index = 0;
	const Frame* frame = readableFrame(index);
	if (!frame)
		return false; // nothing submitted yet
	if (frame->scopes.empty())
		return true;

	std::vector<uint64_t> rawResults;
	if (!readResults(index, frame->used, rawResults, true))
		return false;

	results.reserve(frame->scopes.size());
	for (const auto& scope : frame->scopes) {
		if (scope.end == UINT32_MAX || scope.end >= rawResults.size())
			continue; // still open
		TimestampResult result;
		result.name		  = scope.name;
		result.startTime  = rawResults[scope.start];
		result.endTime	  = rawResults[scope.end];
		result.durationMs = static_cast<double>(result.endTime - result.startTime) * static_cast<double>(timestampPeriod_) / 1000000.0;
		results.push_back(result);
	}
	return true;
}

double QueryPool::getTimingMs(uint32_t startIndex, uint32_t endIndex) {
	if (!isValid() || type_ != QueryType::TIMESTAMP) {
		return 0.0;
	}

	std::lock_guard<std::mutex> lock(*mutex_);
	uint32_t	 index = 0;
	const Frame* frame = readableFrame(index);
	if (!frame || startIndex >= frame->used || endIndex >= frame->used) {
		std::cerr << "Query indices out of bounds (not written in the frame read)" << std::endl;
		return 0.0;
	}

	std::vector<uint64_t> results;
	if (!readResults(index, frame->used, results, true)) {
		return 0.0;
	}

	uint64_t duration = results[endIndex] - results[startIndex];
	return (double)duration * (double)timestampPeriod_ / 1000000.0;
}

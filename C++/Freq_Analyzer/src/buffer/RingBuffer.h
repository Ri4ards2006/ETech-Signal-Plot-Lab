//
// Created by richard on 15.12.25.
//

#ifndef FREQ_ANALYZER_RINGBUFFER_H
#define FREQ_ANALYZER_RINGBUFFER_H

#include <atomic>
#include <cstddef>
#include <cstdint>

template <typename T, uint16_t SIZE>
class RingBuffer {
    static_assert(SIZE > 0, "RingBuffer SIZE must be greater than 0");

    // One sentinel slot distinguishes full from empty without a racy boolean flag,
    // while preserving the full user-requested capacity of SIZE elements.
    static constexpr std::size_t BUFFER_SIZE = static_cast<std::size_t>(SIZE) + 1;

    static constexpr std::size_t nextIndex(std::size_t idx) noexcept {
        return (idx + 1 == BUFFER_SIZE) ? 0 : (idx + 1);
    }

    T buffer_[BUFFER_SIZE]{};
    std::atomic<std::size_t> head_{0};
    std::atomic<std::size_t> tail_{0};

public:
    RingBuffer() noexcept = default;

    bool push(const T& value) {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        const std::size_t next_h = nextIndex(h);
        if (next_h == tail_.load(std::memory_order_acquire)) {
            return false;
        }
        buffer_[h] = value;
        head_.store(next_h, std::memory_order_release);
        return true;
    }

    bool pop(T& value) {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        if (t == head_.load(std::memory_order_acquire)) {
            return false;
        }
        value = buffer_[t];
        tail_.store(nextIndex(t), std::memory_order_release);
        return true;
    }

    bool empty() const noexcept {
        return head_.load(std::memory_order_acquire) ==
               tail_.load(std::memory_order_acquire);
    }

    bool full() const noexcept {
        return nextIndex(head_.load(std::memory_order_acquire)) ==
               tail_.load(std::memory_order_acquire);
    }

    std::size_t size() const noexcept {
        const std::size_t h = head_.load(std::memory_order_acquire);
        const std::size_t t = tail_.load(std::memory_order_acquire);
        return (h >= t) ? (h - t) : (BUFFER_SIZE - (t - h));
    }

    static constexpr std::size_t capacity() noexcept {
        return SIZE;
    }
};

#endif // FREQ_ANALYZER_RINGBUFFER_H

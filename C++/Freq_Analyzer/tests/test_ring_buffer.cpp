#include "../src/buffer/RingBuffer.h"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <thread>

namespace {

void testEmptyAndSingleSlot() {
    RingBuffer<int, 1> rb;
    assert(rb.empty());
    assert(!rb.full());
    assert(rb.size() == 0);
    assert(rb.capacity() == 1);

    int out = -1;
    assert(!rb.pop(out));
    assert(out == -1);

    assert(rb.push(42));
    assert(!rb.empty());
    assert(rb.full());
    assert(rb.size() == 1);

    assert(!rb.push(99));
    assert(rb.size() == 1);

    assert(rb.pop(out));
    assert(out == 42);
    assert(rb.empty());
    assert(!rb.full());
    assert(rb.size() == 0);
    assert(!rb.pop(out));

    // Second cycle after wrap-around
    assert(rb.push(7));
    assert(rb.pop(out));
    assert(out == 7);
    assert(rb.empty());
}

void testFifoAndWrapAround() {
    RingBuffer<uint16_t, 4> rb;
    assert(rb.capacity() == 4);
    assert(rb.empty());

    for (uint16_t i = 10; i < 14; ++i) {
        assert(rb.push(i));
    }
    assert(rb.full());
    assert(rb.size() == 4);
    assert(!rb.push(99));

    uint16_t val = 0;
    assert(rb.pop(val) && val == 10);
    assert(rb.pop(val) && val == 11);
    assert(!rb.full());
    assert(rb.size() == 2);

    // Push across wrap boundary
    assert(rb.push(14));
    assert(rb.push(15));
    assert(rb.full());
    assert(rb.size() == 4);
    assert(!rb.push(16));

    // Drain and check FIFO order
    assert(rb.pop(val) && val == 12);
    assert(rb.pop(val) && val == 13);
    assert(rb.pop(val) && val == 14);
    assert(rb.pop(val) && val == 15);
    assert(rb.empty());
    assert(rb.size() == 0);
    assert(!rb.pop(val));
}

void testConcurrentSpscStress() {
    constexpr uint64_t kCount = 200000;
    RingBuffer<uint64_t, 64> rb;

    std::thread producer([&]() {
        for (uint64_t i = 0; i < kCount; ++i) {
            while (!rb.push(i)) {
                std::this_thread::yield();
            }
        }
    });

    std::thread consumer([&]() {
        uint64_t value = 0;
        for (uint64_t expected = 0; expected < kCount; ++expected) {
            while (!rb.pop(value)) {
                std::this_thread::yield();
            }
            assert(value == expected);
        }
    });

    producer.join();
    consumer.join();
    assert(rb.empty());
    assert(rb.size() == 0);
}

}  // namespace

int main() {
    testEmptyAndSingleSlot();
    testFifoAndWrapAround();
    testConcurrentSpscStress();
    std::cout << "All RingBuffer tests passed.\n";
    return 0;
}

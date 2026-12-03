"""Patches Cyclops to encode linear transform diagonals with its device encoder.

usage: cyclops_device_encode.py <cyclops>/src/extension/linalg/Hoist.cu
"""

import sys

p = sys.argv[1]
s = open(p).read()
old = """    pt = context->NewPlaintext();
    context->encoder_.EncodeSlots(pt, level, scale, real_message, imag_message, num_aux, slot_period);
"""
new = """    pt = context->NewPlaintext();
    if (slot_period == 0)
    {
        // Encode on the device: one upload of the slots, then the special IFFT, scaling and NTT run there.
        const size_t num_slots = size_t{1} << Log2Ceil(static_cast<int>(message.size()));
        std::vector<double> slots(2 * num_slots, 0.0);
        for (size_t idx = 0; idx < message.size(); ++idx)
        {
            slots[2 * idx] = message[idx].real();
            slots[2 * idx + 1] = message[idx].imag();
        }
        DeviceVector<double> device_slots;
        CopyHostToDevice(device_slots, HostVector<double>(slots.begin(), slots.end()));
        context->device_encoder_.EncodeSlots(pt, level, scale, device_slots, num_aux);
        return;
    }
    context->encoder_.EncodeSlots(pt, level, scale, real_message, imag_message, num_aux, slot_period);
"""
assert old in s
open(p, 'w').write(s.replace(old, new))

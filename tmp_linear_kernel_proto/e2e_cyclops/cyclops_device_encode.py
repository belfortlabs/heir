"""Gives a Cyclops checkout the EncodeDiagonal of the Cyclops branch alex/device-encode-diagonals.

usage: cyclops_device_encode.py <cyclops>/src/extension/linalg/Hoist.cu

The pinned Cyclops revision predates that branch. Linear transform diagonals
are then encoded by the device encoder wherever it covers the case.
"""

import sys

START = "// A linear transform's diagonals are complex in general"
END = '// A device table of pointers'
NEW = """// A linear transform's diagonals are complex in general (the bootstrapping FFT
// matrices are), so this is one of the few places that genuinely needs both parts.
// The diagonal is encoded on the device: one upload of the slots, then the special
// IFFT, the scaling and the NTT run there. The host encoder takes the cases the
// device encoder does not cover: a compacted message (slot_period > 0), the
// conjugate-invariant ring, and scaled coefficients of 2^63 or more.
template <typename word>
void EncodeDiagonal(ConstContextPtr<word> context, Plaintext<word>& pt, int level, double scale,
                    const std::vector<Complex>& message, int num_aux, int slot_period)
{
    // The encoder only fills a plaintext of its own ring.
    pt = context->NewPlaintext();
    double max_magnitude = 0.0;
    for (const Complex& value : message)
        max_magnitude = std::max(max_magnitude, std::abs(value));
    // A scaled coefficient is at most scale x max |slot|.
    const bool fits_device =
        slot_period == 0 && !context->param_.IsConjugateInvariant() && scale * max_magnitude < 0x1p63;
    if (fits_device)
    {
        const size_t num_slots = size_t{1} << Log2Ceil(static_cast<int>(message.size()));
        HostVector<double> slots(2 * num_slots, 0.0);
        for (size_t idx = 0; idx < message.size(); ++idx)
        {
            slots[2 * idx] = message[idx].real();
            slots[2 * idx + 1] = message[idx].imag();
        }
        DeviceVector<double> device_slots;
        CopyHostToDevice(device_slots, slots);
        context->device_encoder_.EncodeSlots(pt, level, scale, device_slots, num_aux);
        return;
    }
    std::vector<double> real_message(message.size());
    std::vector<double> imag_message(message.size());
    for (size_t idx = 0; idx < message.size(); ++idx)
    {
        real_message[idx] = message[idx].real();
        imag_message[idx] = message[idx].imag();
    }
    context->encoder_.EncodeSlots(pt, level, scale, real_message, imag_message, num_aux, slot_period);
}

"""

p = sys.argv[1]
s = open(p).read()
i, j = s.index(START), s.index(END)
open(p, 'w').write(s[:i] + NEW + s[j:])

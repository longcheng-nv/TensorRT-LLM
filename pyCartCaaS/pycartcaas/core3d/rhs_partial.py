"""Narrow private directional sums with a lossless fallback for the FP64 exponent range."""
import cutlass
import cutlass.cute as cute


def build_partial_io(enabled):
    @cute.jit
    def load(gout, destination, offset, destination_offset):
        if cutlass.const_expr(enabled==3):
            tag=gout[offset]
            word=(cutlass.Uint64(tag & cutlass.Uint8(1)) << 63).bitcast(cutlass.Float64)
            if tag==cutlass.Uint8(2):
                word=destination[destination_offset]
            return word
        if cutlass.const_expr(enabled==2):
            tag=gout[offset].bitcast(cutlass.Uint32)
            value=(cutlass.Uint64(tag)<<32).bitcast(cutlass.Float64)
            if tag==cutlass.Uint32(0x7ff80000):
                value=destination[destination_offset]
            return value
        if cutlass.const_expr(enabled):
            value = cutlass.Float64(gout[offset])
            if value != value:
                value = destination[destination_offset]
            return value
        return gout[offset]

    @cute.jit
    def store(gout, destination, offset, destination_offset, value):
        if cutlass.const_expr(enabled==3):
            bits=value.bitcast(cutlass.Uint64)
            tag=cutlass.Uint8(bits >> 63)
            if (bits << 1) != 0:
                destination[destination_offset]=value
                tag=cutlass.Uint8(2)
            gout[offset]=tag
        elif cutlass.const_expr(enabled==2):
            # A 32-bit word keeps the binary64 exponent and 20 fraction bits, rounded to nearest-even.
            # Only exceptional words require the full pitched destination. Signed zeros stay inline.
            bits=value.bitcast(cutlass.Uint64)
            upper=cutlass.Uint32(bits>>32)
            rounded=cutlass.Uint32((bits+cutlass.Uint64(0x7fffffff)+cutlass.Uint64(upper&1))>>32)
            exponent=upper&cutlass.Uint32(0x7ff00000)
            special=((exponent==0)&((bits<<1)!=0)) | (exponent==cutlass.Uint32(0x7ff00000)) | ((rounded&cutlass.Uint32(0x7ff00000))==cutlass.Uint32(0x7ff00000))
            if special:
                destination[destination_offset]=value
                rounded=cutlass.Uint32(0x7ff80000)
            gout[offset]=rounded.bitcast(cutlass.Float32)
        elif cutlass.const_expr(enabled):
            magnitude = cute.math.abs(value)
            if value == 0.0 or (magnitude >= cutlass.Float64(2.0**-126)
                               and magnitude <= cutlass.Float64(2.0**127)):
                gout[offset] = cutlass.Float32(value)
            else:
                # A NaN in the compact workspace tags a word preserved in the private RK destination.
                destination[destination_offset] = value
                gout[offset] = cutlass.Float32(float('nan'))
        else:
            gout[offset] = value

    return load, store

"""Optional FP64 x*RN(1/d) with the native extreme-value and step-retry semantics."""


def build(redo, voted):
    import cutlass
    import cutlass.cute as cute
    from cutlass._mlir.dialects import llvm
    from cutlass._mlir import ir
    rounding = cute.math.RoundingMode.NEAREST_EVEN

    def divide_exact(x, d):
        value = llvm.inline_asm(ir.F64Type.get(), [x.ir_value(), d.ir_value()],
                                "div.rn.f64 $0, $1, $2;", "=d,d,d",
                                has_side_effects=False, is_align_stack=False,
                                asm_dialect=llvm.AsmDialect.AD_ATT)
        return cutlass.Float64(value)

    @cute.jit
    def quotient(x, d, reciprocal, mixed, zero, tiny, huge, rare):
        result = cute.math.mul(x, reciprocal, rounding=rounding)
        bounded = (cute.math.abs(x) >= tiny) & (cute.math.abs(x) <= huge)
        # Exact binary scalings share the native CTA's unrestricted IEEE path.
        needs_fallback = (~bounded) & (x != zero)
        if cutlass.const_expr(voted):
            needs_fallback = needs_fallback & (mixed != zero)
        if needs_fallback:
            if cutlass.const_expr(redo):
                rare[0] = cutlass.Int32(1)
            else:
                result = divide_exact(x, d)
        return result

    return quotient

1. **compute_at in case of optimization for GPU:**
```
func(x, y) = input(x, y) * 10;
root_func(x, y)  = blur_d_y(x, y) + 10;
```
>Case #1
```
root_func.gpu_tile(x, y, xo, yo, xi, yi, 4, 4)
```
produce one kernel which process one element in block 4x4:
```
__kernel void kernel_output(...) {
    ...
    float u1 = input[u0];
    float u2 = float_from_bits(1092616192 /* 10 */);
    float u3 = u1 * u2;// func
    float u4 = u3 + u2;// root_func
    root_func[u5] = u4;
}
```

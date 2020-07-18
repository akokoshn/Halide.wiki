I would like to share some experience which may be useful when you write your algorithm on Halide. It doesn't cover all functionality, just some interesting cases.

1. **compute_at in case of optimization for GPU:**


`compute_at` force calculate intermediate steps (intermediate functions). This scheduling can be used for synchronization in-place algorithms or distribute execution of between CPU and GPU.


Let's look at the simple example: `pixel * 10 + 10` for each pixel of input image:

```
func(x, y) = input(x, y) * 10;
root_func(x, y)  = func(x, y) + 10;
```

![](https://user-images.githubusercontent.com/8722837/87857965-7748db80-c933-11ea-887f-b756e35a1cf5.png)

>Case #1
```
root_func.gpu_tile(x, y, xo, yo, xi, yi, 4, 4);
```
Produce one kernel which process one element in block 4x4:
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

![](https://user-images.githubusercontent.com/8722837/87857972-8af44200-c933-11ea-85c5-7364b34f2a0d.png)

>Case #2
```
func.compute_at(root_func, xo);
root_func.gpu_tile(x, y, xo, yo, xi, yi, 4, 4);
```
Produce one kernel with `barrier` for wait calculation `func(x, y)` at all pixels of the block 4x4.
(one thread calculate `func(x, y)`, 15 - wait):
```
__kernel void kernel_output(...) {
    ...
    if(___thread_id_y < 1 && ___thread_id_x < 1)
        for (y [0,4])
            for (x [0,4])
                float u23 = input[u22];
                float u24 = float_from_bits(1092616192 /* 10 */);
                float u25 = u23 * u24;
                ((__address_space___shared float *)__shared)[u26] = u25;
        barrier(CLK_LOCAL_MEM_FENCE);
        float u32 = ((__address_space___shared float *)__shared)[u31];
        float u33 = float_from_bits(1092616192 /* 10 */);
        float u34 = u32 + u33;
        root_func[u25] = u34;
}
```

![](https://user-images.githubusercontent.com/8722837/87857981-9c3d4e80-c933-11ea-8a6f-4684fe93d914.png)

>Cases #3
```
func.compute_at(root_func, xi);
root_func.gpu_tile(x, y, xo, yo, xi, yi, 4, 4);
```
Produce the same result as case #1

>Case #4
```
func.compute_at(root_func, yi);
root_func.gpu_tile(x, y, xo, yo, xi, yi, 4, 4);
```
Produce one kernel which calculate `func(x, y)` for one line (x dimension) and use calculated values for `root_func(x, y)`.
Run 4 threads each of them calculates `func(x, y)` for x dimension.
```
__kernel void kernel_output(...) {
    ...
    for (x [0, 4])
        float u16 = input[u15];
        float u17 = float_from_bits(1092616192 /* 10 */);
        float u18 = u16 * u17;
        int u19 = func_s0_x - u14;
        func[u19] = u18; // func[] - private for one thread
    float u20 = func[___thread_id_x];
    float u21 = float_from_bits(1092616192 /* 10 */);
    float u22 = u20 + u21;
    root_func[u25] = u22;
}
```

![](https://user-images.githubusercontent.com/8722837/87858001-b0814b80-c933-11ea-9590-c1a404a383b0.png)

>Follow schedulings lead fail generation function:
```
func.compute_at(root_func, x);
func.compute_at(root_func, y);
func.compute_at(root_func, yo);
``` 

2. **update(n) in case of optimization for GPU:**

You can find explanation how to use `.update` in [tutorial](https://halide-lang.org/docs/tutorial_2lesson_09_update_definitions_8cpp-example.html).

Just one thing regarding execution on GPU: need to set `gpu_tile` / `gpu_threads` for each update step otherwise part of pipeline will be executed on CPU.

For example:
```
func(x) = 0;// definition
func(x) += input(x) * 10;// update step 0
```
>Case #1
```
func.gpu_tile(x, y, xo, yo, xi, yi, 4, 4);
```
Update step (`input(x) * 10`) will be executed on CPU. Also this scheduling leads copy result of definition step from GPU to CPU.
>Case #2
```
func.gpu_tile(x, y, xo, yo, xi, yi, 4, 4);
func.update(0).gpu_tile(x, y, xo, yo, xi, yi, 4, 4);
``` 
Both definition and update steps will be executed on GPU: produce 2 kernels which executed in order and use shared memory.

**And finally few short advises:**
* When used `child.compute_at(parent, var)` `parent` must has `compute_root` or be output (root) function.
* Can't use RDom at pure definition. It's leads error `Reduction domian referenced in pure definition`. For example:
```
RDom r (0, 10);
func(x) = input(x + r.x);
```
FAIL
```
RDom r (0, 10);
func(x) = 0;
func(x) += input(x + r.x);
```
PASS

* `select(<condition>: <exp1>, <exp2>)` - calculated both `exp1` and `exp2`
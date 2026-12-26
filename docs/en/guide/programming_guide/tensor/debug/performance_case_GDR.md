# GatedDeltaRule Operator Performance Optimization Case

<!-- md-trans-meta sourceCommit=ba44147c3a28dcf10131e6d7605b8730a4c3448a translatedAt=2026-12-08T01:37:02.367Z pushedAt=2026-12-21T06:39:04.364Z nl=2 -->

## Task and Objective

With its powerful attention mechanism, the Transformer delivers exceptional sequence modeling capability and has achieved breakthroughs in the field of large language models. However, the computational complexity of the self-attention module grows quadratically with sequence length, posing significant computational challenges during both training and inference. To mitigate this issue, researchers have proposed linear Transformer alternatives that replace the conventional softmax attention with kernelized dot-product attention, reformulating it as a linear RNN with cube states and substantially reducing the computational requirements in both training and inference phases. The paper *Gated Delta Networks: Improving Mamba2 with Delta Rule* introduces the Gated DeltaNet architecture, which combines a gating mechanism with the Delta update rule to enhance the performance of linear Transformers in long-sequence modeling and information retrieval tasks.

Figure 1 Gated DeltaNet model architecture
![figure caption](../../../figures/tensor/gdr_1.1.svg)

## Operator Framework

```py
@pypto.frontend.jit
def chunk_gated_delta_rule():
    # loop b runs in parallel
    for b_idx in pypto.loop(B):
        # loop n runs in parallel
        for nv_idx in pypto.loop(Nv):
            # loop s runs serially
            for s_idx in pypto.loop(0, S, L):
                # view
                ...

                # compute
                # The computation logic before recurrent_loop can run in parallel
                ...
                # The computation logic of recurrent_loop must run serially because the output state is updated chunk by chunk
                ...

                # assemble
                ...
```

## Tuning Process

### PyPTO Config Tuning

PyPTO provides various **Config** configurations so that users can perform in-depth custom optimization for their specific fused operator implementations, such as Pass merged graph strategy adjustment and Runtime task scheduling strategy. Among them, the configuration most relevant to GDN operator performance tuning is **stitch_function_max_num** in **runtime_options**. Dynamic stitch is a key technology of the PyPTO MPMD architecture: the AI CPU dynamically determines the control flow to be executed based on runtime inputs, dynamically computes dependencies, and stitches tasks together for dispatch. The **stitch_function_max_num** configuration represents the computation task size of the first device task submitted to the schedule aicpu for processing in the ctrlflow aicpu of the machine runtime. This value is used to control the startup overhead of the device machine, allowing the ctrlflow aicpu and schedule aicpu computations to overlap as soon as possible.
The swimlane diagrams shown below are all for the data scenario of B=2, T=8192, H=4, D=128. As shown in Figure 2 and Figure 3, they are respectively the swimlane diagram with **stitch_function_max_num** set to **32** and the swimlane diagram with **stitch_function_max_num** set to **128**. The larger the setting, the more fully the tasks can be parallelized and the better the performance, but the workspace also increases, which requires a trade-off.

Figure 2 Swimlane diagram with stitch_function_max_num set to 32
![figure caption](../../../figures/tensor/gdr_3.1.png)

Figure 3 Swimlane diagram with stitch_function_max_num set to 128
![figure caption](../../../figures/tensor/gdr_3.2.png)

### Ascend-Friendly TileShape Size Tuning

In PyPTO, all computation is based on Tile (hardware-aware data blocks), fully utilizing the parallel computing capability and memory hierarchy of the hardware. Tiles can be stored in AI Core private caches (such as UB and L1 Buffer), thereby significantly improving data access efficiency. For each OP operation, its TileShape size can be flexibly set to optimize computation load balancing and memory bandwidth utilization, and to maximize the utilization efficiency of hardware resources, so as to fully utilize the UB capacity and conform to the Ascend architecture characteristics. Triton operators developed based on GPU usually set the block size to 64, in which case the Tile block shape participating in computation is [64, 128]. When the dtype is FP32, its data size can be calculated as 32 KB. Since the UB of an AI processor is usually 192 KB, the appropriate Tile block size is selected as 16-64 KB. After the chunk_size is adjusted to 128, the data size can be increased to 64 KB, which better conforms to the Ascend operator development strategy of moving a relatively large data block at a time, greatly reducing the performance overhead brought by data movement and fully leveraging the parallel computing capability of the hardware. In addition, due to the chunk loop update algorithm characteristic of the GDN operator, processing a larger chunk size of data at a time can reduce the serial loop update count, alleviating the performance issue that the serial computation logic is difficult to fully parallelize and fully utilize cores under the existing PyPTO MPMD scheduling strategy.
As shown in Figure 4, compared with Figure 3, this is the swimlane diagram with chunk_size optimized from 64 to 128 and TileShape optimized from [64, 128] to [128, 128]. The Tile block data size is more affine to the AI processor hardware storage size, which can reduce the loop count, the number of root functions, and the task count. Under the premise that the bound and dispatched tasks remain unchanged (stitch_function_max_num=128), the number of stitches is reduced, which essentially reduces data movement overhead and improves computation efficiency.

Figure 4 Swimlane diagram with chunk_size set to 128 and TileShape set to [128, 128]
![figure caption](../../../figures/tensor/gdr_3.3.png)

### PyPTO Loop Mode and Graph Stitching and Unrolling Optimization

#### Adjusting Dynamic Loop to Static Loop

PyPTO adopts the PTO (Parallel Tensor/Tile Operation) programming paradigm, with a tile-based programming model as its core design philosophy. Through multi-level compute graph representation, it compiles the AI model built by users via APIs from high-level tensor compute graphs down to hardware instructions, ultimately generating code that can be efficiently executed on the target platform. The device side then automatically schedules execution in MPMD (Multiple Program Multiple Data) mode. Understanding PyPTO loops and the graph stitching and splitting logic is a further step toward deeper comprehension of its frontend representation. First, the loops in PyPTO are primarily designed to handle dynamic shapes. In a full-network scenario, parameters such as batch_size and seq_length are often dynamic, while the tile size is typically fixed. The PyPTO framework translates pre-marked dynamic axes into CCE code using expressions composed of SymbolicScalar during compilation, and then resolves the specific sizes of these expressions at the Machine layer. This enables dynamic handling of on-device execution states for different shapes, significantly reducing the repetitive overhead of compilation graph construction and allowing different dynamic shape inputs to share the same frontend representation and graph IR. In the GDN operator, the inversion module performs row-by-row computation and update on tile blocks. When tail blocks are not considered (they can also be padded), the number of row-by-row loop iterations is fixed. However, the actual number of PyPTO loop iterations occupies the root function, which is the number of tasks that can be bound and dispatched in a single stitch. Therefore, in terms of programming paradigm, the inversion module is better suited to using Python's static loop approach. While this sacrifices some compilation performance, it greatly reduces the runtime overhead incurred by the inversion module—which requires extensive repetitive computation—when dynamic loops are used.

```py
# row_num is a static value
# Original dynamic loop mode
for i in pypto.loop(2, row_num, 1):
    # Update the inverse row by row

# Change to the static loop mode
for i in range(2, row_num, 1):
    # Update the inverse row by row
```

#### Graph Stitching and Splitting Optimization

The PyPTO computation graph consists of Tensor data nodes and Operation nodes. Through layer-by-layer Pass optimization, the Tensor Graph computation graph defined by the user frontend is finally converted into an Execution Graph, and ultimately translated into CCE executable code. The Execution Graph integrates computation subgraph information, including their respective dependency relationships and scheduling information, and defines the specific Operation combination of Tiles on AIC/AIV. Different merged graph optimization methods have a great impact on performance. Usually, Pass provides generalized optimization strategies to help users obtain relatively good overhead performance. However, if the specific computation flow of a Tile block needs to be controlled, it is necessary to leverage the DFX capability of the computation graph to visually check whether it meets expectations. As shown in Figure 5, this is the initial out-of-the-box swimlane diagram for B=1, T=128, H=1, where many extremely short fragments and abnormally long execution graphs are found. After checking and comparing the computation flow of the computation graph, it was discovered that the PyPTO framework itself has certain merged graph functionality issues, causing, for example, the inversion module to fail to be correctly merged according to the frontend expression. After subsequent discussion with the framework developers, the problem was resolved. As shown in Figure 6, this is the swimlane diagram after manual adjustment of the merged graph for B=1, T=128, H=1, where the computation logic graph is highly consistent with the frontend expression, for example, the inversion module is an isomorphic subgraph of 8 16\*16Tile blocks updated in parallel row-by-row. PyPTO provides users with a certain degree of visual DFX capability, which helps users more simply and intuitively understand the specific runtime state computation flow, and thereby discover and solve problems.

Figure 5 Initial out-of-the-box swimlane diagram for B=1, T=128, H=1
![figure caption](../../../figures/tensor/gdr_3.4.png)

Figure 6 Swimlane diagram after manual tuning of graph stitching and splitting for B=1, T=128, H=1
![figure caption](../../../figures/tensor/gdr_3.5.png)

#### unroll_list Optimization

After understanding runtime concepts such as root function and stitch, we can observe from the swimlane diagram that the GDN operator is composed of parallel computation logic plus serial computation logic. Due to the current Stitch strategy and scheduling strategy of the PyPTO framework, when S is large, it is difficult for the per-chunk state update to fully utilize the cores. PyPTO provides the unroll_list capability to merge the innermost Loop graphs. When the unroll count is n, the loop step becomes step*n, and each iteration executes the loop body n times, thereby improving the parallel computation capability of the outer BN. In essence, this also reduces the number of Loop iterations, the number of root functions, and the number of tasks. On the premise that the number of tasks dispatched under stitch binding remains unchanged (stitch_function_max_num=128), the number of stitches is reduced. As shown in Figure 7, compared with Figure 4, this is the swimlane diagram when unroll_list=[16] is set in Loop S.

```py
# Original
for s_idx in pypto.loop(0, s, l, name="LOOP_S_TND", idx_name="s_idx"):

# Set unroll_list=[16]
for s_idx in pypto.loop(0, s, l, name="LOOP_S_TND", idx_name="s_idx", unroll_list=[16]):
```

Figure 7 Swimlane diagram with unroll_list=[16]
![Figure description](../../../figures/tensor/gdr_3.6.png)

### DFX-based In-Depth Performance Tuning

As shown in Figure 9, in the initial out-of-the-box implementation of GDN, for the inversion of the [128, 128] tile block, we first perform the inversion algorithm on eight [16, 16] blocks. This approach offers strong parallel computation capability in small-shape scenarios. However, as shown in Figure 10, under large data volumes (when the AIV cores are already fully utilized), computation efficiency is not high. Based on the DFX capabilities provided by the computation graph and swimlane diagram, we proposed an inverse tail-axis merge optimization scheme that concatenates the eight [16, 16] blocks along the tail axis into two [16, 64] blocks for computation, so as to reduce the data movement overhead and improve computation efficiency. However, the resulting performance gain did not meet expectations. As shown in Figure 8, the time was only optimized from 8\*22 us to 2\*62 us, which did not match the expected gain. After inspecting the computation flow in the computation graph, we found that it contained considerable copy-in and copy-out overhead, as shown by the green and red nodes in Figure 9.

Figure 8 Swimlane diagram of the initial puncture scheme for inverse tail-axis merge optimization
![Figure description](../../../figures/tensor/gdr_3.7.png)

Figure 9 Computation graph of the initial puncture scheme for inverse tail-axis merge optimization (green nodes represent copy-in, red nodes represent copy-out)
![Figure description](../../../figures/tensor/gdr_3.8.png)

By comparing the computation flow in the computation graph with the frontend code, we found that the issue was caused by the row-by-row updated cube being frequently moved in and out of UB. However, it was expected that this cube could reside permanently in memory, which would enable deeper optimization. As shown in Figure 10, in the optimized computation graph, data is copied in only at the far left of the computation flow and copied out at the far right, which aligns with expectations.

Figure 10 Computation graph of the puncture scheme for inverse tail-axis merge optimization
![Figure description](../../../figures/tensor/gdr_3.9.png)

Finally, the tail-axis merge scheme is optimized by concatenating the data into a single [16, 128] block for row-by-row inversion. The resulting swimlane diagram of the final puncture scheme for inverse tail-axis merge optimization is shown in Figure 11. The inversion module time was optimized from 8\*28 us to 49 us.

Figure 11 Swimlane diagram of the final puncture scheme for inverse tail-axis merge optimization
![Figure description](../../../figures/tensor/gdr_3.10.png)

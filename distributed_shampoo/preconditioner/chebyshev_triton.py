import torch
import triton
import triton.language as tl

def _get_autotune_configs():
    return [
        triton.Config({"BLOCK": block}, num_warps=warps, num_stages=stages)
        for block in [32, 64, 128, 256]
        for warps in [4, 8, 16]
        for stages in [2, 3, 4]
        # triton.Config({"BLOCK": 64},  num_warps=4,  num_stages=2),
        # triton.Config({"BLOCK": 64},  num_warps=4,  num_stages=3),
        #
        # triton.Config({"BLOCK":128}, num_warps=4,  num_stages=3),
        # triton.Config({"BLOCK":128}, num_warps=8,  num_stages=3),
        # triton.Config({"BLOCK":128}, num_warps=8,  num_stages=4),
        #
        # triton.Config({"BLOCK":256}, num_warps=8,  num_stages=3),
        # triton.Config({"BLOCK":256}, num_warps=16, num_stages=3),
        # triton.Config({"BLOCK":256}, num_warps=16, num_stages=4),
    ]

@triton.autotune(configs=_get_autotune_configs(), key=["N"])
@triton.jit
def clenshaw_kernel(
    A_ptr,            # pointer to A (fp16)
    B_ptr,            # pointer to B (fp16)
    C_ptr,            # pointer to C (fp32)
    D_ptr,            # pointer to output D (fp32)
    N,                # all matrices have shape (N, N)
    stride_A_row, stride_A_col,   # strides for A (elements)
    stride_B_row, stride_B_col,   # strides for B (elements)
    stride_C_row, stride_C_col,   # strides for C/D (elements)
    alpha,            # scalar multiplier (float32)
    beta,             # scalar multiplier (float32)
    BLOCK: tl.constexpr,
    # BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
):
    """
        Custom addmm that allows A of type fp16 and B of type fp32
        Computes D = alpha * (A @ B) + beta * C, where the multiplication A @ B is done in float16 (B is down-casted to float16).
        The result is accumulated in a float32 buffer.
        A: float16
        B: float16
        C: float32
        alpha: float
        beta: float
    """
    tl.inline_asm_elementwise

    pid_row = tl.program_id(axis=0)  # tile row index (we will linearize grid externally)
    pid_col = tl.program_id(axis=1)  # tile col index

    # tile row/col start indices
    row_start = pid_row * BLOCK
    col_start = pid_col * BLOCK

    # row / col indices inside a tile
    rows = row_start + tl.arange(0, BLOCK)
    cols = col_start + tl.arange(0, BLOCK)

    # create masks for bounds
    row_mask = rows < N
    col_mask = cols < N

    # initialize accumulator in fp32
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)

    # loop over K in chunks
    for inner_dim_block in range(0, tl.cdiv(N, BLOCK)):
        inner_dim_start = inner_dim_block * BLOCK
        inner_dim = inner_dim_start + tl.arange(0, BLOCK)

        # compute addresses (A: [N, N], B: [N, N])
        # Offsets are in ELEMENTS not bytes.
        # A offsets: rows[:, None] * stride_A_row + ks[None, :] * stride_A_col
        a_offsets = rows[:, None] * stride_A_row + inner_dim[None, :] * stride_A_col
        b_offsets = inner_dim[:, None]  * stride_B_row + cols[None, :] * stride_B_col

        # masks for current k block
        a_mask = (rows[:, None] < N) & (inner_dim[None, :] < N)
        b_mask = (inner_dim[:, None] < N) & (cols[None, :] < N)

        # load blocks
        a_block = tl.load(A_ptr + a_offsets, mask=a_mask, other=0.0)   # fp16 as stored
        b_block = tl.load(B_ptr + b_offsets, mask=b_mask, other=0.0)   # fp32 as stored

        # cast both to fp16 for tensor-core accelerated dot,
        # but keep accumulator as fp32 by using tl.dot(acc, ...) form.
        a_block_f16 = a_block #.to(tl.float16)
        b_block_f16 = b_block #.to(tl.float16)

        # perform block matmul with fp32 accumulation.
        # Use input_precision="ieee" to avoid TF32 on Ampere if exact IEEE fp16 multiply-accumulate is desired.
        acc = tl.dot(input=a_block_f16, other=b_block_f16, acc=acc)

    # once accumulation is done, multiply by alpha and subtract C
    # load C tile (fp32)
    c_offsets = rows[:, None] * stride_C_row + cols[None, :] * stride_C_col
    c_block = tl.load(C_ptr + c_offsets, mask=(row_mask[:, None] & col_mask[None, :]), other=0.0)

    # result: alpha * acc - c_block (acc is fp32)
    out_block = alpha * acc + beta * c_block

    # store only within bounds
    mask = row_mask[:, None] & col_mask[None, :]
    tl.store(D_ptr + c_offsets, out_block, mask=mask)

def clenshaw_kernel_launcher(A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, D: torch.tensor = None, alpha: float = 1.0, beta: float = 1.0):
    """
    A: (N, N) float16, row-major contiguous
    B: (N, N) float16, row-major contiguous
    C: (N, N) float32, row-major contiguous
    returns D: (N, N) float32
    """
    # assert A.dtype == torch.float16, "A must be float16"
    # assert B.dtype == torch.float16, "B must be float16"
    # assert C.dtype == torch.float32, "C must be float32"
    # assert A.device == B.device == C.device, "All tensors must be on same device"
    device = A.device
    # RA, CA = A.shape
    # assert RA == CA, "A must be square matrix"
    # RB, CB = B.shape
    # assert RB == CB, "B must be square matrix"
    # RC, CC = C.shape
    # assert RC == CC, "C must be square matrix"
    # assert RA == RB == RC, "A, B, C must be square matrix of same order"

    N = A.shape[0]

    # # ensure contiguous (the kernel assumes row-major contiguous strides in element counts)
    # if not A.is_contiguous():
    #     A = A.contiguous()
    # if not B.is_contiguous():
    #     B = B.contiguous()
    # if not C.is_contiguous():
    #     C = C.contiguous()

    # Create output
    if D is None:
        D = torch.empty((N, N), device=device, dtype=torch.float32)

    # element strides (row-major)
    stride_A_row, stride_A_col = A.stride()
    stride_B_row, stride_B_col = B.stride()
    stride_C_row, stride_C_col = C.stride()

    grid = lambda meta: (triton.cdiv(N, meta['BLOCK']), triton.cdiv(N, meta['BLOCK']))

    # launch kernel
    clenshaw_kernel[grid](
        A, B, C, D,
        N,
        stride_A_row, stride_A_col,
        stride_B_row, stride_B_col,
        stride_C_row, stride_C_col,
        float(alpha),
        float(beta),
        # BLOCK=BLOCK, # this is set by triton to the best tuned version
    )
    return D

# if __name__ == "__main__":
#     def histogram_cuda(x, bins=50, min_val=None, max_val=None):
#         """
#         Compute histogram of a 2D CUDA tensor.
#         Returns (hist, bin_edges).
#         """
#         assert x.is_cuda, "Input must be on CUDA"
#
#         x_flat = x.flatten()
#
#         # Compute min/max on GPU if not provided
#         if min_val is None:
#             min_val = torch.min(x_flat)
#         if max_val is None:
#             max_val = torch.max(x_flat)
#
#         hist = torch.histc(
#             x_flat,
#             bins=bins,
#             min=min_val.item(),
#             max=max_val.item()
#         )
#
#         # GPU tensor with edges
#         bin_edges = torch.linspace(min_val, max_val, bins + 1, device=x.device)
#
#         return hist, bin_edges
#
#
#     def save_histogram_png(tensor_2d, bins=50, filename="histogram.png"):
#         """
#         Compute GPU histogram and save as PNG.
#         """
#         hist, edges = histogram_cuda(tensor_2d, bins=bins)
#
#         # Move to CPU for plotting
#         hist_cpu = hist.cpu()
#         edges_cpu = edges.cpu()
#
#         import matplotlib.pyplot as plt
#         # Plot
#         plt.figure(figsize=(8, 6))
#         plt.bar(edges_cpu[:-1], hist_cpu, width=edges_cpu[1] - edges_cpu[0], align='edge')
#         plt.xlabel("Value")
#         plt.ylabel("Frequency")
#         plt.title("Histogram of Tensor Values")
#         plt.grid(True)
#
#         # Save to disk
#         plt.savefig(filename, dpi=150, bbox_inches='tight')
#         plt.close()
#
#         print(f"Saved histogram to {filename}")
#
#
#     torch.manual_seed(0)
#     N = 1920
#     device = "cuda"
#
#     alpha = 2.0
#     beta = -1.0
#
#     A_fp32 = torch.randn(N, N, device=device, dtype=torch.float32)
#     A_fp16 = A_fp32.to(torch.float16)
#     B = torch.randn(N, N, device=device, dtype=torch.float32)
#     C = torch.randn(N, N, device=device, dtype=torch.float32)
#
#     D_triton = clenshaw_kernel_launcher(A_fp16, B, C, alpha=alpha, beta=beta)
#     D_fp32 = alpha * (A_fp16.to(torch.float32) @ B)  + beta * C
#
#     diff = (D_triton - D_fp32)
#     diff_abs = diff.abs()
#     max_err = diff_abs.max().item()
#     min_err = diff_abs.min().item()
#     print(f'{N=}')
#     print("max absolute error:", max_err)
#     print("min absolute error:", min_err)
#
#     # save_histogram_png(diff, bins=N, filename='triton-errors.png')
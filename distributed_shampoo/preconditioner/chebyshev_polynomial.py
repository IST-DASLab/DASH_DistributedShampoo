import numpy as np
import torch
from torch import Tensor
from torch.amp import autocast
import torch.amp as amp
# import nvtx
from .chebyshev_triton import clenshaw_kernel_launcher

def clenshaw_v1_1(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
    The first Clenshaw implementation.
    This version implements Clenshaw's algorithm with redundant matmuls at steps k=d,d-1,0.
    When setting dtype to half precision, we will get numerical errors for fp16 and lower model performance for bf16.

    Args:
        A: The matrix whose -1/4 power should be computed
        coeffs: The coefficients of Chebyshev polynomial used to evaluate A^-1/4 ~= sum_k=0^d c_k T_k(A)
        dtype: data type used to perform matmuls S @ B, can be fp32, fp16 or bf16

    Returns:
        The evaluation of Chebyshev polynomial using Clenshaw's recurrence called P = A^-1/4 = sum_k=0^d c_k T_k(A) (approximation)
    """
    scaling = 2 / A.norm(p='fro')
    # IMPORTANT: A is converted to low-precision here
    S = scaling * A.to(dtype)  # see PhD notebook page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    S.diagonal().sub_(1)

    # here, Bk1 and Bk2 will have the same data type as S, but we always need it in full-precision!
    Bk1 = torch.zeros_like(S)
    Bk2 = torch.zeros_like(S)

    d = coeffs.numel() - 1
    for k in range(d, -1, -1): # k from d to 0
        Bk = 2.0 * (S @ Bk1) - Bk2
        Bk.diagonal().add_(coeffs[k])
        Bk2 = Bk1
        Bk1 = Bk
    P = Bk1 - S @ Bk2
    return P

def clenshaw_v1_2(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
    Modifies v1_1 by integrating constant 2 into S

    Args:
        A: The matrix whose -1/4 power should be computed
        coeffs: The coefficients of Chebyshev polynomial used to evaluate A^-1/4 ~= sum_k=0^d c_k T_k(A)
        dtype: data type used to perform matmuls S @ B, can be fp32, fp16 or bf16

    Returns:
        The evaluation of Chebyshev polynomial using Clenshaw's recurrence called P = A^-1/4 = sum_k=0^d c_k T_k(A) (approximation)
    """
    scaling = 2 / A.norm(p='fro')
    # IMPORTANT: A is converted to low-precision here
    Smul2 = scaling * A.to(dtype)  # see PhD notebook page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    Smul2.diagonal().sub_(1)
    Smul2.mul_(2) # multiply here by 2 !!!

    # here, Bk1 and Bk2 will have the same data type as S, but we always need it in full-precision!
    Bk1 = torch.zeros_like(Smul2)
    Bk2 = torch.zeros_like(Smul2)

    d = coeffs.numel() - 1
    for k in range(d, -1, -1): # k from d to 0
        Bk = Smul2 @ Bk1 - Bk2
        Bk.diagonal().add_(coeffs[k])
        Bk2 = Bk1
        Bk1 = Bk

    Smul2.mul_(0.5) # divide here by 2!!!
    P = Bk1 - Smul2 @ Bk2
    return P

def clenshaw_v2_1(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
    This version implements Clenshaw's algorithm WITHOUT redundant matmuls at steps k=d,d-1,0 (iterates only from d-2 to 1-inclusively)
    When setting dtype to half precision, we will get numerical errors for fp16 and lower model performance for bf16.

    Args:
        A: The matrix whose -1/4 power should be computed
        coeffs: The coefficients of Chebyshev polynomial used to evaluate A^-1/4 ~= sum_k=0^d c_k T_k(A)
        dtype: data type used to perform matmuls S @ B, can be fp32, fp16 or bf16

    Returns:
        The evaluation of Chebyshev polynomial using Clenshaw's recurrence called P = A^-1/4 = sum_k=0^d c_k T_k(A) (approximation)
    """
    # IMPORTANT: A is converted to low-precision here
    scaling = 2 / A.norm(p='fro')
    S = scaling * A.to(dtype)  # see PhD notebook page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    S.diagonal().sub_(1)

    d = coeffs.numel() - 1
    # here, Bk1 and Bk2 will have the same data type as S, but we always need it in full-precision!
    Bk2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=S.dtype) # has the dtype of S, which is the parameter "dtype"
    Bk1 = (2 * coeffs[d]) * S  # is "dtype"
    Bk1.diagonal().add_(coeffs[d - 1])

    for k in range(d-2, 0, -1): # k from d-2 to 1
        Bk = 2.0 * (S @ Bk1) - Bk2
        Bk.diagonal().add_(coeffs[k])
        Bk2 = Bk1
        Bk1 = Bk
    P = S @ Bk1 - Bk2
    P.diagonal().add_(coeffs[0])
    return P

def clenshaw_v2_2(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
    Modifies v2_1 by integrating constant 2 into S

    Args:
        A: The matrix whose -1/4 power should be computed
        coeffs: The coefficients of Chebyshev polynomial used to evaluate A^-1/4 ~= sum_k=0^d c_k T_k(A)
        dtype: data type used to perform matmuls S @ B, can be fp32, fp16 or bf16

    Returns:
        The evaluation of Chebyshev polynomial using Clenshaw's recurrence called P = A^-1/4 = sum_k=0^d c_k T_k(A) (approximation)
    """
    # IMPORTANT: A is converted to low-precision here
    scaling = 2 / A.norm(p='fro')
    Smul2 = scaling * A.to(dtype)  # see PhD notebook page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    Smul2.diagonal().sub_(1)
    Smul2.mul_(2)  # multiply here by 2 !!!

    d = coeffs.numel() - 1
    # here, Bk1 and Bk2 will have the same data type as S, but we always need it in full-precision!
    Bk2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=Smul2.dtype) # has the dtype of S, which is the parameter "dtype"
    Bk1 = coeffs[d] * Smul2  # is "dtype"
    Bk1.diagonal().add_(coeffs[d - 1])

    for k in range(d-2, 0, -1): # k from d-2 to 1
        Bk = Smul2 @ Bk1 - Bk2
        Bk.diagonal().add_(coeffs[k])
        Bk2 = Bk1
        Bk1 = Bk

    Smul2.mul_(0.5) # divide here by 2!!!
    P = Smul2 @ Bk1 - Bk2
    P.diagonal().add_(coeffs[0])
    return P

@torch.compile
def clenshaw_v2_3(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
    This is a compiled version of v2_2. Might suffer some adjustments to make torch.compile work, but the idea is the same:
    - fuse constant 2 into S
    - use iterations k from d-2 to 1
    """
    # IMPORTANT: A is converted to low-precision here
    scaling = 2 / A.norm(p='fro')
    Smul2 = scaling * A.to(dtype)  # see PhD notebook page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    Smul2.diagonal().sub_(1)
    Smul2.mul_(2)  # multiply here by 2 !!!

    d = coeffs.numel() - 1
    # here, Bk1 and Bk2 will have the same data type as S, but we always need it in full-precision!
    Bk2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=Smul2.dtype) # has the dtype of S, which is the parameter "dtype"
    Bk1 = coeffs[d] * Smul2  # is "dtype"
    Bk1.diagonal().add_(coeffs[d - 1])

    for k in range(d-2, 0, -1): # k from d-2 to 1
        Bk = Smul2 @ Bk1 - Bk2
        Bk.diagonal().add_(coeffs[k])
        Bk2 = Bk1
        Bk1 = Bk

    Smul2.mul_(0.5) # divide here by 2!!!
    P = Smul2 @ Bk1 - Bk2
    P.diagonal().add_(coeffs[0])
    return P

@torch.compile
def clenshaw_v2_4(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
    This is the version v2_3, but with amp.autocast for half-precision matmul on tensor-cores
    """
    # IMPORTANT: A is converted to low-precision here
    scaling = 2 / A.norm(p='fro')
    Smul2 = scaling * A # see PhD notebook page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    Smul2.diagonal().sub_(1)
    Smul2.mul_(2)  # multiply here by 2 !!!

    FP16 = torch.float16
    BF16 = torch.bfloat16
    FP32 = torch.float32
    d = coeffs.numel() - 1

    # here, Bk1 and Bk2 will have the same data type as S, but we always need it in full-precision!
    Bk2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=FP32) # has the dtype of S, which is the parameter "dtype"
    Bk1 = coeffs[d] * Smul2
    Bk1.diagonal().add_(coeffs[d - 1])
    Bk = torch.empty_like(Smul2, dtype=FP32)
    SB = torch.empty_like(Smul2, dtype=dtype)

    Smul2 = Smul2.to(dtype) # convert Smul2 here to fp16/bf16

    if dtype in [FP16, BF16]:
        for k in range(d - 2, 0, -1):  # k from d-2 to 1
            with amp.autocast(enabled=True, dtype=dtype):
                torch.matmul(Smul2, Bk1, out=SB)
            Bk.copy_(SB).sub_(Bk2)
            Bk.diagonal().add_(coeffs[k])
            Bk2 = Bk1
            Bk1 = Bk
    else:
        for k in range(d-2, 0, -1): # k from d-2 to 1
            Bk = Smul2 @ Bk1 - Bk2
            Bk.diagonal().add_(coeffs[k])
            Bk2 = Bk1
            Bk1 = Bk
    # end if-else

    Smul2.mul_(0.5) # divide here by 2!!!
    if dtype in [FP16, BF16]:
        with amp.autocast(enabled=True, dtype=dtype):
            torch.matmul(Smul2, Bk1, out=SB)
        P = Bk.copy_(SB).sub_(Bk2)
    else:
        torch.matmul(Smul2, Bk1, out=Bk)
        P = Bk.sub_(Bk2)
    P.diagonal().add_(coeffs[0])
    return P

@torch.compile
def clenshaw_v2_5(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
    This is the version v2_3, but with explicit casts to half precision for tensor-cores
    """
    # IMPORTANT: A is converted to low-precision here
    scaling = 2 / A.norm(p='fro')
    Smul2 = scaling * A # see PhD notebook page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    Smul2.diagonal().sub_(1)
    Smul2.mul_(2)  # multiply here by 2 !!!

    FP16 = torch.float16
    BF16 = torch.bfloat16
    FP32 = torch.float32
    d = coeffs.numel() - 1

    # here, Bk1 and Bk2 will have the same data type as S, but we always need it in full-precision!
    Bk2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=FP32) # has the dtype of S, which is the parameter "dtype"
    Bk1 = coeffs[d] * Smul2
    Bk1.diagonal().add_(coeffs[d - 1])
    Bk = torch.empty_like(Smul2, dtype=FP32)

    Smul2 = Smul2.to(dtype) # convert Smul2 here to fp16/bf16

    if dtype in [FP16, BF16]:
        SB = torch.empty_like(Smul2, dtype=dtype)
        for k in range(d - 2, 0, -1):  # k from d-2 to 1
            torch.matmul(Smul2, Bk1.to(dtype), out=SB)
            Bk.copy_(SB.float()).sub_(Bk2)
            Bk.diagonal().add_(coeffs[k])
            Bk2 = Bk1
            Bk1 = Bk
    else:
        for k in range(d-2, 0, -1): # k from d-2 to 1
            torch.matmul(Smul2, Bk1, out=Bk)
            Bk.sub_(Bk2)
            Bk.diagonal().add_(coeffs[k])
            Bk2 = Bk1
            Bk1 = Bk
    # end if-else

    Smul2.mul_(0.5) # divide here by 2!!!
    if dtype in [FP16, BF16]:
        torch.matmul(Smul2, Bk1.to(dtype), out=SB)
        P = Bk.copy_(SB).sub_(Bk2)
    else:
        torch.matmul(Smul2, Bk1, out=Bk)
        P = Bk.sub_(Bk2)
    P.diagonal().add_(coeffs[0])
    return P

@torch.compile
def clenshaw_v2_6(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
        This is v24 optimized using Gemini: https://gemini.google.com/share/23cf477599de
    """
    # 1. Preprocessing (unchanged logic, assumed correct for your specific domain)
    # Note: Ensure A.norm() is computed in FP32 for stability
    norm = A.norm(p='fro')
    scaling = 2.0 / norm

    # Create Smul2 in FP32 first to ensure high precision setup
    Smul2 = scaling * A
    Smul2.diagonal().sub_(1.0)
    Smul2.mul_(2.0)

    # Convert Smul2 to low precision for the Tensor Core operations
    Smul2_low = Smul2.to(dtype)

    FP32 = torch.float32
    d = coeffs.numel() - 1

    # Initialize accumulators in FP32.
    # Clenshaw requires high precision for the accumulation (B_k).
    eye = torch.eye(A.shape[0], device=A.device, dtype=FP32)

    # Bk2 = c[d] * I
    Bk2 = coeffs[d] * eye

    # Bk1 = c[d-1] * I + c[d] * Smul2
    # Note: Calculate initial Bk1 using FP32 Smul2 to avoid starting with error
    Bk1 = coeffs[d] * Smul2
    Bk1.diagonal().add_(coeffs[d - 1])

    # 2. The Loop
    # We iterate and update Bk, Bk1, Bk2 logic safely without in-place pointers aliasing
    for k in range(d - 2, 0, -1):
        # A. Cast Bk1 to low precision for the MatMul inputs (FP16/BF16)
        # B. Perform MatMul: (FP16 @ FP16) -> FP16 (usually)
        # C. Immediately cast result to FP32 before adding/subtracting anything else

        # Optimization: manual cast is often faster/cleaner than autocast context
        # for simple ops if we know exactly what we want.
        term = torch.matmul(Smul2_low, Bk1.to(dtype))

        # Recurrence: B_k = 2x * B_{k+1} - B_{k+2} + c_k
        # Everything here happens in FP32
        Bk = term.to(FP32) - Bk2
        Bk.diagonal().add_(coeffs[k])

        # Shift references.
        # Since 'Bk' is a newly allocated tensor from the math above,
        # we don't have aliasing issues.
        Bk2 = Bk1
        Bk1 = Bk

    # 3. Final Step
    Smul2_low.mul_(0.5)  # The final step usually uses x, not 2x (undoing the 2x setup)

    term = torch.matmul(Smul2_low, Bk1.to(dtype))
    P = term.to(FP32) - Bk2
    P.diagonal().add_(coeffs[0])

    return P

@torch.compile
def clenshaw_v2_7(A: torch.Tensor, coeffs: torch.Tensor, dtype: torch.dtype):
    norm = A.norm(p='fro')
    scaling = 2 / norm

    # 1. Prepare S in FP32
    # S = 2 * [(2/norm)A - I]
    # (Assuming your math derivation for S is correct for your domain)
    Smul2 = scaling * A
    Smul2.diagonal().sub_(1)
    Smul2.mul_(2)

    # Cast matrices to low precision for Tensor Core inputs
    Smul2_low = Smul2.to(dtype)

    FP32 = torch.float32
    d = coeffs.numel() - 1

    # Initialize Bk2 and Bk1
    eye = torch.eye(A.shape[0], device=A.device, dtype=FP32)
    Bk2 = coeffs[d] * eye

    # Initial Bk1 calculation in FP32 to ensure a clean start
    Bk1 = coeffs[d] * Smul2
    Bk1.diagonal().add_(coeffs[d - 1])

    # 2. The Loop
    for k in range(d - 2, 0, -1):
        # We want: Bk = (Smul2_low @ Bk1_low) - Bk2 + coeffs[k]

        # Step A: Initialize Bk with the "non-matmul" parts in FP32.
        # Bk = -Bk2
        Bk = Bk2.neg()

        # Step B: Add the coefficient (still FP32)
        # Bk = -Bk2 + c_k * I
        Bk.diagonal().add_(coeffs[k])

        # Step C: Perform MatMul and Accumulate directly into the FP32 'Bk' container.
        # This is the "secret sauce". By passing an FP32 'input' (Bk) to addmm,
        # PyTorch will (usually) keep the accumulation in FP32.
        # Bk = 1.0*Bk + 1.0*(Smul2_low @ Bk1.to(dtype))
        torch.addmm(input=Bk, mat1=Smul2_low, mat2=Bk1.to(dtype), beta=1.0, alpha=1.0, out=Bk)

        # Shift references
        Bk2 = Bk1
        Bk1 = Bk

    # 3. Final Step
    # The final step recurrence is slightly different (multiply by x, not 2x)
    Smul2_low.mul_(0.5)

    # Prepare P container: P = -Bk2 + coeffs[0]
    P = Bk2.neg()
    P.diagonal().add_(coeffs[0])

    # Add the final matmul into P
    torch.addmm(input=P, mat1=Smul2_low, mat2=Bk1.to(dtype), beta=1.0, alpha=1.0, out=P)

    return P

@torch.compile
def clenshaw_v2_8(A: torch.Tensor, coeffs: torch.Tensor, dtype: torch.dtype):
    # 1. Preprocessing (FP32)
    norm = A.norm(p='fro')
    scaling = 2.0 / norm

    # Calculate Smul2 (2x) in FP32
    Smul2 = scaling * A
    Smul2.diagonal().sub_(1.0)
    Smul2.mul_(2.0)

    # Create the low-precision version for the heavy lifting
    Smul2_low = Smul2.to(dtype)

    FP32 = torch.float32
    d = coeffs.numel() - 1

    # Initialize accumulators in FP32
    eye = torch.eye(A.shape[0], device=A.device, dtype=FP32)
    Bk2 = coeffs[d] * eye

    # First iteration setup (FP32)
    Bk1 = coeffs[d] * Smul2
    Bk1.diagonal().add_(coeffs[d - 1])

    # 2. The Loop
    for k in range(d - 2, 0, -1):
        # A. Matrix Multiplication on Tensor Cores
        # We explicitly cast Bk1 to low precision to enable Tensor Cores.
        # This returns a Float16/BFloat16 result.
        term_low = torch.matmul(Smul2_low, Bk1.to(dtype))

        # B. Cast back to FP32 immediately
        # We bring it back to FP32 before doing the subtraction.
        # This prevents the accumulation of rounding errors.
        term_high = term_low.to(FP32)

        # C. Recurrence: Bk = (2x * Bk1) - Bk2 + c_k
        # Since 'term_high' is a new tensor, 'Bk' is a new tensor.
        Bk = term_high - Bk2
        Bk.diagonal().add_(coeffs[k])

        # D. Shift references
        Bk2 = Bk1
        Bk1 = Bk

    # 3. Final Step (FP32 correction + Final Matmul)
    Smul2_low.mul_(0.5)  # Undo the 2x scaling for the final step

    # Calculate final term
    term_low = torch.matmul(Smul2_low, Bk1.to(dtype))

    # Combine
    P = term_low.to(FP32) - Bk2
    P.diagonal().add_(coeffs[0])

    return P

@torch.compile
def clenshaw_v2_9(A: torch.Tensor, coeffs: torch.Tensor, dtype: torch.dtype):
    # 1. Preprocessing (FP32)
    norm = A.norm(p='fro')
    scaling = 2.0 / norm

    # Calculate Smul2 (2x) in FP32
    Smul2 = scaling * A
    Smul2.diagonal().sub_(1.0)
    Smul2.mul_(2.0)

    # Create the low-precision version for the heavy lifting
    Smul2_low = Smul2.to(dtype)

    FP32 = torch.float32
    d = coeffs.numel() - 1

    # Initialize accumulators in FP32
    eye = torch.eye(A.shape[0], device=A.device, dtype=FP32)
    Bk2 = coeffs[d] * eye

    # First iteration setup (FP32)
    Bk1 = coeffs[d] * Smul2
    Bk1.diagonal().add_(coeffs[d - 1])

    # 2. The Loop
    for k in range(d - 2, 0, -1):
        # A. Matrix Multiplication on Tensor Cores
        # We explicitly cast Bk1 to low precision to enable Tensor Cores.
        # This returns a Float16/BFloat16 result.
        with autocast(enabled=True, dtype=dtype, device_type='cuda'):
            term_low = torch.matmul(Smul2_low, Bk1).to(FP32)

        # B. Cast back to FP32 immediately
        # We bring it back to FP32 before doing the subtraction.
        # This prevents the accumulation of rounding errors.
        term_high = term_low.to(FP32)

        # C. Recurrence: Bk = (2x * Bk1) - Bk2 + c_k
        # Since 'term_high' is a new tensor, 'Bk' is a new tensor.
        Bk = term_high - Bk2
        Bk.diagonal().add_(coeffs[k])

        # D. Shift references
        Bk2 = Bk1
        Bk1 = Bk

    # 3. Final Step (FP32 correction + Final Matmul)
    Smul2_low.mul_(0.5)  # Undo the 2x scaling for the final step

    # Calculate final term
    with autocast(enabled=True, dtype=dtype, device_type='cuda'):
        term_low = torch.matmul(Smul2_low, Bk1).to(FP32)

    # Combine
    P = term_low.to(FP32) - Bk2
    P.diagonal().add_(coeffs[0])

    return P

def clenshaw_v3_1(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
        Taken from commit https://github.com/IST-DASLab/distributed_shampoo/commit/e86a4d1855ec9205298fb94a542ab46fac6946e1
        Features:
        - amp for mixed precision (Bk, Bk1, Bk2 are float32
        - computes redundant matmuls at steps k=d,d-1,0
        - constant 2 NOT fused
    """
    scaling = A.norm(p='fro')
    S = (2 / scaling) * A.to(dtype)  # see PhD notebook #12 page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    S.diagonal().sub_(1)

    requires_amp = (dtype in [torch.bfloat16, torch.float16])
    B_k1 = torch.zeros_like(A, dtype=torch.float32)
    B_k2 = torch.zeros_like(A, dtype=torch.float32)

    d = coeffs.numel() - 1
    for k in range(d, -1, -1):
        with autocast(enabled=requires_amp, dtype=dtype, device_type='cuda'):
            SB = torch.matmul(S, B_k1)
        B_k = 2.0 * SB.float() - B_k2
        B_k.diagonal().add_(coeffs[k])
        B_k2 = B_k1
        B_k1 = B_k
    # raise RuntimeError(f"Error in Clenshaw's algorithm: should have returned when k=0, but now {k=}")
    with autocast(enabled=requires_amp, dtype=dtype, device_type='cuda'):
        SB = torch.matmul(S, B_k2)
    P = B_k1 - SB.float()
    return P

def clenshaw_v3_2(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
        Taken from commit https://github.com/IST-DASLab/distributed_shampoo/commit/10321992e81a146cec3e0f0a5a1017daee3fd46a
        Features:
        - torch.addmm
        - avoids useless matmuls at k=d,d-1,0
    """
    scaling = A.norm(p='fro')
    S = (2 / scaling) * A  # see PhD notebook #12 page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    S.diagonal().sub_(1.0)

    d = len(coeffs) - 1
    # Gemini: loop unrolling for k=d and k=d-1 because the matmul result is zero
    B_k2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=torch.float32)
    B_k1 = (2 * coeffs[d]) * S  # S is float32 here
    B_k1.diagonal().add_(coeffs[d - 1])

    S = S.to(dtype)  # S converted to half precision here!

    # diag = torch.arange(A.shape[0], device=A.device)
    B_k = torch.empty_like(A, dtype=torch.float32)

    # requires_half_prec = (dtype in [torch.bfloat16, torch.float16])
    # if requires_half_prec:
    for k in range(d - 2, 0, -1):  # save the matmul from the last iteration
        B_k1_half = B_k1.to(dtype)
        torch.addmm(input=B_k2, mat1=S, mat2=B_k1_half, beta=-1.0, alpha=2.0, out=B_k)
        B_k.diagonal().add_(coeffs[k])
        # B_k[diag, diag] += coeffs[k]
        B_k2 = B_k1
        B_k1 = B_k
    # end for k
    B_k1_half = B_k1.to(dtype)
    P = torch.addmm(input=B_k2, mat1=S, mat2=B_k1_half, beta=-1.0, alpha=1.0)
    P.diagonal().add_(coeffs[0])
    return P

def clenshaw_v3_3(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
        Taken from commit https://github.com/IST-DASLab/distributed_shampoo/commit/f7b6974045f38b6aca951229ff36fa3bdc672b1f
        Features:
        - avoids redundant matmuls at steps k=d,d-1,0
        - declares Bk,Bk1,Bk2 as FP32
        - declares SB and Bk1_half as FP16/BF16
        - constant 2 NOT fused
    """
    scaling = A.norm(p='fro')
    S = (2 / scaling) * A  # see PhD notebook #12 page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    S.diagonal().sub_(1.0)

    d = len(coeffs) - 1
    FP32 = torch.float32

    # loop unrolling: initialize B_d-1 and B_d and thus remove two useless matmuls that would evaluate to zero
    B_k2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=FP32)
    B_k1 = (2 * coeffs[d]) * S  # S is float32 here
    B_k1.diagonal().add_(coeffs[d - 1])
    B_k = torch.empty_like(A, dtype=FP32)

    SB = torch.empty_like(A, dtype=dtype) # float16 or bfloat16
    B_k1_half = torch.empty_like(A, dtype=dtype) # float16 or bfloat16

    S = S.to(dtype)  # S converted to half precision here! This way we save on upcast to float32 when initializing B_k1

    # requires_half_prec = (dtype in [torch.bfloat16, torch.float16])
    # if requires_half_prec:
    for k in range(d - 2, 0, -1):  # save the matmul from the last iteration
        B_k1_half.copy_(B_k1)
        # matmul is run on tensor-cores because S and B_k1_half are dtype. Internal accumulation is in fp32 in hardware, but it is truncated to dtype
        torch.matmul(S, B_k1_half, out=SB)
        B_k.copy_(SB).mul_(2.0).sub_(B_k2) # copy_ does casting
        B_k.diagonal().add_(coeffs[k]) # or B_k[diag, diag] += coeffs[k]

        B_k2 = B_k1
        B_k1 = B_k
    # end for k

    B_k1_half.copy_(B_k1)
    torch.matmul(S, B_k1_half, out=SB)
    P = B_k1.copy_(SB).sub_(B_k2)
    P.diagonal().add_(coeffs[0])
    return P

def clenshaw_v3_4(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
    This version is trying to work with fp16/bf16 using tensor-cores
    The version "clenshaw_o1" has the following improvements compared to "clenshaw_initial"
    - removed redundant matmuls for steps k in {d, d-1, 0}. For k=d,d-1, the result of matmul was zero matrix. For k=0, the matmul reduced with a prev step
    - replaced amp.autocast with manual casting to have full control over the types (this might introduce overhead when we convert fp16/bf16 to fp32)

    Args:
        A: The matrix whose -1/4 power should be computed
        coeffs: The coefficients of Chebyshev polynomial used to evaluate A^-1/4 ~= sum_k=0^d c_k T_k(A)
        dtype: data type used to perform matmuls S @ B, can be fp32, fp16 or bf16

    Returns:
        The evaluation of Chebyshev polynomial using Clenshaw's recurrence called P = A^-1/4 = sum_k=0^d c_k T_k(A) (approximation)
    """

    d = coeffs.shape[0] - 1
    FP32 = torch.float32

    ####################################################################################################
    ########## STEP 1
    ########## Compute S, a spectrum-scaled version of A that has spectrum between [-1, 1]
    ####################################################################################################
    scaling = 2 / A.norm(p='fro')
    S = scaling * A  # see PhD notebook #12 page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    S.diagonal().sub_(1.0)
    # S has the data type of A now: float32

    ####################################################################################################
    ########## STEP 2
    ########## Initialize Bk1 (=B_k+1) and Bk2 (=B_k+2) such that we can start iteration from k=d-2
    ########## IMPORTANT: Keep Bk1 and Bk2 in float32 for precision
    ####################################################################################################
    Bk2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=FP32)
    Bk1 = (2 * coeffs[d]) * S  # S is still float32 here
    Bk1.diagonal().add_(coeffs[d - 1])
    Bk = torch.empty_like(A, dtype=FP32)

    ####################################################################################################
    ########## STEP 3
    ########## Have two separate branches for low-precision and full-precision
    ########## IMPORTANT: Keep Bk1 and Bk2 in float32 for precision
    ####################################################################################################
    requires_half_prec = (dtype in [torch.bfloat16, torch.float16])
    if requires_half_prec:
        # store the product S @ B in low-precision
        SB = torch.empty_like(A, dtype=dtype)  # float16 or bfloat16

        # store a low-precision B_k1
        Bk1_half = torch.empty_like(A, dtype=dtype)  # float16 or bfloat16

        # convert S to low-precision now to do S @ B in low-precision on tensor-cores
        S = S.to(dtype)  # S converted to half precision here! This way we save on upcast to float32 when initializing B_k1

        for k in range(d - 2, 0, -1):  # save the matmul from the last iteration by iterating between d-2 down to 1 (exclusively 0)
            # convert Bk1 to low-precision (copy fp32 to fp16/bf16)
            Bk1_half.copy_(Bk1)

            # matmul should run on tensor-cores because S and B_k1_half are fp16/bf16.
            # internal accumulation is in fp32 in hardware, but it is truncated to dtype
            torch.matmul(S, Bk1_half, out=SB)

            # implement recurrence: Bk = 2 * S @ B_k+1 - B_k+2, then add c_k on the diagonal of Bk
            Bk.copy_(SB).mul_(2.0).sub_(Bk2)  # copy_ does casting
            Bk.diagonal().add_(coeffs[k])  # or B_k[diag, diag] += coeffs[k]

            # move pointers
            Bk2 = Bk1
            Bk1 = Bk
        # end for k

        # Here we compute the final approximation of A^-1/4 final step: P = S @ B_1 - B_2 + c_0 * identity
        # at this point, Bk1 contains B_1 and Bk2 contains B2

        # convert Bk1 to fp16/bf16
        Bk1_half.copy_(Bk1)

        # perform S @ B in half-precision on tensor-cores
        torch.matmul(S, Bk1_half, out=SB)

        # compute P = S @ B1 - B2 + c_0 * identity
        P = Bk1.copy_(SB).sub_(Bk2)
        P.diagonal().add_(coeffs[0])
        return P
    else:
        for k in range(d - 2, 0, -1):  # save the matmul from the last iteration by iterating between d-2 down to 1 (exclusively 0)
            # implement Bk = 2 * S @ Bk1 - Bk2 + c_k * identity:

            # store Bk = S @ Bk1
            torch.matmul(S, Bk1, out=Bk)

            # obtain Bk = 2 @ Bk1
            Bk.mul_(2.0).sub_(Bk2)

            # add c_k to the main diagonal
            Bk.diagonal().add_(coeffs[k])

            # move pointers
            Bk2 = Bk1
            Bk1 = Bk
        # end for k

        # evaluate P = S @ B1 - B2 + c_0 * identity
        # here we do not allocate a new P, but we store everything in Bk and rename Bk to "P"

        # Bk = S @ Bk1
        torch.matmul(S, Bk1, out=Bk)

        # Bk = S @ Bk1 - Bk2 + c_0 * identity
        P = Bk.sub_(Bk2)
        P.diagonal().add_(coeffs[0])
        return P

def clenshaw_v4_1(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
        This is the version from 2025-11-23 @ 16:33 (3) (I suppose it's the one I ran when I went to the gym using --wait_pids)
    """
    scaling = A.norm(p='fro')
    S = (2 / scaling) * A  # see PhD notebook #12 page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    S.diagonal().sub_(1)

    S = S.to(dtype)

    requires_amp = (dtype in [torch.bfloat16, torch.float16])
    B_k1 = torch.zeros_like(A, dtype=torch.float32)
    B_k2 = torch.zeros_like(A, dtype=torch.float32)

    d = coeffs.numel() - 1
    for k in range(d, -1, -1):
        with autocast(enabled=requires_amp, dtype=dtype, device_type='cuda'):
            SB = torch.matmul(S, B_k1)
        B_k = 2.0 * SB.to(torch.float32) - B_k2
        B_k.diagonal().add_(coeffs[k])
        B_k2 = B_k1
        B_k1 = B_k
    # end for

    with autocast(enabled=requires_amp, dtype=dtype, device_type='cuda'):
        SB = torch.matmul(S, B_k2)
    P = B_k1 - SB.to(torch.float32)
    return P

@torch.compile
def clenshaw_v4_2(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
        v41 but with custom addmm kernel developed in triton
    """
    assert dtype in [torch.bfloat16, torch.float16]

    scaling = A.norm(p='fro')
    S = (2 / scaling) * A  # see PhD notebook #12 page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    S.diagonal().sub_(1)

    S = S.to(dtype)

    B_k1 = torch.zeros_like(A, dtype=torch.float32)
    B_k2 = torch.zeros_like(A, dtype=torch.float32)

    d = coeffs.numel() - 1
    for k in range(d, -1, -1):
        B_k = clenshaw_kernel_launcher(A=S, B=B_k1, C=B_k2, alpha=2, beta=-1)
        B_k.diagonal().add_(coeffs[k])
        B_k2 = B_k1
        B_k1 = B_k
    # end for

    P = clenshaw_kernel_launcher(A=S, B=Bk2.to(dtype), C=Bk1, alpha=-1, beta=1) # P = Bk1 - S @ Bk2
    return P

@torch.compile
def clenshaw_v4_3(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
        Manual work: initialize S, Bk1,Bk2 in fp32, convert S to half, perform matmul and mul 2 in fp16 and DON'T convert back to float (implicitly done)
    """
    # IMPORTANT: A is converted to low-precision here
    scaling = 2 / A.norm(p='fro')
    S = scaling * A  # see PhD notebook page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    S.diagonal().sub_(1)


    d = coeffs.numel() - 1
    # here, Bk1 and Bk2 will have the same data type as S, but we always need it in full-precision!
    Bk2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=S.dtype) # has the dtype of S, which is the parameter "dtype"
    Bk1 = (2 * coeffs[d]) * S  # is "dtype"
    Bk1.diagonal().add_(coeffs[d - 1])

    S = S.to(dtype)

    for k in range(d-2, 0, -1): # k from d-2 to 1
        SB = S @ Bk1.to(dtype)
        Bk = (2. * SB) - Bk2
        Bk.diagonal().add_(coeffs[k])
        Bk2 = Bk1
        Bk1 = Bk
    P = (S @ Bk1.to(dtype)) - Bk2
    P.diagonal().add_(coeffs[0])
    return P


@torch.compile
def clenshaw_v4_4(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
        Manual work: initialize S, Bk1,Bk2 in fp32, convert S to half, perform matmul and mul 2 in fp16 and DON'T convert back to float (implicitly done)
    """
    # IMPORTANT: A is converted to low-precision here
    scaling = 2 / A.norm(p='fro')
    S = scaling * A  # see PhD notebook page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    S.diagonal().sub_(1)

    d = coeffs.numel() - 1
    # here, Bk1 and Bk2 will have the same data type as S, but we always need it in full-precision!
    Bk2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=S.dtype) # has the dtype of S, which is the parameter "dtype"
    Bk1 = (2 * coeffs[d]) * S  # is "dtype"
    Bk1.diagonal().add_(coeffs[d - 1])

    S = S.to(dtype)

    for k in range(d-2, 0, -1): # k from d-2 to 1
        with autocast(enabled=True, dtype=dtype, device_type='cuda'):
            Bk = 2. * (S @ Bk1) - Bk2
        Bk.diagonal().add_(coeffs[k])
        Bk2 = Bk1
        Bk1 = Bk

    with autocast(enabled=True, dtype=dtype, device_type='cuda'):
        P = S @ Bk1 - Bk2

    P.diagonal().add_(coeffs[0])
    return P

@torch.compile
def clenshaw_v4_5(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
        v41 but with custom addmm kernel developed in triton
    """
    assert dtype in [torch.bfloat16, torch.float16]

    scaling = A.norm(p='fro')
    S = (2 / scaling) * A  # see PhD notebook #12 page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    S.diagonal().sub_(1)

    S = S.to(dtype)

    Bk1 = torch.zeros_like(A, dtype=torch.float32)
    Bk2 = torch.zeros_like(A, dtype=torch.float32)

    d = coeffs.numel() - 1
    for k in range(d, -1, -1):
        Bk = clenshaw_kernel_launcher(A=S, B=Bk1.to(dtype), C=Bk2, alpha=2, beta=-1)
        Bk.diagonal().add_(coeffs[k])
        Bk2 = Bk1
        Bk1 = Bk
    # end for

    P = clenshaw_kernel_launcher(A=S, B=Bk2.to(dtype), C=Bk1, alpha=-1, beta=1)
    return P

@torch.compile
def clenshaw_v4_6(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
        v45 with Bk1 and Bk2 casted to fp16 directly to avoid reading fp32 in the kernel
        extra: remove iterations k=d,d-1,0
    """
    assert dtype in [torch.bfloat16, torch.float16]
    d = coeffs.numel() - 1

    scaling = A.norm(p='fro')
    S = (2 / scaling) * A  # see PhD notebook #12 page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    S.diagonal().sub_(1)

    Bk2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=torch.float32)  # has the dtype of S, which is the parameter "dtype"
    Bk1 = (2 * coeffs[d]) * S
    Bk1.diagonal().add_(coeffs[d - 1])

    S = S.to(dtype)

    for k in range(d-2, 0, -1):
        Bk = clenshaw_kernel_launcher(A=S, B=Bk1.to(dtype), C=Bk2, alpha=2, beta=-1)
        Bk.diagonal().add_(coeffs[k])
        Bk2 = Bk1
        Bk1 = Bk
    # end for

    P = clenshaw_kernel_launcher(A=S, B=Bk1.to(dtype), C=Bk2, alpha=1, beta=-1)
    P.diagonal().add_(coeffs[0])
    return P

@torch.compile
def clenshaw_v4_7(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
    This is v44 with fused 2
        Manual work: initialize S, Bk1,Bk2 in fp32, convert S to half, perform matmul and mul 2 in fp16 and DON'T convert back to float (implicitly done)
    """
    # IMPORTANT: A is converted to low-precision here
    scaling = 2 / A.norm(p='fro')
    Smul2 = scaling * A  # see PhD notebook page 74: S = 2 * [ (A / norm) + eps * I ] - (1 + 2 eps) I = (2 / norm) A - I
    Smul2.diagonal().sub_(1)
    Smul2.mul_(2)

    d = coeffs.numel() - 1
    # here, Bk1 and Bk2 will have the same data type as S, but we always need it in full-precision!
    Bk2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=Smul2.dtype) # has the dtype of S, which is the parameter "dtype"
    Bk1 = (2 * coeffs[d]) * Smul2  # is "dtype"
    Bk1.diagonal().add_(coeffs[d - 1])

    Smul2 = Smul2.to(dtype)

    for k in range(d-2, 0, -1): # k from d-2 to 1
        with autocast(enabled=True, dtype=dtype, device_type='cuda'):
            Bk = (Smul2 @ Bk1) - Bk2
        Bk.diagonal().add_(coeffs[k])
        Bk2 = Bk1
        Bk1 = Bk

    Smul2.mul_(0.5)
    with autocast(enabled=True, dtype=dtype, device_type='cuda'):
        P = Smul2 @ Bk1 - Bk2

    P.diagonal().add_(coeffs[0])
    return P

@torch.compile
def clenshaw_v4_8(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    """
        v46 optimized by ChatGPT
    """
    assert dtype in [torch.bfloat16, torch.float16]
    d = coeffs.numel() - 1
    N = A.shape[0]
    device = A.device

    # --- build S and move to target dtype BEFORE constructing Bk1 ---
    scaling = A.norm(p='fro')
    S = (2.0 / scaling) * A
    S.diagonal().sub_(1.0)
    # move S to the requested dtype and make contiguous
    S = S.to(dtype).contiguous()

    # --- build initial Bk1 in the target dtype (fp16 or bf16) ---
    # compute Bk1 from S (already in dtype), keep it as fp16 for kernel B
    Bk1_fp16 = (2 * coeffs[d]) * S
    # diagonal add must use a matching dtype; coeffs[...] may be float32 so cast
    Bk1_fp16.diagonal().add_(coeffs[d - 1].to(dtype))
    # make sure Bk1_fp16 is contiguous and row-major
    Bk1_fp16 = Bk1_fp16.contiguous()

    # --- Bk2 (C argument) must be fp32 as kernel expects ---
    Bk2_fp32 = coeffs[d] * torch.eye(N, device=device, dtype=torch.float32)

    # --- preallocate one output buffer and reuse to avoid repeated allocations ---
    D_buffer = torch.empty((N, N), device=device, dtype=torch.float32)

    for k in range(d - 2, 0, -1):
        # call kernel with A=S (fp16), B=Bk1_fp16 (fp16), C=Bk2_fp32 (fp32)
        # avoid any inline casting inside the call
        Bk_fp32 = clenshaw_kernel_launcher(A=S, B=Bk1_fp16, C=Bk2_fp32, D=D_buffer, alpha=2.0, beta=-1.0)

        # add diagonal (coeffs[k] is likely float32) to fp32 result
        Bk_fp32.diagonal().add_(coeffs[k].to(torch.float32))

        # prepare for next iteration:
        # - keep Bk2 as fp32 (the raw kernel output)
        # - produce a fp16 version of Bk to reuse as B in next iter (one cast)
        Bk2_fp32 = Bk1_fp16.float()
        Bk1_fp16 = Bk_fp32.half().contiguous()

    # final call: alpha=1, beta=-1
    P_fp32 = clenshaw_kernel_launcher(A=S, B=Bk1_fp16, C=Bk2_fp32, D=D_buffer, alpha=1.0, beta=-1.0)
    P_fp32.diagonal().add_(coeffs[0].to(torch.float32))

    return P_fp32

# @torch.compile
def clenshaw_v51_fp32(A: Tensor, coeffs: Tensor):
    """
        This is v2_3, but:
        - runs only for fp32
        - uses addmm
        - skips redundant matmuls
        - stores result in Bk instead of allocating a new P
    """
    # IMPORTANT: A is converted to low-precision here
    scaling = 2 / A.norm(p='fro')
    S = scaling * A
    S.diagonal().sub_(1)

    d = coeffs.numel() - 1

    Bk2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=torch.float32)
    Bk1 = (2 * coeffs[d]) * S
    Bk1.diagonal().add_(coeffs[d - 1])

    for k in range(d-2, 0, -1): # k from d-2 down to 1
        # nvtx.push_range('addmm')
        Bk = torch.addmm(alpha=2.0, mat1=S, mat2=Bk1, beta=-1.0, input=Bk2, out_dtype=torch.float32)
        # nvtx.pop_range()
        Bk.diagonal().add_(coeffs[k])
        Bk2 = Bk1
        Bk1 = Bk

    # nvtx.push_range('addmm')
    torch.addmm(out=Bk, alpha=1.0, mat1=S, mat2=Bk1, beta=-1.0, input=Bk2, out_dtype=torch.float32)
    # nvtx.pop_range()
    Bk.diagonal().add_(coeffs[0])
    return Bk

# @torch.compile
def clenshaw_v51_fp16(A: Tensor, coeffs: Tensor):
    """
        This is v2_3 that uses addmm to implement D = alpha * A @ B + beta * C, where A and B are fp16 and C is fp32
        - runs only for fp16
        - skips redundant matmuls
        - stores result in Bk instead of allocating P
    """
    # IMPORTANT: A is converted to low-precision here
    scaling = 2 / A.norm(p='fro')
    S = scaling * A
    S.diagonal().sub_(1)

    d = coeffs.numel() - 1

    Bk2 = coeffs[d] * torch.eye(A.shape[0], device=A.device, dtype=torch.float32)
    Bk1 = (2 * coeffs[d]) * S
    Bk1.diagonal().add_(coeffs[d - 1])

    S = S.half() # convert S to fp16

    for k in range(d - 2, 0, -1):  # k from d-2 down to 1
        # nvtx.push_range('addmm')
        Bk = torch.addmm(alpha=2.0, mat1=S, mat2=Bk1.half(), beta=-1.0, input=Bk2, out_dtype=torch.float32)
        # nvtx.pop_range()
        Bk.diagonal().add_(coeffs[k])
        Bk2 = Bk1
        Bk1 = Bk

    # nvtx.push_range('addmm')
    torch.addmm(out=Bk, alpha=1.0, mat1=S, mat2=Bk1.half(), beta=-1.0, input=Bk2, out_dtype=torch.float32)
    # nvtx.pop_range()
    Bk.diagonal().add_(coeffs[0])
    return Bk

def clenshaw_v5_1(A: Tensor, coeffs: Tensor, dtype: torch.dtype):
    if dtype == torch.float16:
        return clenshaw_v51_fp16(A, coeffs)
    if dtype == torch.float32:
        return clenshaw_v51_fp32(A, coeffs)
    raise RuntimeError(f'Function clenshaw_v51 is not implemented for dtype {dtype}')

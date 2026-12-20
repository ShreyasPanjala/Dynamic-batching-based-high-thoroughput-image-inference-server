---
name: ml-supervisor
description: Reviews model correctness, preprocessing equivalence, prediction accuracy, scheduler correctness, and research claim integrity in the dbserve image inference server.
---

# ML Supervisor Skill (`dbserve`)

Use this skill when auditing or modifying model execution, preprocessing, scheduling logic, tests, or research claims in `dbserve`.

## Review Checklist

1. **Model & Precision Correctness**
   - Verify `torch.inference_mode()` / `model.eval()` are active during serving and evaluation.
   - Check FP32 vs. FP16 (autocast/half) prediction agreement (Top-1 agreement, max/mean logit delta, Top-5 overlap) on ImageNet-V2.
   - Verify sequential (`batch_size=1`) vs. batched inference parity under realistic shapes and dtypes.
   - Confirm CUDA availability checks degrade gracefully on CPU-only CI environments without hiding real GPU errors.

2. **Preprocessing Equivalence & Safety**
   - Verify resize/crop/normalization constants match `torchvision` model weights metadata.
   - Check handling of grayscale (`L`), RGBA/LA/palette (`P`), CMYK, 16-bit images, EXIF orientation, extreme aspect ratios, tiny images, and oversized images.
   - Confirm image decoding/pixel-count limits protect against decompression bombs and unbounded CPU/RAM work.
   - Ensure invalid/corrupted inputs fail deterministically with clear HTTP 4xx errors and never poison a batch or crash the scheduler.

3. **Label Mapping Integrity**
   - Verify ImageNet-V2 numeric directory IDs (`"0"`..`"999"`) are parsed as integers and matched directly to `torchvision` class indices — **never** alphabetical directory ordering.
   - Ensure COCO 2017 `val2017` is never scored for ImageNet classification accuracy.

4. **Scheduler Correctness & Concurrency**
   - Verify 1-to-1 prediction-to-request matching inside batched execution (no order drift, no index mix-ups when items are cancelled or dropped).
   - Check cancellation, timeout, queue-full admission rejection, and graceful shutdown (`stop()` drains or fails pending futures cleanly with no hangs or leaked tasks).
   - Verify all four existing modes (`none`, `fixed`, `adaptive`, `slo_aware`) preserve their documented contracts.

5. **Research Claim Integrity**
   - Flag any claim unsupported by logged measurements, missing hardware metadata, or conflating synthetic vs. real-dataset results.
   - Confirm failed, skipped, or degraded runs are reported transparently.

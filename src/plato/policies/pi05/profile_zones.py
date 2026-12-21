import torch

zone = torch.profiler.record_function


class Z:
    """Profiler labels grouped by training phase and model component."""

    TRAIN_STEP = "train.step"
    DATA_TO_DEVICE = "train.data_to_device"
    FORWARD = "train.forward"
    BACKWARD = "train.backward"
    GRAD_NORMS = "train.grad_norms"
    GRAD_CLIP = "train.grad_clip"
    OPTIMIZER_STEP = "train.optimizer_step"
    ZERO_GRAD = "train.zero_grad"
    LOGGING = "train.logging"
    SAVE_CHECKPOINT = "train.save_checkpoint"

    PI0_PREPROCESS_OBSERVATION = "pi0.preprocess_observation"
    PI0_EMBED_PREFIX = "pi0.embed_prefix"
    PI0_EMBED_SUFFIX = "pi0.embed_suffix"
    PI0_PALIGEMMA_FORWARD = "pi0.paligemma_forward"
    PI0_ACTION_OUT_PROJ = "pi0.action_out_proj"
    PI0_FLOW_LOSS = "pi0.flow_loss"

    ADAPTER_CONVERT_OBSERVATION = "adapter.convert_observation"
    ADAPTER_ACTION_PREPARE = "adapter.action_prepare"

    PALIGEMMA_VISION_TOWER = "paligemma.vision_tower"

    @staticmethod
    def joint_layer(layer_idx: int) -> str:
        """Return the profiler label for a joint Gemma layer."""
        return f"Pi0JointGemmaLayer.{layer_idx:02d}"

    @staticmethod
    def siglip_layer(layer_idx: int) -> str:
        """Return the profiler label for a SigLIP encoder layer."""
        return f"siglip_layer.{layer_idx:02d}"

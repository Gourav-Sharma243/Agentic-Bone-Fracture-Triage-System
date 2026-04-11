import matplotlib
import numpy as np
import torch
import torch.nn.functional as F


matplotlib.use("Agg")
from matplotlib import cm


class GradCAM:
    """Grad-CAM visualizer for convolutional classifiers.

    The default target layer matches the last residual block in the project's
    ResNet-18 wrapper: ``model.backbone.layer4[-1]``.
    """

    def __init__(self, model, target_layer=None):
        self.model = model
        self.target_layer = target_layer or self._resolve_default_target_layer(model)
        self._activations = None
        self._gradients = None
        self._hooks = []
        self._register_hooks()

    def _resolve_default_target_layer(self, model):
        if hasattr(model, "backbone") and hasattr(model.backbone, "layer4"):
            return model.backbone.layer4[-1]
        raise ValueError(
            "Could not infer Grad-CAM target layer. Pass target_layer explicitly."
        )

    def _register_hooks(self):
        self._hooks.append(self.target_layer.register_forward_hook(self._save_activations))
        self._hooks.append(
            self.target_layer.register_full_backward_hook(self._save_gradients)
        )

    def _save_activations(self, _module, _inputs, output):
        self._activations = output.detach()

    def _save_gradients(self, _module, _grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def remove_hooks(self):
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    def __del__(self):
        self.remove_hooks()

    @torch.enable_grad()
    def generate_heatmap(self, image_tensor, target_class=None):
        """Generate a normalized Grad-CAM heatmap for a single image tensor.

        Parameters
        ----------
        image_tensor : torch.Tensor
            Shape ``(1, C, H, W)``.
        target_class : int | None
            Class to explain. Defaults to the model's predicted class.

        Returns
        -------
        tuple[np.ndarray, int, float]
            ``(heatmap, class_index, class_probability)``.
        """
        if image_tensor.ndim != 4 or image_tensor.size(0) != 1:
            raise ValueError("image_tensor must have shape (1, C, H, W)")

        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(image_tensor)
        probs = torch.softmax(logits, dim=1)

        if target_class is None:
            target_class = int(torch.argmax(probs, dim=1).item())

        score = logits[:, target_class].sum()
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=image_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        heatmap = cam[0, 0].detach().cpu().numpy()
        heatmap -= heatmap.min()
        max_value = heatmap.max()
        if max_value > 0:
            heatmap /= max_value

        class_prob = float(probs[0, target_class].item())

        self.model.zero_grad(set_to_none=True)
        if was_training:
            self.model.train()

        return heatmap.astype(np.float32), int(target_class), class_prob

    @staticmethod
    def overlay_heatmap(original_image, heatmap, alpha=0.4, cmap_name="jet"):
        """Blend a heatmap onto an image and return an RGB uint8 array."""
        base = np.asarray(original_image)
        cam = np.asarray(heatmap, dtype=np.float32)

        if base.ndim == 2:
            base = np.stack([base] * 3, axis=-1)
        elif base.ndim == 3 and base.shape[2] == 1:
            base = np.repeat(base, 3, axis=2)
        elif base.ndim != 3 or base.shape[2] != 3:
            raise ValueError("original_image must be HxW, HxWx1, or HxWx3")

        base = base.astype(np.float32)
        if base.max() <= 1.0:
            base *= 255.0
        base = np.clip(base, 0, 255)

        if cam.ndim != 2:
            raise ValueError("heatmap must be a 2D array")

        cam = np.clip(cam, 0.0, 1.0)
        heatmap_rgb = cm.get_cmap(cmap_name)(cam)[..., :3] * 255.0

        overlay = (1.0 - alpha) * base + alpha * heatmap_rgb
        return np.clip(overlay, 0, 255).astype(np.uint8)

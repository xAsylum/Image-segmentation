import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

from csdataset.model.feature import Feature, feature_from_id

class Prediction:
    def __init__(self, img: torch.Tensor, mask: torch.Tensor):
        self._mask:np.ndarray = mask.detach().cpu().numpy()
        self._image = img.detach().cpu().permute(1, 2, 0).numpy()

    def show_with_mask(self):
        if self._mask is None:
            raise Exception("Set mask first!")
        plt.imshow(self._image)
        classes = self.detected_classes()
        plt.imshow(self.build_color_mask(classes), alpha=0.5)
        plt.show()

    def detected_classes(self) -> list[Feature]:
        if self._mask is None:
            return []
        classes = np.unique(self._mask)
        return [feature_from_id(id) for id in classes]

    def build_color_mask(self, features: list[Feature]) -> np.ndarray:
        color_mask = np.zeros_like(self._image)

        for feature in features:
            color = np.asarray(feature.get_color(), dtype=self._image.dtype)
            color_mask[self._mask == feature.get_id()] = color / 255.0

        return color_mask

    def build_image(self, selected_ids: list[int], color_mask: np.ndarray) -> np.ndarray:
        if not selected_ids:
            return color_mask
        combined_mask = np.isin(self._mask, selected_ids)[..., None]
        return np.where(combined_mask, self._image, color_mask)
    
    def plot_interactive(self):
        valid_features = self.detected_classes()
        if not valid_features:
            print("No features detected to plot.")
            return

        labels = [f.name for f in valid_features]
        label_ids = [f.get_id() for f in valid_features]
        active = [True] * len(valid_features)
        color_mask = self.build_color_mask(valid_features)

        colors = [np.asarray(f.get_color()) / 255.0 for f in valid_features]
        n = len(valid_features)
        visible_rows = n

        fig, ax_img = plt.subplots(figsize=(10, 6))
        plt.subplots_adjust(left=0.33)

        img_display = ax_img.imshow(self._image)
        ax_img.axis("off")
        ax_img.set_title("Image partitioned by predicted classes")

        ax_list = fig.add_axes(rect=(0.02, 0.1, 0.25, 0.8))
        ax_list.set_xlim(0, 1)
        ax_list.set_ylim(visible_rows, 0)
        ax_list.set_xticks([])
        ax_list.set_yticks([])

        row_patches = []
        check_marks = []

        for i, (label, rgb) in enumerate(zip(labels, colors)):
            r, g, b = rgb
            text_color = "black" if (0.299 * r + 0.587 * g + 0.114 * b) > 0.5 else "white"

            bg = Rectangle(
                (0.02, i + 0.08), 0.96, 0.84,
                facecolor=rgb, edgecolor="black", linewidth=0.8, alpha=1.0
            )
            ax_list.add_patch(bg)
            row_patches.append(bg)

            box = Rectangle(
                (0.06, i + 0.28), 0.08, 0.44,
                facecolor="white", edgecolor="black", linewidth=0.8
            )
            ax_list.add_patch(box)

            mark = Rectangle(
                (0.075, i + 0.36), 0.05, 0.28,
                facecolor="black", edgecolor="none"
            )
            ax_list.add_patch(mark)
            check_marks.append(mark)

            ax_list.text(
                0.18, i + 0.5, label,
                ha="left", va="center", fontsize=9, color=text_color, clip_on=True
            )


        def on_click(event):
            if event.inaxes != ax_list or event.ydata is None:
                return
            idx = int(event.ydata)
            if 0 <= idx < n:
                active[idx] = not active[idx]
                check_marks[idx].set_visible(active[idx])
                selected_ids = [i for i, is_on in zip(label_ids, active) if is_on]
                img_display.set_data(self.build_image(selected_ids, color_mask))
                fig.canvas.draw_idle()

        fig.canvas.mpl_connect("button_press_event", on_click)
        plt.show()
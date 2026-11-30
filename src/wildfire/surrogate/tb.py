"""TensorBoard callback for the MTT surrogate.

The base callback (``wildfire.core.callbacks.TensorBoardCallback``) logs the
scalar curves and then calls ``_log_viz_images``; here that hook renders one
final-arrival-time montage per scene.
"""
from wildfire.core.callbacks import TensorBoardCallback
from wildfire.viz.maps import render_fat_montage


class SurrogateTensorBoardCallback(TensorBoardCallback):
    def _log_viz_images(self, epoch, metrics):
        """Render and log the recorded validation samples as images.

        Per scene: one FAT montage snapshot (predicted vs ground-truth final
        arrival-time maps, one column per sample). Low DPI: a TB dashboard
        snapshot, not an archival figure.
        """
        viz_data = metrics.get('viz')
        if not viz_data:
            return
        for scene, payloads in viz_data.items():
            self._add_viz_image(
                f"viz/{scene}/fat_montage",
                render_fat_montage(
                    [p['pred_history'][-1][1] for p in payloads],
                    [p['gt_history'][-1][1] for p in payloads],
                    [p['idx'] for p in payloads],
                    title=f"{scene} — epoch {epoch}",
                ),
                epoch,
            )

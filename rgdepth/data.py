from pathlib import Path
from nuScenes.manydepth.datasets.nuscenes_dataset import NuScenesDataset

class ReadOnlyScenes(NuScenesDataset):

    def drop_static_samples(self, filtered_samples_json='train_samples_dynamic.json'):
        path = Path(self.nusc.dataroot) / self.nusc.version / filtered_samples_json
        if path.is_file():
            return super().drop_static_samples(filtered_samples_json)
        self.nusc.sample = self.get_samples_below_velocity(0.5)
        self.nusc._token2ind['sample'] = {row['token']: i for (i, row) in enumerate(self.nusc.sample)}

    def write_data_to_json(self, *args, **kwargs):
        raise PermissionError('RGDepth treats the dataset as read-only.')

# Copyright (c) OpenMMLab. All rights reserved.
import importlib.util
import os
import os.path as osp
import sys
import types
from contextlib import nullcontext
from unittest.mock import MagicMock, patch


def _load_test_api_module():
    """Load mmtrack.apis.test with real deps if available, else stubs."""
    try:
        import mmcv  # noqa: F401
        import mmdet  # noqa: F401
        import torch  # noqa: F401

        from mmtrack.apis import test as test_mod
        return test_mod, False
    except Exception:
        pass

    fake_mmcv = types.ModuleType('mmcv')

    class _ProgressBar:

        def __init__(self, task_num=0):
            self.task_num = task_num
            self.completed = 0

        def update(self, num_tasks=1):
            self.completed += num_tasks

    fake_mmcv.ProgressBar = _ProgressBar
    fake_mmcv.imresize = lambda img, size: img
    fake_mmcv.frames2video = MagicMock()
    fake_mmcv.mkdir_or_exist = lambda path: os.makedirs(path, exist_ok=True)
    fake_mmcv.dump = MagicMock()
    fake_mmcv.load = MagicMock()

    fake_mmcv_image = types.ModuleType('mmcv.image')
    fake_mmcv_image.tensor2imgs = lambda img_tensor, **kwargs: [img_tensor]

    fake_mmcv_runner = types.ModuleType('mmcv.runner')
    fake_mmcv_runner.get_dist_info = lambda: (0, 1)

    fake_torch = types.ModuleType('torch')
    fake_torch.no_grad = nullcontext
    fake_torch.distributed = types.ModuleType('torch.distributed')

    fake_mmdet = types.ModuleType('mmdet')
    fake_mmdet_core = types.ModuleType('mmdet.core')
    fake_mmdet_core.encode_mask_results = lambda x: x

    repo_root = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))
    test_api_path = osp.join(repo_root, 'mmtrack', 'apis', 'test.py')

    stubs = {
        'mmcv': fake_mmcv,
        'mmcv.image': fake_mmcv_image,
        'mmcv.runner': fake_mmcv_runner,
        'torch': fake_torch,
        'torch.distributed': fake_torch.distributed,
        'mmdet': fake_mmdet,
        'mmdet.core': fake_mmdet_core,
    }
    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location('mmtrack.apis.test',
                                                      test_api_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, True


class _DummyImage:

    def size(self, dim):
        return 1


class _DummyDataset:

    def __init__(self, length):
        self._length = length

    def __len__(self):
        return self._length


class _DummyDataLoader:

    def __init__(self, num_rank0_items, total_dataset_len):
        self.items = [
            dict(img=[_DummyImage()]) for _ in range(num_rank0_items)
        ]
        self.dataset = _DummyDataset(total_dataset_len)

    def __iter__(self):
        return iter(self.items)


class _SpyProgressBar:

    def __init__(self, task_num=0):
        self.task_num = task_num
        self.completed = 0
        self.instances.append(self)

    def update(self, num_tasks=1):
        self.completed += num_tasks


def _run_multi_gpu_test_with_rank0_count(num_rank0_items, total_dataset_len,
                                         world_size):
    test_mod, _ = _load_test_api_module()
    _SpyProgressBar.instances = []
    data_loader = _DummyDataLoader(num_rank0_items, total_dataset_len)
    model = MagicMock()
    model.side_effect = lambda **kwargs: dict(track_bboxes=[[1]])

    dist_patch = patch.object(
        test_mod, 'get_dist_info', return_value=(0, world_size))
    bar_patch = patch.object(test_mod.mmcv, 'ProgressBar', _SpyProgressBar)
    collect_patch = patch.object(
        test_mod, 'collect_results_cpu', return_value=dict(track_bboxes=[]))
    sleep_patch = patch.object(test_mod.time, 'sleep')
    with dist_patch, bar_patch, collect_patch, sleep_patch:
        test_mod.multi_gpu_test(model, data_loader, tmpdir='unused')

    assert len(_SpyProgressBar.instances) == 1
    return _SpyProgressBar.instances[0]


def test_multi_gpu_test_progress_bar_when_rank0_has_fewer_frames():
    bar = _run_multi_gpu_test_with_rank0_count(
        num_rank0_items=5, total_dataset_len=21, world_size=3)
    assert bar.completed == 21


def test_multi_gpu_test_progress_bar_when_rank0_has_more_frames():
    bar = _run_multi_gpu_test_with_rank0_count(
        num_rank0_items=9, total_dataset_len=21, world_size=3)
    assert bar.completed == 21


def test_multi_gpu_test_progress_bar_clamps_non_multiple_remainder():
    bar = _run_multi_gpu_test_with_rank0_count(
        num_rank0_items=7, total_dataset_len=20, world_size=3)
    assert bar.completed == 20

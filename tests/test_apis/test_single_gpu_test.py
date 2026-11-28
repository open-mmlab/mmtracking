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

    def __getitem__(self, item):
        return self


class _DummyDataContainer:

    def __init__(self, data):
        self.data = data


class _DummyDataset:

    def __init__(self, length):
        self._length = length

    def __len__(self):
        return self._length


class _DummyDataLoader:

    def __init__(self, items):
        self.items = items
        self.dataset = _DummyDataset(len(items))

    def __iter__(self):
        return iter(self.items)


def test_single_gpu_test_handles_posix_paths_under_windows_sep(tmp_path):
    test_mod, _ = _load_test_api_module()

    items = [
        dict(
            img=[_DummyImage()],
            img_metas=[
                _DummyDataContainer([[
                    dict(
                        img_norm_cfg=dict(),
                        img_shape=(4, 4, 3),
                        ori_shape=(4, 4, 3),
                        ori_filename='val/seq_0/000001.jpg',
                        frame_id=0)
                ]])
            ]),
        dict(
            img=[_DummyImage()],
            img_metas=[
                _DummyDataContainer([[
                    dict(
                        img_norm_cfg=dict(),
                        img_shape=(4, 4, 3),
                        ori_shape=(4, 4, 3),
                        ori_filename='val/seq_1/000001.jpg',
                        frame_id=0)
                ]])
            ]),
    ]
    data_loader = _DummyDataLoader(items)

    seq0_dir = tmp_path / 'val' / 'seq_0'
    seq0_dir.mkdir(parents=True)
    (seq0_dir / '000001.jpg').write_bytes(b'')

    model = MagicMock()
    model.side_effect = lambda **kwargs: dict(det_bboxes=[])

    t2i_patch = patch.object(
        test_mod,
        'tensor2imgs',
        side_effect=lambda img_tensor, **kwargs: [img_tensor])
    resize_patch = patch.object(
        test_mod.mmcv, 'imresize', side_effect=lambda img, size: img)
    bar_patch = patch.object(test_mod.mmcv, 'ProgressBar')
    f2v_patch = patch.object(test_mod.mmcv, 'frames2video')
    sep_patch = patch.object(test_mod.os, 'sep', '\\')
    with t2i_patch, resize_patch, bar_patch, f2v_patch as mock_f2v, sep_patch:
        results = test_mod.single_gpu_test(
            model, data_loader, show=False, out_dir=str(tmp_path))

    expected_dir = osp.join(str(tmp_path), 'val/seq_0')
    assert len(results['det_bboxes']) == 2
    mock_f2v.assert_called_once_with(
        expected_dir,
        osp.join(expected_dir, 'out_video.mp4'),
        fps=3,
        fourcc='mp4v',
        filename_tmpl='{:06d}.jpg',
        start=1,
        end=1,
        show_progress=False)


def test_single_gpu_test_handles_flat_ori_filename(tmp_path):
    test_mod, _ = _load_test_api_module()

    items = [
        dict(
            img=[_DummyImage()],
            img_metas=[
                _DummyDataContainer([[
                    dict(
                        img_norm_cfg=dict(),
                        img_shape=(4, 4, 3),
                        ori_shape=(4, 4, 3),
                        ori_filename='000001.jpg',
                        frame_id=0)
                ]])
            ]),
        dict(
            img=[_DummyImage()],
            img_metas=[
                _DummyDataContainer([[
                    dict(
                        img_norm_cfg=dict(),
                        img_shape=(4, 4, 3),
                        ori_shape=(4, 4, 3),
                        ori_filename='000002.jpg',
                        frame_id=0)
                ]])
            ]),
    ]
    data_loader = _DummyDataLoader(items)
    (tmp_path / '000001.jpg').write_bytes(b'')

    model = MagicMock()
    model.side_effect = lambda **kwargs: dict(det_bboxes=[])

    t2i_patch = patch.object(
        test_mod,
        'tensor2imgs',
        side_effect=lambda img_tensor, **kwargs: [img_tensor])
    resize_patch = patch.object(
        test_mod.mmcv, 'imresize', side_effect=lambda img, size: img)
    bar_patch = patch.object(test_mod.mmcv, 'ProgressBar')
    f2v_patch = patch.object(test_mod.mmcv, 'frames2video')
    with t2i_patch, resize_patch, bar_patch, f2v_patch as mock_f2v:
        results = test_mod.single_gpu_test(
            model, data_loader, show=False, out_dir=str(tmp_path))

    assert len(results['det_bboxes']) == 2
    mock_f2v.assert_called_once_with(
        str(tmp_path),
        osp.join(str(tmp_path), 'out_video.mp4'),
        fps=3,
        fourcc='mp4v',
        filename_tmpl='{:06d}.jpg',
        start=1,
        end=1,
        show_progress=False)

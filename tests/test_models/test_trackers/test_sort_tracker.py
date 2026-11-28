# Copyright (c) OpenMMLab. All rights reserved.
import importlib.util
import itertools
import os.path as osp
import sys
import types
from unittest.mock import MagicMock, patch


def _load_sort_tracker_module():
    """Load SortTracker with real deps if available, else minimal stubs."""
    try:
        import torch
        from mmdet.core.bbox.demodata import random_boxes  # noqa: F401

        from mmtrack.models import TRACKERS, KalmanFilter  # noqa: F401
        return TRACKERS.get('SortTracker'), torch, False
    except Exception:
        pass

    class _FakeArray:

        def __init__(self, data, scalar=False):
            self.scalar = scalar
            if scalar:
                self.data = data
            elif data and isinstance(data[0], (list, tuple)):
                self.data = [list(r) for r in data]
            else:
                self.data = list(data)

        @property
        def ndim(self):
            if self.scalar:
                return 0
            if self.data and isinstance(self.data[0], list):
                return 2
            return 1

        @property
        def shape(self):
            if self.scalar:
                return ()
            if self.ndim == 2:
                return (len(self.data), len(self.data[0]) if self.data else 0)
            return (len(self.data), )

        def size(self, dim):
            return self.shape[dim]

        def __len__(self):
            return len(self.data)

        def __iter__(self):
            if self.ndim == 2:
                return (_FakeTensor(row) for row in self.data)
            return (_FakeTensor(x, scalar=True) for x in self.data)

        def __getitem__(self, item):
            if item is None:
                if self.scalar:
                    return _FakeTensor([self.data])
                return _FakeTensor([self.data])
            if isinstance(item, _FakeTensor):
                item = item.data
            if isinstance(item, list) and item and isinstance(item[0], bool):
                rows = [r for r, flag in zip(self.data, item) if flag]
                return _FakeTensor(rows)
            if isinstance(item, list):
                return _FakeTensor([self.data[i] for i in item])
            if isinstance(item, tuple):
                r_sel, c_sel = item
                if isinstance(r_sel, int) and isinstance(c_sel, int):
                    return self.data[r_sel][c_sel]
                rows = self.data[r_sel] if isinstance(r_sel, slice) else (
                    [self.data[i] for i in r_sel]
                    if isinstance(r_sel, list) else [self.data[r_sel]])
                if isinstance(c_sel, slice):
                    out = [row[c_sel] for row in rows]
                    return _FakeTensor(out)
                out = [row[c_sel] for row in rows]
                return _FakeTensor(out)
            if isinstance(item, slice):
                return _FakeTensor(self.data[item])
            val = self.data[item]
            if isinstance(val, list):
                return _FakeTensor(val)
            return _FakeTensor(val, scalar=True)

        def __setitem__(self, key, value):
            if isinstance(key, _FakeTensor):
                key = key.data
            if isinstance(value, _FakeTensor):
                value = value.data
            if isinstance(key, list) and key and isinstance(key[0], bool):
                vals = list(value)
                vi = 0
                for idx, flag in enumerate(key):
                    if flag:
                        self.data[idx] = vals[vi]
                        vi += 1
            elif isinstance(key, list):
                for idx, val in zip(key, list(value)):
                    self.data[idx] = val
            else:
                self.data[int(key)] = value

        def __eq__(self, other):
            if isinstance(other, _FakeTensor):
                other = other.data
            if self.scalar:
                return self.data == other
            return _FakeTensor([x == other for x in self.data])

        def __ne__(self, other):
            eq = self.__eq__(other)
            if isinstance(eq, bool):
                return not eq
            return _FakeTensor([not x for x in eq.data])

        def __lt__(self, other):
            if isinstance(other, _FakeTensor):
                other = other.data
            if self.scalar:
                return self.data < other
            return _FakeTensor([x < other for x in self.data])

        def __ge__(self, other):
            if isinstance(other, _FakeTensor):
                other = other.data
            if self.scalar:
                return self.data >= other
            return _FakeTensor([x >= other for x in self.data])

        def __gt__(self, other):
            if isinstance(other, _FakeTensor):
                other = other.data
            if self.scalar:
                return self.data > other
            return _FakeTensor([x > other for x in self.data])

        def __bool__(self):
            if self.scalar:
                return bool(self.data)
            if len(self.data) == 1:
                return bool(self.data[0])
            raise ValueError('The truth value of an array is ambiguous')

        def __sub__(self, other):
            if isinstance(other, _FakeTensor) and other.scalar:
                other = other.data
            if isinstance(other, (int, float)):
                if self.scalar:
                    return _FakeTensor(self.data - other, scalar=True)
                return _FakeTensor([[v - other for v in r]
                                    for r in self.data] if self.ndim ==
                                   2 else [v - other for v in self.data])
            if self.scalar:
                return _FakeTensor(self.data - other.data, scalar=True)
            return _FakeTensor([[a - b for a, b in zip(r1, r2)]
                                for r1, r2 in zip(self.data, other.data)])

        def __rsub__(self, other):
            if isinstance(other, _FakeTensor) and other.scalar:
                other = other.data
            if isinstance(other, (int, float)):
                if self.scalar:
                    return _FakeTensor(other - self.data, scalar=True)
                return _FakeTensor([[other - v for v in r]
                                    for r in self.data] if self.ndim ==
                                   2 else [other - v for v in self.data])
            raise TypeError

        def __int__(self):
            return int(self.data if self.scalar else self.data[0])

        def squeeze(self, dim=None):
            if dim == 0 and self.ndim == 2 and len(self.data) == 1:
                return _FakeTensor(self.data[0])
            if dim == 1 and self.ndim == 2:
                return _FakeTensor([r[0] for r in self.data])
            return self

        def sum(self):
            return sum(1 if x else 0 for x in self.data)

        def clone(self):
            return _FakeTensor(self.data)

        def cpu(self):
            return self

        def numpy(self):
            return self

        def tolist(self):
            return list(self.data)

    class _FakeTensor(_FakeArray):
        pass

    fake_torch = types.ModuleType('torch')
    fake_torch.long = int
    fake_torch.Tensor = _FakeTensor
    fake_torch.tensor = lambda data, dtype=None: _FakeTensor(data)
    fake_torch.arange = lambda start, end, dtype=None: _FakeTensor(
        list(range(int(start), int(end))))
    fake_torch.full = lambda shape, val, dtype=None: _FakeTensor([val] * int(
        shape[0]))
    fake_torch.nonzero = lambda cond: _FakeTensor(
        [[i] for i, flag in enumerate(cond.data) if flag])
    fake_torch.cat = lambda seq, dim=0: _FakeTensor(
        [row for item in seq for row in item.data])
    fake_torch.nn = types.ModuleType('torch.nn')
    fake_torch.nn.functional = types.ModuleType('torch.nn.functional')

    fake_np = types.ModuleType('numpy')
    fake_np.isfinite = lambda x: True

    fake_mmcv = types.ModuleType('mmcv')
    fake_mmcv_runner = types.ModuleType('mmcv.runner')

    class _BaseModule:

        def __init__(self, init_cfg=None):
            self.init_cfg = init_cfg

    fake_mmcv_runner.BaseModule = _BaseModule
    fake_mmcv_runner.force_fp32 = lambda *a, **kw: (lambda fn: fn)

    def _bbox_overlaps(bboxes1, bboxes2):
        b1 = bboxes1.data
        b2 = bboxes2.data
        ious = []
        for x1, y1, x2, y2 in b1:
            row = []
            area1 = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            for bx1, by1, bx2, by2 in b2:
                area2 = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                ix1 = max(x1, bx1)
                iy1 = max(y1, by1)
                ix2 = min(x2, bx2)
                iy2 = min(y2, by2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = area1 + area2 - inter
                row.append(inter / union if union > 0 else 0.0)
            ious.append(row)
        return _FakeTensor(ious)

    fake_mmdet = types.ModuleType('mmdet')
    fake_mmdet_core = types.ModuleType('mmdet.core')
    fake_mmdet_core.bbox_overlaps = _bbox_overlaps

    def _linear_sum_assignment(cost_matrix):
        mat = cost_matrix.data if hasattr(cost_matrix, 'data') else cost_matrix
        nrows = len(mat)
        ncols = len(mat[0]) if nrows else 0
        k = min(nrows, ncols)
        best_cost = float('inf')
        best_pair = ([], [])
        if nrows <= ncols:
            for cols in itertools.permutations(range(ncols), k):
                cost = sum(mat[r][c] for r, c in enumerate(cols))
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (list(range(nrows)), list(cols))
        else:
            for rows in itertools.permutations(range(nrows), k):
                cost = sum(mat[r][c] for c, r in enumerate(rows))
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (list(rows), list(range(ncols)))
        return best_pair

    fake_motmetrics = types.ModuleType('motmetrics')
    fake_motmetrics_lap = types.ModuleType('motmetrics.lap')
    fake_motmetrics_lap.linear_sum_assignment = _linear_sum_assignment

    class _Registry:

        def register_module(self):
            return lambda cls: cls

    fake_mmtrack = types.ModuleType('mmtrack')
    fake_mmtrack_core = types.ModuleType('mmtrack.core')
    fake_mmtrack_core.imrenormalize = lambda *a, **kw: None
    fake_mmtrack_bbox = types.ModuleType('mmtrack.core.bbox')
    fake_mmtrack_bbox.bbox_xyxy_to_cxcyah = lambda bboxes: _FakeTensor(
        [[(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0, (b[2] - b[0]) /
          (b[3] - b[1]), b[3] - b[1]] for b in bboxes.data])
    fake_mmtrack_models = types.ModuleType('mmtrack.models')
    fake_mmtrack_models.TRACKERS = _Registry()
    fake_trackers_pkg = types.ModuleType('mmtrack.models.trackers')

    repo_root = osp.abspath(osp.join(osp.dirname(__file__), '..', '..', '..'))
    base_path = osp.join(repo_root, 'mmtrack', 'models', 'trackers',
                         'base_tracker.py')
    sort_path = osp.join(repo_root, 'mmtrack', 'models', 'trackers',
                         'sort_tracker.py')
    fake_trackers_pkg.__path__ = [osp.dirname(base_path)]

    stubs = {
        'numpy': fake_np,
        'torch': fake_torch,
        'torch.nn': fake_torch.nn,
        'torch.nn.functional': fake_torch.nn.functional,
        'mmcv': fake_mmcv,
        'mmcv.runner': fake_mmcv_runner,
        'mmdet': fake_mmdet,
        'mmdet.core': fake_mmdet_core,
        'motmetrics': fake_motmetrics,
        'motmetrics.lap': fake_motmetrics_lap,
        'mmtrack': fake_mmtrack,
        'mmtrack.core': fake_mmtrack_core,
        'mmtrack.core.bbox': fake_mmtrack_bbox,
        'mmtrack.models': fake_mmtrack_models,
        'mmtrack.models.trackers': fake_trackers_pkg,
    }

    with patch.dict(sys.modules, stubs):
        base_spec = importlib.util.spec_from_file_location(
            'mmtrack.models.trackers.base_tracker', base_path)
        base_mod = importlib.util.module_from_spec(base_spec)
        sys.modules['mmtrack.models.trackers.base_tracker'] = base_mod
        base_spec.loader.exec_module(base_mod)

        sort_spec = importlib.util.spec_from_file_location(
            'mmtrack.models.trackers.sort_tracker', sort_path)
        sort_mod = importlib.util.module_from_spec(sort_spec)
        sys.modules['mmtrack.models.trackers.sort_tracker'] = sort_mod
        sort_spec.loader.exec_module(sort_mod)

        return sort_mod.SortTracker, fake_torch, True


def _make_model():
    model = MagicMock()
    model.with_motion = True
    model.motion.initiate.side_effect = lambda bbox: (bbox, None)
    model.motion.update.side_effect = lambda mean, cov, bbox: (bbox, None)
    model.motion.track.side_effect = lambda tracks, bboxes: (tracks, None)
    return model


def test_sort_tracker_reassociates_after_occlusion_without_reid():
    SortTracker, torch_mod, using_stubs = _load_sort_tracker_module()
    tracker = SortTracker(
        obj_score_thr=0.3,
        reid=None,
        match_iou_thr=0.5,
        num_tentatives=3,
        num_frames_retain=1000)
    model = _make_model()
    tracker.kf = model.motion

    img = MagicMock() if using_stubs else torch_mod.zeros((1, 3, 64, 64))
    img_metas = [dict(scale_factor=1.0)]

    box0 = [10.0, 10.0, 50.0, 50.0, 0.9]
    box1 = [100.0, 100.0, 140.0, 140.0, 0.9]
    box2 = [200.0, 200.0, 240.0, 240.0, 0.9]

    def make_dets(rows):
        bboxes = torch_mod.tensor(rows)
        labels = torch_mod.tensor([0] * len(rows))
        return bboxes, labels

    # Frames 0..2: confirm all 3 tracks with ids [0, 1, 2].
    for frame_id in range(3):
        bboxes, labels = make_dets([box0, box1, box2])
        _, _, ids = tracker.track(img, img_metas, model, bboxes, labels,
                                  frame_id)
        assert ids.tolist() == [0, 1, 2]

    # Frames 3..4: objects 1 and 2 are temporarily occluded.
    for frame_id in range(3, 5):
        bboxes, labels = make_dets([box0])
        _, _, ids = tracker.track(img, img_metas, model, bboxes, labels,
                                  frame_id)
        assert ids.tolist() == [0]

    # Frame 5: objects 1 and 2 reappear and must retain ids 1 and 2.
    bboxes, labels = make_dets([box0, box1, box2])
    _, _, ids = tracker.track(img, img_metas, model, bboxes, labels, 5)
    assert ids.tolist() == [0, 1, 2]


def test_sort_tracker_drops_expired_tracks_without_reid():
    SortTracker, torch_mod, using_stubs = _load_sort_tracker_module()
    tracker = SortTracker(
        obj_score_thr=0.3,
        reid=None,
        match_iou_thr=0.5,
        num_tentatives=2,
        num_frames_retain=3)
    model = _make_model()
    tracker.kf = model.motion

    img = MagicMock() if using_stubs else torch_mod.zeros((1, 3, 64, 64))
    img_metas = [dict(scale_factor=1.0)]

    box0 = [10.0, 10.0, 50.0, 50.0, 0.9]
    box1 = [100.0, 100.0, 140.0, 140.0, 0.9]

    def make_dets(rows):
        return torch_mod.tensor(rows), torch_mod.tensor([0] * len(rows))

    # Confirm tracks 0 and 1 on frames 0 and 1.
    for frame_id in range(2):
        bboxes, labels = make_dets([box0, box1])
        _, _, ids = tracker.track(img, img_metas, model, bboxes, labels,
                                  frame_id)
        assert ids.tolist() == [0, 1]

    # Disappear on frames 2, 3, 4 (>= num_frames_retain=3 -> popped at 4).
    for frame_id in range(2, 5):
        bboxes, labels = make_dets([box0])
        _, _, ids = tracker.track(img, img_metas, model, bboxes, labels,
                                  frame_id)
        assert ids.tolist() == [0]

    # Reappear on frame 5: track 1 expired, so it gets new id 2.
    bboxes, labels = make_dets([box0, box1])
    _, _, ids = tracker.track(img, img_metas, model, bboxes, labels, 5)
    assert ids.tolist() == [0, 2]

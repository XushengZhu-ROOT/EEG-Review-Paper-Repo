import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from utils.util import to_tensor
import os
import re
import random
import lmdb
import pickle
from scipy import signal
from collections import defaultdict

_SUBJECT_RE = re.compile(r'(S\d+)_Sess\d+_FB\d+\.pickle$')


def extract_subject_id_from_name(name):
    match = _SUBJECT_RE.match(os.path.basename(name))
    return match.group(1) if match else None


class CustomDataset(Dataset):
    def __init__(
            self,
            data_dir,
            mode='train',
            channel_size=56,
            window_size=3,
            return_sample_id=False,
            file_list=None,
    ):
        super(CustomDataset, self).__init__()
        # [KaggleERN bestval] 按最佳 epoch checkpoint 做事后干净推理时用；不影响现有
        # 训练/评估行为（默认 False）。sample_id 就是 preprocess_KaggleERN_new.ipynb
        # 存盘时用的 epoch_id（形如 "S02_Sess01_FB004"，即文件名去掉 .pickle），
        # 前缀 "S(\d+)_" 就是被试号，跟 finetune_evaluator.py 的
        # save_fold_predictions_npz 已经在用的 subj_re 保持一致。
        self.return_sample_id = return_sample_id
        # [bugfix] os.listdir 不保证顺序；sort 一下让 train/val/test 每次构造的文件
        # 顺序都一样，方便复现和跟 sample_id 排序后的 npz 对齐（val/test 用 shuffle=False，
        # 顺序不稳定会让"这次跑出来的第 N 个 batch"不可复现，虽不影响最终聚合指标）。
        if file_list is not None:
            self.files = sorted(file_list, key=os.path.basename)
        else:
            self.files = sorted(
                os.path.join(data_dir, mode, file) for file in os.listdir(os.path.join(data_dir, mode))
            )
        self.channel_size = channel_size
        self.window_size = window_size

    def __len__(self):
        return len((self.files))

    def __getitem__(self, idx):
        file = self.files[idx]
        data_dict = pickle.load(open(file, 'rb'))
        data = data_dict['signal']
        # print("Shape of data[X]: ", data.shape)
        label = data_dict['label']
        # data = signal.resample(data, 2000, axis=-1)
        data = data.reshape(self.channel_size, self.window_size, 200) # for 30 channels
        if self.return_sample_id:
            sample_id = os.path.splitext(os.path.basename(file))[0]
            return data/100, label, sample_id
        return data/100, label

    def collate(self, batch):
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        if self.return_sample_id:
            # epoch_id equals sample_id
            sample_ids = [x[2] for x in batch]
            return to_tensor(x_data), to_tensor(y_label), sample_ids, sample_ids
        return to_tensor(x_data), to_tensor(y_label)


class LoadDataset(object):
    def __init__(self, params):
        self.params = params
        self.datasets_dir = params.datasets_dir
        self.channel_size = params.channel_size
        self.window_size = params.window_size

    def get_data_loader(self):
        split_mode = getattr(self.params, 'split_mode', 'random_epoch')
        if split_mode == 'subject_independent':
            return self._get_data_loader_subject_independent()
        return self._get_data_loader_random_epoch()

    def _get_data_loader_random_epoch(self):
        train_set = CustomDataset(self.datasets_dir, mode='train', channel_size=self.channel_size, window_size=self.window_size)
        val_set = CustomDataset(self.datasets_dir, mode='val', channel_size=self.channel_size, window_size=self.window_size)
        test_set = CustomDataset(self.datasets_dir, mode='test', channel_size=self.channel_size, window_size=self.window_size)
        print(len(train_set), len(val_set), len(test_set))
        print(len(train_set) + len(val_set) + len(test_set))
        return self._build_loaders(train_set, val_set, test_set)

    def _collect_all_pickle_files(self):
        all_files = []
        for mode in ['train', 'val', 'test']:
            mode_dir = os.path.join(self.datasets_dir, mode)
            if not os.path.isdir(mode_dir):
                continue
            for fname in os.listdir(mode_dir):
                if fname.endswith('.pickle'):
                    all_files.append(os.path.join(mode_dir, fname))
        return all_files

    def _group_files_by_subject(self, all_files):
        subject_to_files = defaultdict(list)
        skipped = 0
        for fpath in all_files:
            sid = extract_subject_id_from_name(fpath)
            if sid is None:
                skipped += 1
                continue
            subject_to_files[sid].append(fpath)
        if skipped > 0:
            print(f"[subject_independent] Warning: skipped {skipped} files without recognizable Subject ID")
        return subject_to_files

    def _get_data_loader_subject_independent(self):
        val_subject = getattr(self.params, 'val_subject', None)
        test_subject = getattr(self.params, 'test_subject', None)
        if not val_subject or not test_subject:
            raise ValueError("split_mode=subject_independent requires both --val_subject and --test_subject")

        all_files = self._collect_all_pickle_files()
        names = [os.path.basename(f) for f in all_files]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate trial files across train/val/test under {self.datasets_dir}")
        subject_to_files = self._group_files_by_subject(all_files)
        subjects = sorted(subject_to_files.keys())
        n = len(subjects)
        if n < 3:
            raise ValueError(f"Need at least 3 subjects under {self.datasets_dir}, got {n}: {subjects}")
        fold_idx = getattr(self.params, 'fold_idx', 0)
        expected = (subjects[fold_idx % n], subjects[(fold_idx + 1) % n])
        if not 0 <= fold_idx < n or (test_subject, val_subject) != expected:
            raise ValueError(
                f"Fold {fold_idx} must use test/val {expected} (subjects {subjects}); "
                f"got test={test_subject}, val={val_subject}"
            )

        train_subjects = [s for s in subjects if s not in (val_subject, test_subject)]

        print("=" * 70)
        print(f"[subject_independent] All subjects ({n}): {subjects}")
        print(f"  Fold  {fold_idx}")
        print(f"  Train ({len(train_subjects)}): {train_subjects}")
        print(f"  Val   (1): {val_subject}")
        print(f"  Test  (1): {test_subject}")
        print("=" * 70)

        def gather(subj_list):
            files = []
            for s in subj_list:
                files.extend(subject_to_files[s])
            return files

        train_set = CustomDataset(
            self.datasets_dir, mode='train',
            channel_size=self.channel_size, window_size=self.window_size,
            file_list=gather(train_subjects),
        )
        val_set = CustomDataset(
            self.datasets_dir, mode='val',
            channel_size=self.channel_size, window_size=self.window_size,
            file_list=gather([val_subject]),
        )
        test_set = CustomDataset(
            self.datasets_dir, mode='test',
            channel_size=self.channel_size, window_size=self.window_size,
            file_list=gather([test_subject]),
            return_sample_id=True,
        )
        print(f"[split_mode=subject_independent] Dataset sizes - Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")
        return self._build_loaders(train_set, val_set, test_set)

    def _build_loaders(self, train_set, val_set, test_set):
        data_loader = {
            'train': DataLoader(
                train_set,
                batch_size=self.params.batch_size,
                collate_fn=train_set.collate,
                shuffle=True,
            ),
            'val': DataLoader(
                val_set,
                batch_size=self.params.batch_size,
                collate_fn=val_set.collate,
                shuffle=False,
            ),
            'test': DataLoader(
                test_set,
                batch_size=self.params.batch_size,
                collate_fn=test_set.collate,
                shuffle=False,
            ),
        }
        return data_loader

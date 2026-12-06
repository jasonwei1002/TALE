import torch
import pandas as pd
from torch.utils.data import Dataset, Sampler
import numpy as np
from sklearn.model_selection import train_test_split
from torchvision.transforms import transforms
import wfdb
from tqdm import tqdm
import os
from pathlib import Path
# these two datasets will read the raw ecg

class Ori_MIMIC_E_T_Dataset(Dataset):
    def __init__(self, ecg_meta_path, transform=None, **args):
        self.ecg_meta_path = ecg_meta_path
        self.mode = args['train_test']
        self.text_csv = args['text_csv']
        self.record_csv = args['record_csv']
        self.transform = transform

    def __len__(self):
        return (self.text_csv.shape[0])

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        # get ecg
        study_id = self.text_csv['study_id'].iloc[idx]
        if study_id == self.record_csv['study_id'].iloc[idx]:
            path = self.record_csv['path'].iloc[idx]
        else:
            print('Error: study_id not match!')
        path = os.path.join(self.ecg_meta_path, path)
        ecg = wfdb.rdsamp(path)[0]
        ecg = ecg.T

        # check nan and inf
        if np.isinf(ecg).sum() == 0:
            for i in range(ecg.shape[0]):
                nan_idx = np.where(np.isnan(ecg[:, i]))[0]
                for idx in nan_idx:
                    ecg[idx, i] = np.mean(ecg[max(0, idx-6):min(idx+6, ecg.shape[0]), i])
        if np.isnan(ecg).sum() == 0:
            for i in range(ecg.shape[0]):
                inf_idx = np.where(np.isinf(ecg[:, i]))[0]
                for idx in inf_idx:
                    ecg[idx, i] = np.mean(ecg[max(0, idx-6):min(idx+6, ecg.shape[0]), i])

        # noramlize
        ecg = (ecg - np.min(ecg))/(np.max(ecg) - np.min(ecg) + 1e-8)

        # get raw text
        report = self.text_csv.iloc[idx][['report_0', 'report_1',
       'report_2', 'report_3', 'report_4', 'report_5', 'report_6', 'report_7',
       'report_8', 'report_9', 'report_10', 'report_11', 'report_12',
       'report_13', 'report_14', 'report_15', 'report_16', 'report_17']]
        # only keep not NaN
        report = report[~report.isna()]
        # concat the report
        report = '. '.join(report)
        # preprocessing on raw text
        report = report.replace('EKG', 'ECG')
        report = report.replace('ekg', 'ecg')
        report = report.strip('*** ')
        report = report.strip(' ***')
        report = report.strip('***')
        report = report.strip('=-')
        report = report.strip('=')
        # convert to all lower case
        report = report.lower()

        sample = {'ecg': ecg, 'raw_text': report}

        if self.transform:
            if self.mode == 'train':
                sample['ecg'] = self.transform(sample['ecg'])
                sample['ecg'] = torch.squeeze(sample['ecg'], dim=0)
            else:
                sample['ecg'] = self.transform(sample['ecg'])
                sample['ecg'] = torch.squeeze(sample['ecg'], dim=0)
        return sample


class Ori_ECG_TEXT_Dsataset:

    def __init__(self, ecg_path, csv_path, dataset_name='mimic'):
        # if you use this dataset, please replace ecg_path from config.yaml to the 'your path/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0'
        self.ecg_path = ecg_path
        self.csv_path = csv_path
        self.dataset_name = dataset_name
        self.csv = pd.read_csv(self.csv_path, low_memory=False)
        self.record_csv = pd.read_csv(os.path.join(self.ecg_path, 'record_list.csv'), low_memory=False)
        
        # sort and reset index by study_id
        self.csv = self.csv.sort_values(by=['study_id'])
        self.csv.reset_index(inplace=True, drop=True)
        self.record_csv = self.record_csv.sort_values(by=['study_id'])
        self.record_csv.reset_index(inplace=True, drop=True)

        # split train and val
        self.train_csv, self.val_csv, self.train_record_csv, self.val_record_csv = \
            train_test_split(self.csv, self.record_csv, test_size=0.02, random_state=42)
        # sort and reset index by study_id
        self.train_csv = self.train_csv.sort_values(by=['study_id'])
        self.val_csv = self.val_csv.sort_values(by=['study_id'])
        self.train_csv.reset_index(inplace=True, drop=True)
        self.val_csv.reset_index(inplace=True, drop=True)

        self.train_record_csv = self.train_record_csv.sort_values(by=['study_id'])
        self.val_record_csv = self.val_record_csv.sort_values(by=['study_id'])
        self.train_record_csv.reset_index(inplace=True, drop=True)
        self.val_record_csv.reset_index(inplace=True, drop=True)
        
        print(f'train size: {self.train_csv.shape[0]}')
        print(f'val size: {self.val_csv.shape[0]}')

    def get_dataset(self, train_test, T=None):

        if train_test == 'train':
            print('Apply Train-stage Transform!')

            Transforms = transforms.Compose([
                transforms.ToTensor(),
            ])
        else:
            print('Apply Val-stage Transform!')

            Transforms = transforms.Compose([
                transforms.ToTensor(),
            ])

        
        if self.dataset_name == 'mimic':
            
            if train_test == 'train':
                misc_args = {'train_test': train_test,
                   'text_csv': self.train_csv,
                   'record_csv': self.train_record_csv}
            else:
                misc_args = {'train_test': train_test,
                   'text_csv': self.val_csv,
                   'record_csv': self.val_record_csv}
            
        
            dataset = Ori_MIMIC_E_T_Dataset(ecg_data=self.ecg_path,
                                       transform=Transforms,
                                       **misc_args)
            print(f'{train_test} dataset length: ', len(dataset))
        
        return dataset


# these two datasets will read the ecg from preprocessed npy file
# we suggest to use these two datasets for accelerating the IO speed

this_project_root = Path(__file__).parent.parent

datasets_root = this_project_root.parent / 'datasets'


class MIMIC_E_T_Dataset(Dataset):
    def __init__(self, ecg_meta_path, transform=None, **args):
        self.ecg_meta_path = ecg_meta_path
        self.mode = args['train_test']
        if self.mode == 'train':
            self.ecg_data = os.path.join(ecg_meta_path, f"{args.get('train_name', 'train')}.npy")
            self.ecg_data = np.load(self.ecg_data, 'r')
            
        else:
            self.ecg_data = os.path.join(ecg_meta_path, 'val.npy')
            self.ecg_data = np.load(self.ecg_data, 'r')

        text_csv = args['text_csv']
        self.label_cols = list(text_csv.columns[6:]) if isinstance(text_csv, pd.DataFrame) else []
        exclude = args.get('exclude_labels', [])
        missing = [c for c in exclude if c not in self.label_cols]
        assert not missing, f'unknown label columns: {missing}'
        self.label_cols = [c for c in self.label_cols if c not in exclude]

        # Keep reports/labels as flat numpy buffers instead of indexing the DataFrame in
        # __getitem__: touching pandas objects in DataLoader workers triggers refcount
        # copy-on-write, so every worker ends up with its own copy of the ~2 GB table
        # (high RAM use). Returned samples are unchanged.
        encoded = [str(r).encode('utf-8') for r in text_csv['total_report'].tolist()]
        self.report_offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
        self.report_offsets[1:] = np.cumsum([len(b) for b in encoded])
        self.report_buf = np.frombuffer(b''.join(encoded), dtype=np.uint8)
        if len(self.label_cols) > 0:
            self.labels = text_csv[self.label_cols].to_numpy(dtype=np.uint8)
        else:
            self.labels = None
        self.n = text_csv.shape[0]

        self.transform = transform

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        return self._make_sample(idx, self.ecg_data[idx])

    def __getitems__(self, indices):
        """Batched fetch used by the DataLoader: rows with consecutive indices (e.g. the
        blocks of BlockShuffleSampler) are read with one contiguous slice each."""
        indices = [int(i) for i in indices]
        samples, start = [], 0
        for k in range(1, len(indices) + 1):
            if k == len(indices) or indices[k] != indices[k - 1] + 1:
                lo, hi = indices[start], indices[k - 1] + 1
                rows = np.asarray(self.ecg_data[lo:hi])
                samples.extend(self._make_sample(i, rows[i - lo]) for i in range(lo, hi))
                start = k
        return samples

    def _make_sample(self, idx, ecg_raw):
        # we have to divide 1000 to get the real value
        # cast to float32 here (the trainer casts to float32 anyway): halves the
        # shared-memory footprint of prefetched batches (1024x12x5000 f64 = 491 MB)
        ecg = (ecg_raw/1000).astype(np.float32)
        # ecg = (ecg - np.min(ecg))/(np.max(ecg) - np.min(ecg) + 1e-8)


        # get raw text
        start, end = self.report_offsets[idx], self.report_offsets[idx + 1]
        report = self.report_buf[start:end].tobytes().decode('utf-8')

        if self.labels is not None:
            labels = self.labels[idx].astype(np.float32)
        else:
            labels = np.array([], dtype=np.float32)

        sample = {'ecg': ecg, 'report': report, 'labels': labels}

        if self.transform:
            if self.mode == 'train':
                sample['ecg'] = self.transform(sample['ecg'])
                sample['ecg'] = torch.squeeze(sample['ecg'], dim=0)
            else:
                sample['ecg'] = self.transform(sample['ecg'])
                sample['ecg'] = torch.squeeze(sample['ecg'], dim=0)
        return sample


class BlockShuffleSampler(Sampler):
    """Shuffles contiguous blocks of block_size records instead of single records.

    Meant for train_shuf.npy (rewritten once in random order by
    pretrain/shuffle_train_offline.py), so each block is already a random set of records
    and reading a block is one contiguous disk read. Every epoch the block order is
    reshuffled (seed + epoch); a batch of B = k * block_size records is k random blocks.
    The incomplete last block is always placed last (dropped with drop_last=True).
    block_size=1 is plain per-record shuffling. Blocks are split across DDP ranks.
    """
    def __init__(self, n, block_size=128, seed=0, num_replicas=None, rank=None):
        self.n, self.block_size, self.seed, self.epoch = n, block_size, seed, 0
        dist_on = torch.distributed.is_available() and torch.distributed.is_initialized()
        self.num_replicas = num_replicas if num_replicas is not None else (
            torch.distributed.get_world_size() if dist_on else 1)
        self.rank = rank if rank is not None else (torch.distributed.get_rank() if dist_on else 0)
        self.n_full = n // block_size
        self.blocks_per_rank = self.n_full // self.num_replicas

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.n_full, generator=g)
        order = order[self.rank:self.blocks_per_rank * self.num_replicas:self.num_replicas]
        for b in order.tolist():
            yield from range(b * self.block_size, (b + 1) * self.block_size)
        if self.num_replicas == 1:  # tail records of the incomplete last block
            yield from range(self.n_full * self.block_size, self.n)

    def __len__(self):
        tail = self.n - self.n_full * self.block_size if self.num_replicas == 1 else 0
        return self.blocks_per_rank * self.block_size + tail


class MIMIC_Dataset:

    def __init__(self, data_path, dataset_name='mimic', train_name='train', exclude_labels=()):
        self.data_path = data_path
        self.exclude_labels = list(exclude_labels)
        self.dataset_name = dataset_name
        self.train_name = train_name  # 'train_shuf' = offline-shuffled copy (block reading)

        print(f'Load {dataset_name} dataset!')
        self.train_csv = pd.read_csv(os.path.join(self.data_path, f'{train_name}.csv'), low_memory=False)
        self.val_csv = pd.read_csv(os.path.join(self.data_path, 'val.csv'), low_memory=False)

        print(f'train size: {self.train_csv.shape[0]}')
        print(f'val size: {self.val_csv.shape[0]}')
        print(f'total size: {self.train_csv.shape[0] + self.val_csv.shape[0]}')
        
    def get_dataset(self, train_test, T=None):

        if train_test == 'train':
            print('Apply Train-stage Transform!')

            Transforms = transforms.Compose([
                transforms.ToTensor(),
            ])
        else:
            print('Apply Val-stage Transform!')

            Transforms = transforms.Compose([
                transforms.ToTensor(),
            ])
        
            
        if self.dataset_name == 'mimic':
            
            if train_test == 'train':
                misc_args = {'train_test': train_test,
                   'text_csv': self.train_csv,
                   }
            else:
                misc_args = {'train_test': train_test,
                   'text_csv': self.val_csv,
                   }
            
        
            dataset = MIMIC_E_T_Dataset(ecg_meta_path=self.data_path,
                                       transform=Transforms,
                                       train_name=self.train_name,
                                       exclude_labels=self.exclude_labels,
                                       **misc_args)
            print(f'{train_test} dataset length: ', len(dataset))
        
        return dataset

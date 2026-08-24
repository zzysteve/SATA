from os.path import join as pjoin
import torch
from torch.utils import data
import numpy as np
from tqdm import tqdm
from torch.utils.data._utils.collate import default_collate
import random
import codecs as cs


def collate_fn(batch):
    batch.sort(key=lambda x: x[3], reverse=True)
    return default_collate(batch)


def collate_fn_with_name(batch):
    """
    Collate samples from Text2MotionDatasetEvalWName.

    Prediction filenames are kept as strings instead of being passed to the
    default tensor collation logic.

    Each input sample is a tuple containing:
        (word_embeddings, pos_one_hots, caption, sent_len, motion, m_length,
         token, original_name, prediction_name)
    """
    # Sort by sentence length in descending order.
    batch.sort(key=lambda x: x[3], reverse=True)

    # Separate the sample fields.
    word_embeddings = [item[0] for item in batch]
    pos_one_hots = [item[1] for item in batch]
    captions = [item[2] for item in batch]
    sent_lens = [item[3] for item in batch]
    motions = [item[4] for item in batch]
    m_lengths = [item[5] for item in batch]
    tokens = [item[6] for item in batch]
    original_names = [item[7] for item in batch]
    prediction_names = [item[8] for item in batch]

    # Convert numeric fields to tensors.
    word_embeddings = torch.tensor(np.stack(word_embeddings, axis=0), dtype=torch.float32)
    pos_one_hots = torch.tensor(np.stack(pos_one_hots, axis=0), dtype=torch.float32)
    sent_lens = torch.tensor(sent_lens, dtype=torch.long)
    motions = torch.tensor(np.stack(motions, axis=0), dtype=torch.float32)
    m_lengths = torch.tensor(m_lengths, dtype=torch.long)

    return (
        word_embeddings,
        pos_one_hots,
        captions,
        sent_lens,
        motions,
        m_lengths,
        tokens,
        original_names,
        prediction_names,
    )

class MotionDataset(data.Dataset):
    def __init__(self, opt, mean, std, split_file):
        self.opt = opt
        joints_num = opt.joints_num

        self.data = []
        self.lengths = []
        id_list = []
        with open(split_file, 'r') as f:
            for line in f.readlines():
                id_list.append(line.strip())

        for name in tqdm(id_list):
            try:
                motion = np.load(pjoin(opt.motion_dir, name + '.npy'))
                if motion.shape[0] < opt.window_size:
                    continue
                self.lengths.append(motion.shape[0] - opt.window_size)
                self.data.append(motion)
            except Exception as e:
                # Some motion may not exist in KIT dataset
                print(e)
                pass

        self.cumsum = np.cumsum([0] + self.lengths)

        if opt.is_train:
            # root_rot_velocity (B, seq_len, 1)
            std[0:1] = std[0:1] / opt.feat_bias
            # root_linear_velocity (B, seq_len, 2)
            std[1:3] = std[1:3] / opt.feat_bias
            # root_y (B, seq_len, 1)
            std[3:4] = std[3:4] / opt.feat_bias
            # ric_data (B, seq_len, (joint_num - 1)*3)
            std[4: 4 + (joints_num - 1) * 3] = std[4: 4 + (joints_num - 1) * 3] / 1.0
            # rot_data (B, seq_len, (joint_num - 1)*6)
            std[4 + (joints_num - 1) * 3: 4 + (joints_num - 1) * 9] = std[4 + (joints_num - 1) * 3: 4 + (
                    joints_num - 1) * 9] / 1.0
            # local_velocity (B, seq_len, joint_num*3)
            std[4 + (joints_num - 1) * 9: 4 + (joints_num - 1) * 9 + joints_num * 3] = std[
                                                                                       4 + (joints_num - 1) * 9: 4 + (
                                                                                               joints_num - 1) * 9 + joints_num * 3] / 1.0
            # foot contact (B, seq_len, 4)
            std[4 + (joints_num - 1) * 9 + joints_num * 3:] = std[
                                                              4 + (
                                                                          joints_num - 1) * 9 + joints_num * 3:] / opt.feat_bias

            assert 4 + (joints_num - 1) * 9 + joints_num * 3 + 4 == mean.shape[-1]
            np.save(pjoin(opt.meta_dir, 'mean.npy'), mean)
            np.save(pjoin(opt.meta_dir, 'std.npy'), std)

        self.mean = mean
        self.std = std
        print("Total number of motions {}, snippets {}".format(len(self.data), self.cumsum[-1]))

    def inv_transform(self, data):
        return data * self.std + self.mean

    def __len__(self):
        return self.cumsum[-1]

    def __getitem__(self, item):
        if item != 0:
            motion_id = np.searchsorted(self.cumsum, item) - 1
            idx = item - self.cumsum[motion_id] - 1
        else:
            motion_id = 0
            idx = 0
        motion = self.data[motion_id][idx:idx + self.opt.window_size]
        "Z Normalization"
        motion = (motion - self.mean) / self.std

        return motion


class Text2MotionDatasetEval(data.Dataset):
    def __init__(self, opt, mean, std, split_file, w_vectorizer):
        self.opt = opt
        self.w_vectorizer = w_vectorizer
        self.max_length = 20
        self.pointer = 0
        self.max_motion_length = opt.max_motion_length
        min_motion_len = 40 if self.opt.dataset_name =='t2m' else 24

        data_dict = {}
        id_list = []
        with cs.open(split_file, 'r') as f:
            for line in f.readlines():
                id_list.append(line.strip())
        # id_list = id_list[:250]

        new_name_list = []
        length_list = []
        for name in tqdm(id_list):
            try:
                motion = np.load(pjoin(opt.motion_dir, name + '.npy'))
                if (len(motion)) < min_motion_len or (len(motion) >= 200):
                    continue
                text_data = []
                flag = False
                with cs.open(pjoin(opt.text_dir, name + '.txt')) as f:
                    for line in f.readlines():
                        text_dict = {}
                        line_split = line.strip().split('#')
                        caption = line_split[0]
                        tokens = line_split[1].split(' ')
                        f_tag = float(line_split[2])
                        to_tag = float(line_split[3])
                        f_tag = 0.0 if np.isnan(f_tag) else f_tag
                        to_tag = 0.0 if np.isnan(to_tag) else to_tag

                        text_dict['caption'] = caption
                        text_dict['tokens'] = tokens
                        if f_tag == 0.0 and to_tag == 0.0:
                            flag = True
                            text_data.append(text_dict)
                        else:
                            try:
                                n_motion = motion[int(f_tag*20) : int(to_tag*20)]
                                if (len(n_motion)) < min_motion_len or (len(n_motion) >= 200):
                                    continue
                                new_name = random.choice('ABCDEFGHIJKLMNOPQRSTUVW') + '_' + name
                                while new_name in data_dict:
                                    new_name = random.choice('ABCDEFGHIJKLMNOPQRSTUVW') + '_' + name
                                data_dict[new_name] = {'motion': n_motion,
                                                       'length': len(n_motion),
                                                       'text':[text_dict]}
                                new_name_list.append(new_name)
                                length_list.append(len(n_motion))
                            except:
                                print(line_split)
                                print(line_split[2], line_split[3], f_tag, to_tag, name)
                                # break

                if flag:
                    data_dict[name] = {'motion': motion,
                                       'length': len(motion),
                                       'text': text_data}
                    new_name_list.append(name)
                    length_list.append(len(motion))
            except:
                pass

        name_list, length_list = zip(*sorted(zip(new_name_list, length_list), key=lambda x: x[1]))
        # Print loading info
        print(f"[Dataset] Loaded {len(data_dict)} samples")
        self.mean = mean
        self.std = std
        self.length_arr = np.array(length_list)
        self.data_dict = data_dict
        self.name_list = name_list
        self.reset_max_len(self.max_length)

    def reset_max_len(self, length):
        assert length <= self.max_motion_length
        self.pointer = np.searchsorted(self.length_arr, length)
        print("Pointer Pointing at %d"%self.pointer)
        self.max_length = length

    def inv_transform(self, data):
        return data * self.std + self.mean

    def __len__(self):
        return len(self.data_dict) - self.pointer

    def __getitem__(self, item):
        idx = self.pointer + item
        data = self.data_dict[self.name_list[idx]]
        motion, m_length, text_list = data['motion'], data['length'], data['text']
        # Randomly select a caption
        text_data = random.choice(text_list)
        caption, tokens = text_data['caption'], text_data['tokens']

        if len(tokens) < self.opt.max_text_len:
            # pad with "unk"
            tokens = ['sos/OTHER'] + tokens + ['eos/OTHER']
            sent_len = len(tokens)
            tokens = tokens + ['unk/OTHER'] * (self.opt.max_text_len + 2 - sent_len)
        else:
            # crop
            tokens = tokens[:self.opt.max_text_len]
            tokens = ['sos/OTHER'] + tokens + ['eos/OTHER']
            sent_len = len(tokens)
        pos_one_hots = []
        word_embeddings = []
        for token in tokens:
            word_emb, pos_oh = self.w_vectorizer[token]
            pos_one_hots.append(pos_oh[None, :])
            word_embeddings.append(word_emb[None, :])
        pos_one_hots = np.concatenate(pos_one_hots, axis=0)
        word_embeddings = np.concatenate(word_embeddings, axis=0)

        if self.opt.unit_length < 10:
            coin2 = np.random.choice(['single', 'single', 'double'])
        else:
            coin2 = 'single'

        if coin2 == 'double':
            m_length = (m_length // self.opt.unit_length - 1) * self.opt.unit_length
        elif coin2 == 'single':
            m_length = (m_length // self.opt.unit_length) * self.opt.unit_length
        idx = random.randint(0, len(motion) - m_length)
        motion = motion[idx:idx+m_length]

        "Z Normalization"
        motion = (motion - self.mean) / self.std

        if m_length < self.max_motion_length:
            motion = np.concatenate([motion,
                                     np.zeros((self.max_motion_length - m_length, motion.shape[1]))
                                     ], axis=0)
        # print(word_embeddings.shape, motion.shape)
        # print(tokens)
        return word_embeddings, pos_one_hots, caption, sent_len, motion, m_length, '_'.join(tokens)

class Text2MotionDatasetEvalWName(data.Dataset):
    """HumanML3D evaluation records resolved to concrete prediction files.

    Full-motion captions resolve to ``<motion>.npz`` and segmented captions
    resolve to ``<motion>_<segment_index>.npz``, matching ``gen_enc.py``.  Each
    prediction must include the metadata that records its conditioning text.
    """

    def __init__(
        self,
        opt,
        mean,
        std,
        split_file,
        w_vectorizer,
        prediction_stems,
        prediction_metadata=None,
        require_complete=True,
        max_samples=None,
    ):
        self.opt = opt
        self.w_vectorizer = w_vectorizer
        self.max_motion_length = opt.max_motion_length
        self.mean = mean
        self.std = std
        self.prediction_stems = set(prediction_stems)
        self.prediction_metadata = prediction_metadata or {}
        self.records = []
        self.missing_records = []
        self.skipped_invalid_motions = []
        min_motion_len = 40 if opt.dataset_name == 't2m' else 24

        with cs.open(split_file, 'r') as split_handle:
            id_list = [line.strip() for line in split_handle if line.strip()]

        for name in tqdm(id_list, desc="Loading HumanML3D evaluation records"):
            motion_path = pjoin(opt.motion_dir, name + '.npy')
            text_path = pjoin(opt.text_dir, name + '.txt')
            try:
                motion = np.load(motion_path)
            except Exception as exc:
                raise RuntimeError(f"Failed to load GT motion {motion_path}") from exc

            if len(motion) < min_motion_len or len(motion) >= 200:
                self.skipped_invalid_motions.append(name)
                continue

            full_texts = []
            segment_specs = []
            line_number = 0
            try:
                with cs.open(text_path, 'r') as text_handle:
                    for line_number, line in enumerate(text_handle, start=1):
                        line_split = line.strip().split('#')
                        if len(line_split) < 4:
                            raise ValueError(
                                f"expected four #-separated fields, got {len(line_split)}"
                            )
                        caption = line_split[0]
                        tokens = [token for token in line_split[1].split(' ') if token]
                        f_tag = float(line_split[2])
                        to_tag = float(line_split[3])
                        f_tag = 0.0 if np.isnan(f_tag) else f_tag
                        to_tag = 0.0 if np.isnan(to_tag) else to_tag
                        text_data = {'caption': caption, 'tokens': tokens}
                        if f_tag == 0.0 and to_tag == 0.0:
                            full_texts.append(text_data)
                        else:
                            # gen_enc.py enumerates every non-full caption before
                            # discarding invalid-duration segments.  Preserve that
                            # index so the prediction filename is unambiguous.
                            segment_index = len(segment_specs)
                            segment_specs.append(
                                (segment_index, int(f_tag * 20), int(to_tag * 20), text_data)
                            )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to parse caption file {text_path} at line {line_number}"
                ) from exc

            if full_texts:
                self._add_record(
                    logical_name=name,
                    original_name=name,
                    motion=motion,
                    text_data=full_texts[0],
                    segment_prediction_name=None,
                    min_motion_len=min_motion_len,
                )

            for segment_index, f_idx, to_idx, text_data in segment_specs:
                segment_motion = motion[f_idx:to_idx]
                if len(segment_motion) < min_motion_len or len(segment_motion) >= 200:
                    continue
                prediction_name = f"{name}_{segment_index}"
                metadata = self.prediction_metadata.get(prediction_name)
                if metadata is not None:
                    if metadata.get('is_segment') is not True:
                        raise ValueError(
                            f"Metadata for {prediction_name} does not identify a segment"
                        )
                    metadata_source = metadata.get('src_filename')
                    if metadata_source is not None and metadata_source != prediction_name:
                        raise ValueError(
                            f"Metadata source mismatch for {prediction_name}: {metadata_source}"
                        )
                    segment_info = metadata.get('segment_info', {})
                    meta_start = segment_info.get('start_frame')
                    meta_end = segment_info.get('end_frame')
                    if meta_start is None or meta_end is None:
                        raise ValueError(
                            f"Metadata for {prediction_name} has no complete frame interval"
                        )
                    f_idx, to_idx = int(meta_start), int(meta_end)
                    if not 0 <= f_idx < to_idx <= len(motion):
                        raise ValueError(
                            f"Metadata interval for {prediction_name} is outside GT bounds: "
                            f"[{f_idx}, {to_idx}) vs {len(motion)} frames"
                        )
                    segment_motion = motion[f_idx:to_idx]
                    if len(segment_motion) < min_motion_len or len(segment_motion) >= 200:
                        raise ValueError(
                            f"Metadata interval for {prediction_name} has invalid "
                            f"HumanML3D length {len(segment_motion)}"
                        )
                    text_data = self._metadata_text(metadata)
                self._add_record(
                    logical_name=prediction_name,
                    original_name=name,
                    motion=segment_motion,
                    text_data=text_data,
                    segment_prediction_name=prediction_name,
                    min_motion_len=min_motion_len,
                )

        if require_complete and self.missing_records:
            preview = ', '.join(self.missing_records[:10])
            raise FileNotFoundError(
                f"Missing predictions for {len(self.missing_records)} evaluation records: "
                f"{preview}{' ...' if len(self.missing_records) > 10 else ''}"
            )

        self.total_logical_records = len(self.records) + len(self.missing_records)
        self.matched_records_before_limit = len(self.records)
        if max_samples is not None:
            self.records = self.records[:max_samples]
        if not self.records:
            raise ValueError("No HumanML3D evaluation records match the selected predictions")

        used_predictions = {record['prediction_name'] for record in self.records}
        self.unused_prediction_stems = sorted(self.prediction_stems - used_predictions)
        print(
            f"[Dataset] Loaded {len(self.records)} evaluation records; "
            f"missing={len(self.missing_records)}, "
            f"unused predictions={len(self.unused_prediction_stems)}"
        )

    @staticmethod
    def _metadata_text(metadata):
        text_data = metadata.get('text')
        if not isinstance(text_data, dict):
            raise ValueError("Prediction metadata has no text conditioning record")
        caption = text_data.get('caption')
        tokens = text_data.get('tokens')
        if not isinstance(caption, str) or not caption:
            raise ValueError("Prediction metadata has no valid caption")
        if isinstance(tokens, str):
            tokens = [token for token in tokens.split(' ') if token]
        if not isinstance(tokens, list) or not tokens:
            raise ValueError("Prediction metadata has no valid token sequence")
        return {'caption': caption, 'tokens': tokens}

    def _add_record(
        self,
        logical_name,
        original_name,
        motion,
        text_data,
        segment_prediction_name,
        min_motion_len,
    ):
        prediction_name = segment_prediction_name or original_name
        if prediction_name not in self.prediction_stems:
            self.missing_records.append(logical_name)
            return

        metadata = self.prediction_metadata.get(prediction_name)
        if metadata is None:
            raise FileNotFoundError(f"Prediction metadata is missing for {prediction_name}")
        if segment_prediction_name is None:
            if metadata.get('is_segment', False):
                raise ValueError(f"Full-motion metadata for {prediction_name} is marked as a segment")
            metadata_source = metadata.get('src_filename')
            if metadata_source is not None and metadata_source != prediction_name:
                raise ValueError(
                    f"Metadata source mismatch for {prediction_name}: {metadata_source}"
                )
        text_data = self._metadata_text(metadata)

        if len(motion) < min_motion_len or len(motion) >= 200:
            return
        self.records.append(
            {
                'logical_name': logical_name,
                'motion': motion,
                'length': len(motion),
                'text': text_data,
                'original_name': original_name,
                'prediction_name': prediction_name,
            }
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, item):
        record = self.records[item]
        motion = record['motion']
        # A fixed leading crop is independent of DataLoader worker scheduling.
        m_length = (len(motion) // self.opt.unit_length) * self.opt.unit_length
        motion = motion[:m_length]
        caption = record['text']['caption']
        tokens = list(record['text']['tokens'])

        if len(tokens) < self.opt.max_text_len:
            tokens = ['sos/OTHER'] + tokens + ['eos/OTHER']
            sent_len = len(tokens)
            tokens += ['unk/OTHER'] * (self.opt.max_text_len + 2 - sent_len)
        else:
            tokens = ['sos/OTHER'] + tokens[:self.opt.max_text_len] + ['eos/OTHER']
            sent_len = len(tokens)

        pos_one_hots = []
        word_embeddings = []
        for token in tokens:
            word_emb, pos_oh = self.w_vectorizer[token]
            pos_one_hots.append(pos_oh[None, :])
            word_embeddings.append(word_emb[None, :])
        pos_one_hots = np.concatenate(pos_one_hots, axis=0)
        word_embeddings = np.concatenate(word_embeddings, axis=0)

        motion = (motion - self.mean) / self.std
        if m_length < self.max_motion_length:
            motion = np.concatenate(
                [motion, np.zeros((self.max_motion_length - m_length, motion.shape[1]))],
                axis=0,
            )

        return (
            word_embeddings,
            pos_one_hots,
            caption,
            sent_len,
            motion,
            m_length,
            '_'.join(tokens),
            record['original_name'],
            record['prediction_name'],
        )


class Text2MotionDataset(data.Dataset):
    def __init__(self, opt, mean, std, split_file):
        self.opt = opt
        self.max_length = 20
        self.pointer = 0
        self.max_motion_length = opt.max_motion_length
        min_motion_len = 40 if self.opt.dataset_name =='t2m' else 24

        data_dict = {}
        id_list = []
        with cs.open(split_file, 'r') as f:
            for line in f.readlines():
                id_list.append(line.strip())
        # id_list = id_list[:250]

        new_name_list = []
        length_list = []
        for name in tqdm(id_list):
            try:
                motion = np.load(pjoin(opt.motion_dir, name + '.npy'))
                if (len(motion)) < min_motion_len or (len(motion) >= 200):
                    continue
                text_data = []
                flag = False
                with cs.open(pjoin(opt.text_dir, name + '.txt')) as f:
                    for line in f.readlines():
                        text_dict = {}
                        line_split = line.strip().split('#')
                        # print(line)
                        caption = line_split[0]
                        tokens = line_split[1].split(' ')
                        f_tag = float(line_split[2])
                        to_tag = float(line_split[3])
                        f_tag = 0.0 if np.isnan(f_tag) else f_tag
                        to_tag = 0.0 if np.isnan(to_tag) else to_tag

                        text_dict['caption'] = caption
                        text_dict['tokens'] = tokens
                        if f_tag == 0.0 and to_tag == 0.0:
                            flag = True
                            text_data.append(text_dict)
                        else:
                            try:
                                n_motion = motion[int(f_tag*20) : int(to_tag*20)]
                                if (len(n_motion)) < min_motion_len or (len(n_motion) >= 200):
                                    continue
                                new_name = random.choice('ABCDEFGHIJKLMNOPQRSTUVW') + '_' + name
                                while new_name in data_dict:
                                    new_name = random.choice('ABCDEFGHIJKLMNOPQRSTUVW') + '_' + name
                                data_dict[new_name] = {'motion': n_motion,
                                                       'length': len(n_motion),
                                                       'text':[text_dict]}
                                new_name_list.append(new_name)
                                length_list.append(len(n_motion))
                            except:
                                print(line_split)
                                print(line_split[2], line_split[3], f_tag, to_tag, name)
                                # break

                if flag:
                    data_dict[name] = {'motion': motion,
                                       'length': len(motion),
                                       'text': text_data}
                    new_name_list.append(name)
                    length_list.append(len(motion))
            except Exception as e:
                # print(e)
                pass

        # name_list, length_list = zip(*sorted(zip(new_name_list, length_list), key=lambda x: x[1]))
        name_list, length_list = new_name_list, length_list

        self.mean = mean
        self.std = std
        self.length_arr = np.array(length_list)
        self.data_dict = data_dict
        self.name_list = name_list

    def inv_transform(self, data):
        return data * self.std + self.mean

    def __len__(self):
        return len(self.data_dict) - self.pointer

    def __getitem__(self, item):
        idx = self.pointer + item
        data = self.data_dict[self.name_list[idx]]
        motion, m_length, text_list = data['motion'], data['length'], data['text']
        # Randomly select a caption
        text_data = random.choice(text_list)
        caption, tokens = text_data['caption'], text_data['tokens']

        if self.opt.unit_length < 10:
            coin2 = np.random.choice(['single', 'single', 'double'])
        else:
            coin2 = 'single'

        if coin2 == 'double':
            m_length = (m_length // self.opt.unit_length - 1) * self.opt.unit_length
        elif coin2 == 'single':
            m_length = (m_length // self.opt.unit_length) * self.opt.unit_length
        idx = random.randint(0, len(motion) - m_length)
        motion = motion[idx:idx+m_length]

        "Z Normalization"
        motion = (motion - self.mean) / self.std

        if m_length < self.max_motion_length:
            motion = np.concatenate([motion,
                                     np.zeros((self.max_motion_length - m_length, motion.shape[1]))
                                     ], axis=0)
        # print(word_embeddings.shape, motion.shape)
        # print(tokens)
        return caption, motion, m_length

    def reset_min_len(self, length):
        assert length <= self.max_motion_length
        self.pointer = np.searchsorted(self.length_arr, length)
        print("Pointer Pointing at %d" % self.pointer)

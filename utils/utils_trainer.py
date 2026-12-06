import os
import functools
import torch
import torch.utils.checkpoint
from torch.utils.data.dataloader import DataLoader
from torch.cuda.amp import autocast as autocast
from torch.cuda.amp import GradScaler as GradScaler
from torch.utils.data.distributed import DistributedSampler
from torch import distributed as torch_dist
import torch.distributed as dist
import pytz
from datetime import datetime
from tqdm import tqdm
import numpy as np
import yaml as yaml

from utils_dataset import BlockShuffleSampler
from utils_loss import clip_loss, clip_loss_jaccard, gloria_local_loss
from zeroshot_val import zeroshot_eval
from scheduler import CosineAnnealingWarmupRestarts
import swanlab

class Trainer:
    def __init__(self, model,
                 optimizer, device, model_name, **args):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.model_name = model_name
        self.train_batch_size = args['batch_size']
        self.max_epochs = args['max_epochs']
        self.num_workers = args['num_workers']
        self.val_batch_size = args['val_batch_size']
        self.local_loss_weight = args.get('local_loss_weight', 1.0)
        self.local_temp1 = args.get('local_temp1', 4.0)
        self.local_temp2 = args.get('local_temp2', 5.0)
        self.local_temp3 = args.get('local_temp3', 10.0)
        self.local_max_token_len = args.get('local_max_token_len', 256)
        self.use_jaccard_mask = args.get('use_jaccard_mask', False)
        self.jaccard_t = args.get('jaccard_t', 0.2)
        self.soft_neg_scale = args.get('soft_neg_scale', 0.5)
        self.jaccard_pos_agg = args.get('jaccard_pos_agg', 'in')
        self.jaccard_pos_weighting = args.get('jaccard_pos_weighting', 'uniform')
        self.use_uma_loss = args.get('use_uma_loss', True)
        self.use_local_loss = args.get('use_local_loss', True)
        # False = "w/o CMA" ablation: L_CMA is still computed and logged but left out of the total
        self.use_cma_loss = args.get('use_cma_loss', True)
        # text side of L_local: 'word' = report tokens (paper), 'sentence' = report sentences
        self.local_text_granularity = args.get('local_text_granularity', 'word')
        assert self.local_text_granularity in ('word', 'sentence'), self.local_text_granularity
        # Checkpoint selection / early stopping:
        #   'mimic_recall' — MIMIC val report-retrieval recall (no downstream data)
        #   'zeroshot_auc' — avg zero-shot AUROC on downstream val sets (MERL/MELP/SuPreME rule)
        self.selection_metric = args.get('selection_metric', 'zeroshot_auc')
        assert self.selection_metric in ('mimic_recall', 'zeroshot_auc'), self.selection_metric
        self.patience = args.get('patience', 5)
        # False (default): the scheduler drives every param group to the lr of group 0,
        # so optimizer.params.lr_text has no effect. True: each group keeps its own peak lr.
        self.per_group_lr = args.get('per_group_lr', False)
        # L_local is computed within groups of local_group_size samples of the per-GPU
        # batch and averaged (its memory grows quadratically with the group size).
        # None = the whole per-GPU batch is one group.
        self.local_group_size = args.get('local_group_size', None)
        # recompute each L_local group in backward instead of storing its G^2 attention maps
        self.local_loss_checkpoint = args.get('local_loss_checkpoint', False)
        # Training sampler: None = DistributedSampler (per-record shuffle); an int =
        # BlockShuffleSampler over contiguous blocks of that many records (use with the
        # offline-shuffled train_shuf.* files; see utils_dataset.BlockShuffleSampler)
        self.block_size = args.get('block_size', None)
        # debugging / smoke tests only: stop each training epoch after this many steps
        self.max_steps_per_epoch = args.get('max_steps_per_epoch', None)
        # data-order seed of BlockShuffleSampler: seed - 42 (0 for the default seed 42)
        self.sampler_seed = args.get('seed', 42) - 42
        # stop after this epoch (selection window 0..stop_after_epoch); the LR schedule still spans max_epochs
        self.stop_after_epoch = args.get('stop_after_epoch', None)

    def _local_loss(self, output_dict, use_checkpoint):
        """L_local averaged over groups of local_group_size samples of the (per-GPU) batch."""
        ecg_tok = output_dict['ecg_token_emb']
        txt_tok = output_dict['text_token_emb']
        txt_mask = output_dict['text_token_mask']
        fn = functools.partial(gloria_local_loss, temp1=self.local_temp1,
                               temp2=self.local_temp2, temp3=self.local_temp3)
        g = self.local_group_size or ecg_tok.shape[0]
        losses = []
        for e, t, m in zip(ecg_tok.split(g), txt_tok.split(g), txt_mask.split(g)):
            if use_checkpoint:
                losses.append(torch.utils.checkpoint.checkpoint(fn, e, t, m, use_reentrant=False))
            else:
                losses.append(fn(e, t, m))
        return torch.stack(losses).mean()

    @staticmethod
    def _retrieval_recall(ecg_emb, text_emb, text_ids, ks=(1, 5, 10)):
        """ECG<->report retrieval Recall@k on the full val set.

        A hit is any retrieved item whose report text is identical to the
        query's (many MIMIC reports are duplicate strings, e.g. "Sinus rhythm.
        Normal ECG"), so duplicates are not counted as misses.
        """
        ecg_emb = torch.nn.functional.normalize(ecg_emb.float(), dim=-1)
        text_emb = torch.nn.functional.normalize(text_emb.float(), dim=-1)
        sim = ecg_emb @ text_emb.T                     # [N_ecg, N_text]
        same = text_ids[:, None] == text_ids[None, :]  # identical report text
        max_k = max(ks)
        out = {}
        for name, s in (('e2t', sim), ('t2e', sim.T)):
            topk = s.topk(max_k, dim=1).indices        # [N, max_k]
            hit = same.gather(1, topk)                 # same is symmetric
            for k in ks:
                out[f'{name}_R@{k}'] = hit[:, :k].any(dim=1).float().mean().item()
        out['recall_mean'] = float(np.mean([v for v in out.values()]))
        return out

    @staticmethod
    def _split_sentences(reports):
        sentence_lists = []
        for text in reports:
            if not isinstance(text, str):
                text = str(text)
            sentences = []
            for seg in text.split('.'):
                seg = seg.strip()
                if not seg:
                    continue
                sentences.append(seg)
            if len(sentences) == 0:
                fallback = text.strip()
                if fallback:
                    sentences = [fallback]
                else:
                    sentences = [" "]
            sentence_lists.append(sentences)
        max_sent = max(len(sents) for sents in sentence_lists)
        sent_mask = torch.zeros(len(sentence_lists), max_sent, dtype=torch.bool)
        flat_sentences = []
        for i, sents in enumerate(sentence_lists):
            sent_mask[i, :len(sents)] = True
            flat_sentences.extend(sents)
        return flat_sentences, sent_mask, sentence_lists

    def _sentence_emb_from_tokenize(self, reports):
        flat_sentences, sent_mask, sentence_lists = self._split_sentences(reports)
        sent_tokenize_output = self.model.module._tokenize(flat_sentences)
        sent_input_ids = sent_tokenize_output.input_ids.to(self.device).contiguous()
        sent_attention_mask = sent_tokenize_output.attention_mask.to(self.device).contiguous()
        sent_emb = self.model.module.get_text_emb(sent_input_ids, sent_attention_mask)
        sent_emb = self.model.module.proj_t(sent_emb)
        sent_emb = torch.nn.functional.normalize(sent_emb, dim=-1)
        max_sent = sent_mask.shape[1]
        sent_emb_3d = torch.zeros(
            len(sentence_lists),
            max_sent,
            sent_emb.shape[-1],
            device=sent_emb.device,
            dtype=sent_emb.dtype,
        )
        idx = 0
        for i, sents in enumerate(sentence_lists):
            cnt = len(sents)
            sent_emb_3d[i, :cnt] = sent_emb[idx:idx + cnt]
            idx += cnt
        return sent_emb_3d, sent_mask.to(device=self.device)


    # traing process
    def fit(self, train_dataset, val_dataset, args_zeroshot_eval):
        if self.block_size is None:
            train_sampler = DistributedSampler(train_dataset)
        else:
            assert self.train_batch_size % self.block_size == 0
            train_sampler = BlockShuffleSampler(len(train_dataset), self.block_size, seed=self.sampler_seed)
        train_loader = DataLoader(train_dataset, batch_size=self.train_batch_size,
                                  num_workers=self.num_workers, persistent_workers=True,
                                  drop_last=True, shuffle=False, pin_memory=True,
                                  sampler=train_sampler)
        
        val_loader = DataLoader(val_dataset, batch_size=self.val_batch_size,
                                num_workers=self.num_workers, persistent_workers=True,
                                drop_last=True, shuffle=False, pin_memory=True,
                                sampler=DistributedSampler(val_dataset))
                                
        #UTC+8 time
        shanghai_tz = pytz.timezone('Asia/Shanghai')
        current_time = datetime.now(shanghai_tz).strftime("%Y%m%d_%H%M%S")
        # Allow env override for sweep runs (folder named by param config)
        model_checkpoints_folder = os.environ.get(
            "SWEEP_CKPT_FOLDER",
            os.path.join(f'../checkpoints/{current_time}')
        )
        if self.device == 0:
            if not os.path.exists(model_checkpoints_folder):
                print('create directory "{}" for save checkpoint!'.format(
                    model_checkpoints_folder))
                print('---------------------------')
                os.makedirs(model_checkpoints_folder)
            else:
                print('directory "{}" existing for save checkpoint!'.format(
                    model_checkpoints_folder))

        print('#########################################')
        print('Start training')
        print('#########################################')


        # scheduler
        # scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        #     self.optimizer,
        #     T_0=5000,
        #     T_mult=1,
        #     eta_min=1e-8,
        # )
        steps_per_epoch = len(train_loader)
        lr_scale = ([g['lr'] / self.optimizer.param_groups[0]['lr'] for g in self.optimizer.param_groups]
                    if self.per_group_lr else None)
        scheduler = CosineAnnealingWarmupRestarts(
            self.optimizer,
            first_cycle_steps=steps_per_epoch*self.max_epochs,            
            max_lr=self.optimizer.param_groups[0]["lr"], 
            min_lr=1e-6,
            warmup_steps=int(0.1*self.max_epochs* steps_per_epoch),      
            gamma=1,                                   
            lr_scale=lr_scale,
        )

        skip_scheduler = False
        scaler = GradScaler()


        # best value per selection rule; a checkpoint is kept for each rule plus the last epoch
        best = {'mimic_recall': -1.0, 'zeroshot_auc': -1.0}
        ckpt_tag = {'mimic_recall': 'bestMimicVal', 'zeroshot_auc': 'bestZeroShotAll'}
        no_improve_count = 0
        is_main = (self.device == 0)
        for epoch_counter in tqdm(range(self.max_epochs), disable=not is_main):
            train_sampler = getattr(train_loader, "sampler", None)
            if hasattr(train_sampler, "set_epoch"):
                train_sampler.set_epoch(epoch_counter)

            val_sampler = getattr(val_loader, "sampler", None)
            if hasattr(val_sampler, "set_epoch"):
                val_sampler.set_epoch(epoch_counter)

            epoch_loss = 0
            epoch_acc1 = []
            epoch_acc5 = []
            self.model.train()
            for step_in_epoch, data in enumerate(tqdm(train_loader, disable=not is_main)):
                if self.max_steps_per_epoch is not None and step_in_epoch >= self.max_steps_per_epoch:
                    break
                self.model.train()
                # get raw text
                report = data['report']

                # get ecg
                ecg = data['ecg'].to(torch.float32).to(
                    self.device).contiguous()
                labels = data.get('labels', None)
                if self.use_jaccard_mask:
                    if labels is None:
                        raise KeyError('labels not found in dataset, but use_jaccard_mask is True.')
                    if not torch.is_tensor(labels):
                        labels = torch.tensor(labels)
                    labels = labels.to(torch.float32).to(self.device).contiguous()
                
                self.optimizer.zero_grad()

                with autocast():
                    report_tokenize_output = self.model.module._tokenize(report)

                    input_ids = report_tokenize_output.input_ids.to(
                        self.device).contiguous()
                    attention_mask = report_tokenize_output.attention_mask.to(
                        self.device).contiguous()

                    output_dict = self.model(
                        ecg,
                        input_ids,
                        attention_mask,
                        return_text_tokens=self.use_local_loss,
                        max_token_len=self.local_max_token_len,
                        text_granularity=self.local_text_granularity,
                    )
                    ecg_emb, proj_ecg_emb, proj_text_emb = output_dict['ecg_emb'],\
                                                            output_dict['proj_ecg_emb'],\
                                                            output_dict['proj_text_emb']


                    world_size = torch_dist.get_world_size()
                    with torch.no_grad():
                        agg_proj_img_emb = [torch.zeros_like(proj_ecg_emb[0]) for _ in range(world_size)]
                        agg_proj_text_emb = [torch.zeros_like(proj_text_emb[0]) for _ in range(world_size)]

                        dist.all_gather(agg_proj_img_emb, proj_ecg_emb[0])
                        dist.all_gather(agg_proj_text_emb, proj_text_emb[0])

                        if self.use_uma_loss:
                            agg_proj_ecg_emb1 = [torch.zeros_like(ecg_emb[0]) for _ in range(world_size)]
                            agg_proj_ecg_emb2 = [torch.zeros_like(ecg_emb[1]) for _ in range(world_size)]
                            dist.all_gather(agg_proj_ecg_emb1, ecg_emb[0])
                            dist.all_gather(agg_proj_ecg_emb2, ecg_emb[1])
                        if self.use_jaccard_mask:
                            agg_labels = [torch.zeros_like(labels) for _ in range(world_size)]
                            dist.all_gather(agg_labels, labels)
                        # get current rank
                        rank = torch_dist.get_rank()

                    agg_proj_img_emb[rank] = proj_ecg_emb[0]
                    agg_proj_text_emb[rank] = proj_text_emb[0]

                    if self.use_uma_loss:
                        agg_proj_ecg_emb1[rank] = ecg_emb[0]
                        agg_proj_ecg_emb2[rank] = ecg_emb[1]
                    if self.use_jaccard_mask:
                        agg_labels[rank] = labels

                    agg_proj_img_emb = torch.cat(agg_proj_img_emb, dim=0)
                    agg_proj_text_emb = torch.cat(agg_proj_text_emb, dim=0)

                    if self.use_uma_loss:
                        agg_proj_ecg_emb1 = torch.cat(agg_proj_ecg_emb1, dim=0)
                        agg_proj_ecg_emb2 = torch.cat(agg_proj_ecg_emb2, dim=0)
                    if self.use_jaccard_mask:
                        agg_labels = torch.cat(agg_labels, dim=0)

                    if self.use_jaccard_mask:
                        cma_loss, acc1, acc5 = clip_loss_jaccard(
                            agg_proj_img_emb,
                            agg_proj_text_emb,
                            agg_labels,
                            jaccard_t=self.jaccard_t,
                            soft_neg_scale=self.soft_neg_scale,
                            pos_agg=self.jaccard_pos_agg,
                            pos_weighting=self.jaccard_pos_weighting,
                            device=self.device,
                        )
                        if self.use_uma_loss:
                            uma_loss, _, _ = clip_loss_jaccard(
                                agg_proj_ecg_emb1,
                                agg_proj_ecg_emb2,
                                agg_labels,
                                jaccard_t=self.jaccard_t,
                                soft_neg_scale=self.soft_neg_scale,
                                pos_agg=self.jaccard_pos_agg,
                                pos_weighting=self.jaccard_pos_weighting,
                                device=self.device,
                            )
                        else:
                            uma_loss = torch.zeros(1, device=self.device).squeeze()
                    else:
                        cma_loss, acc1, acc5 = clip_loss(agg_proj_img_emb, agg_proj_text_emb, device=self.device)
                        if self.use_uma_loss:
                            uma_loss, _, _ = clip_loss(agg_proj_ecg_emb1, agg_proj_ecg_emb2, device=self.device)
                        else:
                            uma_loss = torch.zeros(1, device=self.device).squeeze()

                    if self.use_local_loss:
                        local_loss = self._local_loss(output_dict, self.local_loss_checkpoint)
                    else:
                        local_loss = torch.zeros(1, device=self.device).squeeze()

                    loss = (cma_loss if self.use_cma_loss else 0) + uma_loss + self.local_loss_weight * local_loss

                    if self.device == 0:
                        swanlab.log({
                            'train/train_step_uma_loss': uma_loss.item(),
                            'train/train_step_cma_loss': cma_loss.item(),
                            'train/train_step_local_loss': local_loss.item(),
                            'train/train_step_total_loss': loss.item(),
                            'train/train_step_acc1': acc1.item(),
                            'train/train_step_acc5': acc5.item()}
                            )
                        
                    # accumalate loss for logging
                    epoch_loss += loss.item()
                    epoch_acc1.append(acc1.item())
                    epoch_acc5.append(acc5.item())
                    if self.device == 0:
                        lr = self.optimizer.param_groups[0]['lr']
                        swanlab.log({
                            'train/lr': lr, 'train/lr_last_group': self.optimizer.param_groups[-1]['lr']
                            })

                # backward/step outside autocast (PyTorch AMP recipe); backward ops
                # still run in the dtypes chosen during the autocast forward
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()

                if not skip_scheduler:
                    scheduler.step()

            # eval stage
            val_log = self.val(val_loader)
            
            if self.device == 0:
                # average train metric
                epoch_acc1 = np.array(epoch_acc1).mean()
                epoch_acc5 = np.array(epoch_acc5).mean()

                epoch_iter = len(train_loader)
                print(f'{epoch_counter} epoch loss is {epoch_loss/epoch_iter},\
                                    acc1 is {epoch_acc1}, acc5 is {epoch_acc5}')
                
                # log train and val epoch metric
                swanlab.log({ 
                            'train/train_epoch_loss': epoch_loss/epoch_iter,
                            'train/train_epoch_acc1': epoch_acc1,
                            'train/train_epoch_acc5': epoch_acc5,
                            'val/val_cma_loss': val_log['val_cma_loss'],
                            'val/val_uma_loss': val_log['val_uma_loss'],
                            'val/val_local_loss': val_log['val_local_loss'],
                            'val/val_epoch_loss': val_log['val_loss'],
                            'val/val_epoch_acc1': val_log['val_acc1'],
                            'val/val_epoch_acc5': val_log['val_acc5'],
                            'val/val_clip_loss': val_log['val_clip_loss'],
                            **{f'val_retrieval/{k}': v for k, v in val_log['retrieval'].items()}}
                            )
                
                
                # zero-shot eval      
                avg_f1, avg_acc, avg_auc = 0, 0, 0
                for set_name in args_zeroshot_eval['val_sets'].keys():

                    f1, acc, auc, _, _, _, res_dict = \
                        zeroshot_eval(model=self.model, 
                        set_name=set_name, 
                        device=self.device, 
                        args_zeroshot_eval=args_zeroshot_eval)

                    avg_f1 += f1
                    avg_acc += acc
                    avg_auc += auc

                    # log each val set zeroshot performance
                    swanlab.log({ 
                                # f'metric/{set_name}_f1': f1,
                                # f'metric/{set_name}_acc': acc,
                                f'metric/{set_name}_AUROC': auc
                                }
                                )
                
                avg_f1 = avg_f1/len(args_zeroshot_eval['val_sets'].keys())
                avg_acc = avg_acc/len(args_zeroshot_eval['val_sets'].keys())
                avg_auc = avg_auc/len(args_zeroshot_eval['val_sets'].keys())
                swanlab.log({
                            'metric/avg_f1': avg_f1,
                            'metric/avg_acc': avg_acc,
                            'metric/avg_auc': avg_auc
                            }
                            )
                

                def save(tag):
                    torch.save(self.model.module.state_dict(),
                               os.path.join(model_checkpoints_folder, f"{self.model_name}_{tag}_ckpt.pth"))
                    torch.save(self.model.module.ecg_encoder.state_dict(),
                               os.path.join(model_checkpoints_folder, f"{self.model_name}_{tag}_encoder.pth"))

                current = {'mimic_recall': val_log['retrieval']['recall_mean'],
                           'zeroshot_auc': avg_auc}
                improved = {}
                for rule, value in current.items():
                    improved[rule] = value > best[rule]
                    if improved[rule]:
                        best[rule] = value
                        save(ckpt_tag[rule])
                save('last')
                with open(os.path.join(model_checkpoints_folder, 'selection_log.csv'), 'a') as f:
                    if epoch_counter == 0:
                        f.write('epoch,mimic_recall,zeroshot_auc,val_clip_loss\n')
                    f.write(f"{epoch_counter},{current['mimic_recall']:.6f},{avg_auc:.6f},"
                            f"{val_log['val_clip_loss']:.6f}\n")

                # early stopping follows the configured selection rule only
                no_improve_count = 0 if improved[self.selection_metric] else no_improve_count + 1
                stop = no_improve_count >= self.patience
                if stop:
                    print(f"Early stopping at epoch {epoch_counter} "
                          f"(no improvement in {self.selection_metric} for {self.patience} epochs, "
                          f"best={best[self.selection_metric]:.4f})")
                if self.stop_after_epoch is not None and epoch_counter >= self.stop_after_epoch:
                    print(f"Stopping after epoch {epoch_counter} (trainer.stop_after_epoch)")
                    stop = True
            else:
                stop = False

            # every rank must leave the loop together, otherwise DDP collectives hang
            stop_flag = torch.tensor(int(stop), device=self.device)
            dist.broadcast(stop_flag, src=0)
            if stop_flag.item():
                break

    def val(self, loader):
        print('start validation')
        self.model.eval()
        val_cma_loss = 0
        val_uma_loss = 0
        val_local_loss = 0
        val_loss = 0
        val_clip_loss = 0
        val_epoch_acc1 = []
        val_epoch_acc5 = []
        all_ecg_emb, all_text_emb, all_reports = [], [], []

        for data in tqdm(loader):
            # get raw text
            report = data['report']
            # get ecg
            ecg = data['ecg'].to(torch.float32).to(
                self.device).contiguous()
            labels = data.get('labels', None)
            if self.use_jaccard_mask:
                if labels is None:
                    raise KeyError('labels not found in dataset, but use_jaccard_mask is True.')
                if not torch.is_tensor(labels):
                    labels = torch.tensor(labels)
                labels = labels.to(torch.float32).to(self.device).contiguous()
            
            report_tokenize_output = self.model.module._tokenize(report)

            input_ids = report_tokenize_output.input_ids.to(
                self.device).contiguous()
            attention_mask = report_tokenize_output.attention_mask.to(
                self.device).contiguous()
            
            with torch.no_grad():
                output_dict = self.model(
                    ecg,
                    input_ids,
                    attention_mask,
                    return_text_tokens=self.use_local_loss,
                    max_token_len=self.local_max_token_len,
                    text_granularity=self.local_text_granularity,
                )
                ecg_emb, proj_ecg_emb, proj_text_emb = output_dict['ecg_emb'],\
                                                        output_dict['proj_ecg_emb'],\
                                                        output_dict['proj_text_emb']

                world_size = torch_dist.get_world_size()
                with torch.no_grad():
                    agg_proj_img_emb = [torch.zeros_like(proj_ecg_emb[0]) for _ in range(world_size)]
                    agg_proj_text_emb = [torch.zeros_like(proj_text_emb[0]) for _ in range(world_size)]

                    dist.all_gather(agg_proj_img_emb, proj_ecg_emb[0])
                    dist.all_gather(agg_proj_text_emb, proj_text_emb[0])

                    if self.use_uma_loss:
                        agg_proj_ecg_emb1 = [torch.zeros_like(ecg_emb[0]) for _ in range(world_size)]
                        agg_proj_ecg_emb2 = [torch.zeros_like(ecg_emb[1]) for _ in range(world_size)]
                        dist.all_gather(agg_proj_ecg_emb1, ecg_emb[0])
                        dist.all_gather(agg_proj_ecg_emb2, ecg_emb[1])
                    if self.use_jaccard_mask:
                        agg_labels = [torch.zeros_like(labels) for _ in range(world_size)]
                        dist.all_gather(agg_labels, labels)
                    # get current rank
                    rank = torch_dist.get_rank()

                agg_proj_img_emb[rank] = proj_ecg_emb[0]
                agg_proj_text_emb[rank] = proj_text_emb[0]

                if self.use_uma_loss:
                    agg_proj_ecg_emb1[rank] = ecg_emb[0]
                    agg_proj_ecg_emb2[rank] = ecg_emb[1]
                if self.use_jaccard_mask:
                    agg_labels[rank] = labels

                agg_proj_img_emb = torch.cat(agg_proj_img_emb, dim=0)
                agg_proj_text_emb = torch.cat(agg_proj_text_emb, dim=0)

                if self.use_uma_loss:
                    agg_proj_ecg_emb1 = torch.cat(agg_proj_ecg_emb1, dim=0)
                    agg_proj_ecg_emb2 = torch.cat(agg_proj_ecg_emb2, dim=0)
                if self.use_jaccard_mask:
                    agg_labels = torch.cat(agg_labels, dim=0)

                if self.use_jaccard_mask:
                    cma_loss, acc1, acc5 = clip_loss_jaccard(
                        agg_proj_img_emb,
                        agg_proj_text_emb,
                        agg_labels,
                        jaccard_t=self.jaccard_t,
                        soft_neg_scale=self.soft_neg_scale,
                        pos_agg=self.jaccard_pos_agg,
                        pos_weighting=self.jaccard_pos_weighting,
                        device=self.device,
                    )
                    if self.use_uma_loss:
                        uma_loss, _, _ = clip_loss_jaccard(
                            agg_proj_ecg_emb1,
                            agg_proj_ecg_emb2,
                            agg_labels,
                            jaccard_t=self.jaccard_t,
                            soft_neg_scale=self.soft_neg_scale,
                            pos_agg=self.jaccard_pos_agg,
                            pos_weighting=self.jaccard_pos_weighting,
                            device=self.device,
                        )
                    else:
                        uma_loss = torch.zeros(1, device=self.device).squeeze()
                else:
                    cma_loss, acc1, acc5 = clip_loss(agg_proj_img_emb, agg_proj_text_emb, device=self.device)
                    if self.use_uma_loss:
                        uma_loss, _, _ = clip_loss(agg_proj_ecg_emb1, agg_proj_ecg_emb2, device=self.device)
                    else:
                        uma_loss = torch.zeros(1, device=self.device).squeeze()

                if self.use_local_loss:
                    local_loss = self._local_loss(output_dict, use_checkpoint=False)
                else:
                    local_loss = torch.zeros(1, device=self.device).squeeze()

                loss = (cma_loss if self.use_cma_loss else 0) + uma_loss + self.local_loss_weight * local_loss

                # config-independent signals for MIMIC-only model selection:
                # plain InfoNCE (unaffected by jaccard_t) and full-set retrieval
                plain_clip_loss, _, _ = clip_loss(agg_proj_img_emb, agg_proj_text_emb, device=self.device)
                val_clip_loss += plain_clip_loss.item()
                gathered_reports = [None for _ in range(world_size)]
                dist.all_gather_object(gathered_reports, list(report))
                if self.device == 0:
                    all_ecg_emb.append(agg_proj_img_emb.float())
                    all_text_emb.append(agg_proj_text_emb.float())
                    all_reports.extend(r for rank_reports in gathered_reports for r in rank_reports)

                # accumalate loss for logging
                val_cma_loss += cma_loss.item()
                val_uma_loss += uma_loss.item()
                val_local_loss += local_loss.item()
                val_loss += loss.item()
                val_epoch_acc1.append(acc1.item())
                val_epoch_acc5.append(acc5.item())
        
        if self.device == 0:
            val_cma_loss = val_cma_loss/len(val_epoch_acc1)
            val_uma_loss = val_uma_loss/len(val_epoch_acc1)
            val_local_loss = val_local_loss/len(val_epoch_acc1)
            val_loss = val_loss/len(val_epoch_acc1)
            val_clip_loss = val_clip_loss/len(val_epoch_acc1)
            val_epoch_acc1 = np.array(val_epoch_acc1).mean()
            val_epoch_acc5 = np.array(val_epoch_acc5).mean()

            text_to_id = {}
            text_ids = torch.tensor([text_to_id.setdefault(r, len(text_to_id)) for r in all_reports],
                                    device=all_ecg_emb[0].device)
            recall = self._retrieval_recall(torch.cat(all_ecg_emb), torch.cat(all_text_emb), text_ids)

            val_log = {'val_loss': val_loss,
                        'val_cma_loss': val_cma_loss,
                        'val_uma_loss': val_uma_loss,
                        'val_local_loss': val_local_loss,
                        'val_clip_loss': val_clip_loss,
                        'val_acc1': val_epoch_acc1,
                        'val_acc5': val_epoch_acc5,
                        'retrieval': recall}
            return val_log
        else:
            return None
        
    def save_checkpoints(self, epoch, PATH):

        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict()},
            PATH)
    

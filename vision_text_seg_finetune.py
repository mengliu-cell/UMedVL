import csv
import os
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
import config_busi as config
from busi_model import CLS_SEG_Model, cross_modal_uncertainty
from seg_loss import seg_dice_loss, seg_ce_loss, seg_evidence_loss

def adjust_lr(optimizer: torch.optim.Optimizer, base_lr: float, step: int, epoch: int, whole_steps: int, base_steps: int, power: float, change_epoch: Optional[int]=30) -> None:
    if change_epoch is not None:
        if epoch >= change_epoch:
            new_lr = base_lr * (1 - float(step - base_steps) / (whole_steps - base_steps)) ** power
        else:
            new_lr = base_lr
    else:
        new_lr = base_lr * (1 - float(step) / whole_steps) ** power
    if abs(new_lr) <= 1e-05:
        new_lr = 1e-05
    optimizer.param_groups[0]['lr'] = new_lr

def KL(alpha, c):
    beta = torch.ones((1, c)).cuda()
    S_alpha = torch.sum(alpha, dim=1, keepdim=True)
    S_beta = torch.sum(beta, dim=1, keepdim=True)
    lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
    lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(S_beta)
    dg0 = torch.digamma(S_alpha)
    dg1 = torch.digamma(alpha)
    kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + lnB + lnB_uni
    return kl

def cls_evidence_loss(p, alpha, c):
    S = torch.sum(alpha, dim=1, keepdim=True)
    E = alpha - 1
    label = F.one_hot(p.to(torch.int64), num_classes=c)
    L_ace = torch.sum(label * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)
    alp = E * (1 - label) + 1
    L_kL = config.KL_WEIGHT * KL(alp, c)
    return torch.mean(L_ace + L_kL)

def infer(x: torch.Tensor):
    evidence = F.softplus(x)
    return evidence

def collect_uncertainty_scores(records, item_names, uncertainty_img, uncertainty_text, split, batch_index):
    image_scores = uncertainty_img.detach().cpu().flatten().tolist()
    text_scores = uncertainty_text.detach().cpu().flatten().tolist()
    for sample_index, (item_name, image_score, text_score) in enumerate(zip(item_names, image_scores, text_scores)):
        records.append({'split': split, 'batch_index': batch_index, 'sample_index': sample_index, 'item_name': item_name, 'num_candidates': len(image_scores), 'image_to_text_uncertainty': image_score, 'text_to_image_uncertainty': text_score})

def mean_iou(masks_hq, masks):
    num_classes = masks_hq.shape[1]
    masks_one_hot = F.one_hot(masks.squeeze(1).long(), num_classes=num_classes)
    masks_one_hot = masks_one_hot.permute(0, 3, 1, 2).float()
    masks_hq_prob = torch.softmax(masks_hq, dim=1)
    intersection = torch.sum(masks_one_hot * masks_hq_prob, dim=(2, 3))
    union = torch.sum(masks_one_hot + masks_hq_prob, dim=(2, 3)) - intersection
    iou = (intersection + 1e-06) / (union + 1e-06)
    mean_iou_per_sample = torch.mean(iou, dim=1)
    mean_iou = torch.mean(mean_iou_per_sample).item()
    return mean_iou

def fit_net(epoch, model, train_dataloader, valid_loader, optimizer, uncertainty_records=None):
    total_correct = 0
    train_epoch_loss = 0
    train_mean_iou = 0
    total_preds = []
    total_labels = []
    train_uncertainty_img_batches = []
    train_uncertainty_text_batches = []
    if uncertainty_records is None:
        uncertainty_records = []
    model.cuda()
    model.train()
    for i, batch_data in enumerate(train_dataloader):
        step = len(train_dataloader) * epoch + i
        pixel_values = batch_data['image'].to(dtype=torch.float32).cuda()
        cls_labels = batch_data['cls_label'].to(dtype=torch.float).cuda()
        text = batch_data['texts']
        masks = batch_data['mask_inputs'].cuda()
        _, logits_per_image, logits_cls_img, logits_cls_text, masks_hq = model(pixel_values, text, batch_data)
        batch_mean_iou = mean_iou(masks_hq, masks)
        train_mean_iou += batch_mean_iou
        cls_evidence_img = infer(logits_cls_img)
        cls_alpha_img = cls_evidence_img + 1
        cls_evidence_text = infer(logits_cls_text)
        cls_alpha_text = cls_evidence_text + 1
        train_matching_uncertainty_img, train_matching_uncertainty_text = cross_modal_uncertainty(logits_per_image)
        train_uncertainty_img_batches.append(train_matching_uncertainty_img.detach().cpu())
        train_uncertainty_text_batches.append(train_matching_uncertainty_text.detach().cpu())
        collect_uncertainty_scores(uncertainty_records, batch_data['item_name'], train_matching_uncertainty_img, train_matching_uncertainty_text, split='train', batch_index=i)
        seg_evidence = infer(masks_hq)
        seg_alpha = seg_evidence + 1
        train_seg_uncertainty = config.SEG_CLASS / torch.sum(seg_alpha, dim=1, keepdim=True)
        train_cls_loss_img = cls_evidence_loss(cls_labels, cls_alpha_img, config.CLS_CLASS)
        train_cls_loss_text = cls_evidence_loss(cls_labels, cls_alpha_text, config.CLS_CLASS)
        train_seg_loss = seg_dice_loss(masks, masks_hq, config.SEG_CLASS) + seg_ce_loss(masks, masks_hq)
        train_seg_evidence_loss = seg_evidence_loss(masks, seg_alpha, config.SEG_CLASS, evidence=seg_evidence)
        train_two_loss = 0.5 * train_cls_loss_img + 0.5 * train_cls_loss_text + train_seg_evidence_loss
        train_epoch_loss = train_epoch_loss + train_two_loss.item()
        optimizer.zero_grad()
        adjust_lr(optimizer=optimizer, base_lr=config.LEARNING_RATE, step=step, epoch=epoch, whole_steps=config.WHOLE_STEPS, base_steps=config.BASE_STEPS, power=config.POWER, change_epoch=config.CHANGE_EPOCH)
        train_two_loss.backward()
        optimizer.step()
        probs = cls_alpha_img / torch.sum(cls_alpha_img, dim=1, keepdim=True)
        pred_labels = torch.argmax(probs, dim=1)
        total_preds.extend(pred_labels.cpu().numpy())
        total_labels.extend(cls_labels.cpu().numpy())
    train_matching_uncertainty_img = torch.cat(train_uncertainty_img_batches, dim=0)
    train_matching_uncertainty_text = torch.cat(train_uncertainty_text_batches, dim=0)
    train_mean_iou /= len(train_dataloader)
    train_epoch_loss = train_epoch_loss / len(train_dataloader)
    total_preds = np.array(total_preds)
    total_labels = np.array(total_labels)
    train_acc = accuracy_score(total_labels, total_preds)
    train_f1 = f1_score(total_labels, total_preds, average='weighted')
    current_lr = optimizer.param_groups[0]['lr']
    model.eval()
    total_val_preds = []
    total_val_labels = []
    total_val_loss = 0
    val_mean_iou = 0
    val_uncertainty_img_batches = []
    val_uncertainty_text_batches = []
    with torch.no_grad():
        for i, batch_data in enumerate(valid_loader):
            val_pixel_values = batch_data['image'].to(dtype=torch.float32).cuda()
            val_cls_labels = batch_data['cls_label'].to(dtype=torch.float).cuda()
            val_text = batch_data['texts']
            val_masks = batch_data['mask_inputs'].cuda()
            _, val_logits_per_image, val_logits_cls_img, val_logits_cls_text, val_masks_hq = model(val_pixel_values, val_text, batch_data)
            val_batch_mean_iou = mean_iou(val_masks_hq, val_masks)
            val_mean_iou += val_batch_mean_iou
            val_val_cls_evidence_img = infer(val_logits_cls_img)
            val_cls_alpha_img = val_val_cls_evidence_img + 1
            val_cls_evidence_text = infer(val_logits_cls_text)
            val_cls_alpha_text = val_cls_evidence_text + 1
            val_matching_uncertainty_img, val_matching_uncertainty_text = cross_modal_uncertainty(val_logits_per_image)
            val_uncertainty_img_batches.append(val_matching_uncertainty_img.detach().cpu())
            val_uncertainty_text_batches.append(val_matching_uncertainty_text.detach().cpu())
            collect_uncertainty_scores(uncertainty_records, batch_data['item_name'], val_matching_uncertainty_img, val_matching_uncertainty_text, split='validation', batch_index=i)
            val_seg_evidence = infer(val_masks_hq)
            val_seg_alpha = val_seg_evidence + 1
            val_seg_uncertainty = config.SEG_CLASS / torch.sum(val_seg_alpha, dim=1, keepdim=True)
            val_loss_img = cls_evidence_loss(val_cls_labels, val_cls_alpha_img, config.CLS_CLASS)
            val_loss_text = cls_evidence_loss(val_cls_labels, val_cls_alpha_text, config.CLS_CLASS)
            val_seg_loss = seg_dice_loss(val_masks, val_masks_hq, config.SEG_CLASS) + seg_ce_loss(val_masks, val_masks_hq)
            val_seg_evidence_loss = seg_evidence_loss(val_masks, val_seg_alpha, config.SEG_CLASS, evidence=val_seg_evidence)
            val_two_loss = 0.5 * val_loss_img + 0.5 * val_loss_text + val_seg_evidence_loss
            total_val_loss += val_two_loss.item()
            val_probs = val_cls_alpha_img / torch.sum(val_cls_alpha_img, dim=1, keepdim=True)
            val_pred_labels = torch.argmax(val_probs, dim=1)
            total_val_labels.extend(val_cls_labels.cpu().numpy())
            total_val_preds.extend(val_pred_labels.cpu().numpy())
        val_matching_uncertainty_img = torch.cat(val_uncertainty_img_batches, dim=0)
        val_matching_uncertainty_text = torch.cat(val_uncertainty_text_batches, dim=0)
        val_mean_iou /= len(valid_loader)
        total_val_loss /= len(valid_loader)
        total_val_preds = np.array(total_val_preds)
        total_val_labels = np.array(total_val_labels)
        val_accuracy = accuracy_score(total_val_labels, total_val_preds)
        val_f1 = f1_score(total_val_labels, total_val_preds, average='weighted')
    return (epoch, train_mean_iou, val_mean_iou, train_epoch_loss, train_acc, train_f1, train_matching_uncertainty_img, train_matching_uncertainty_text, total_val_loss, val_accuracy, val_f1, val_matching_uncertainty_img, val_matching_uncertainty_text, current_lr)

def train(model, train_dataloader, valid_loader, optimizer, fold=0, output_dir=None):
    output_dir = os.fspath(output_dir or config.OUTPUT_DIR)
    os.makedirs(output_dir, exist_ok=True)
    best_acc = 0.99
    best_f1 = 0.99
    best_iou = float('-inf')
    uncertainty_csv_path = os.path.join(output_dir, 'busi_retizero_uncertainty_scores.csv')
    for epoch in range(config.EPOCH):
        uncertainty_records = []
        epoch, train_mean_iou, val_mean_iou, train_epoch_loss, train_accuracy, train_f1, train_matching_uncertainty_img, train_matching_uncertainty_text, val_loss, val_accuracy, val_f1, val_matching_uncertainty_img, val_matching_uncertainty_text, current_lr = fit_net(epoch, model, train_dataloader, valid_loader, optimizer, uncertainty_records=uncertainty_records)
        with open(os.path.join(output_dir, 'busi_text_ablation.txt'), 'a', encoding='utf-8') as f:
            f.write(f'fold_{fold}_Epoch {epoch} - Train Image-to-Text Uncertainty: {train_matching_uncertainty_img.flatten().tolist()}\n')
            f.write(f'fold_{fold}_Epoch {epoch} - Train Text-to-Image Uncertainty: {train_matching_uncertainty_text.flatten().tolist()}\n')
            f.write(f'fold_{fold}_Epoch {epoch} - Validation Image-to-Text Uncertainty: {val_matching_uncertainty_img.flatten().tolist()}\n')
            f.write(f'fold_{fold}_Epoch {epoch} - Validation Text-to-Image Uncertainty: {val_matching_uncertainty_text.flatten().tolist()}\n')
        write_header = not os.path.exists(uncertainty_csv_path) or os.path.getsize(uncertainty_csv_path) == 0
        with open(uncertainty_csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['fold', 'epoch', 'split', 'batch_index', 'sample_index', 'item_name', 'num_candidates', 'image_to_text_uncertainty', 'text_to_image_uncertainty'])
            if write_header:
                writer.writeheader()
            writer.writerows(({'fold': fold, 'epoch': epoch, **record} for record in uncertainty_records))
        print(f'fold_{fold}_epoch:{epoch}, RetiZero mean uncertainty: train image→text={train_matching_uncertainty_img.mean().item():.6f}, train text→image={train_matching_uncertainty_text.mean().item():.6f}, validation image→text={val_matching_uncertainty_img.mean().item():.6f}, validation text→image={val_matching_uncertainty_text.mean().item():.6f}; per-sample scores: {uncertainty_csv_path}')
        if val_mean_iou > best_iou:
            best_iou = val_mean_iou
            torch.save(model.state_dict(), os.path.join(output_dir, f'busi_fold_{fold}_best_iou.pth'))
        print(f'fold_{fold}_epoch:{epoch}, current_lr:{current_lr}, train: trainloss:{train_epoch_loss:.4f}, train_iou:{train_mean_iou:.4f}, trainacc:{train_accuracy:.4f}, train_f1:{train_f1:.4f}, validation: valloss:{val_loss:.4f}, val_iou:{val_mean_iou:.4f}, val_acc:{val_accuracy:.4f}, val_f1:{val_f1:.4f}')
        torch.cuda.empty_cache()

def run_training(train_dataloader, valid_loader, fold=0, output_dir=None):
    if len(train_dataloader) == 0 or len(valid_loader) == 0:
        raise ValueError('Training and validation DataLoaders must both be non-empty')
    config.TRAIN_NUM = len(train_dataloader) * config.BATCH_SIZE
    config.WHOLE_STEPS = len(train_dataloader) * config.EPOCH
    config.BASE_STEPS = len(train_dataloader) * config.CHANGE_EPOCH - 1
    model = CLS_SEG_Model().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    train(model, train_dataloader, valid_loader, optimizer, fold=fold, output_dir=output_dir)
    return model

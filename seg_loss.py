import torch
import torch.nn.functional as F
import config_busi as config

def KL(alpha, c):
    S_alpha = torch.sum(alpha, dim=1, keepdim=True)
    beta = torch.ones((1, c)).cuda()
    S_beta = torch.sum(beta, dim=1, keepdim=True)
    lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
    lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(S_beta)
    dg0 = torch.digamma(S_alpha)
    dg1 = torch.digamma(alpha)
    kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + lnB + lnB_uni
    return kl

def SDiceLoss(preds, targets, weight_map=None):
    C = preds.size(1)
    num_class = C
    if preds.ndim == 5:
        preds = preds.permute(0, 2, 3, 4, 1)
    else:
        preds = preds.permute(0, 2, 3, 1)
    pred = preds.contiguous().view(-1, num_class)
    ground = targets.view(-1, num_class)
    if weight_map is not None:
        weight_map = weight_map.view(-1)
        weight_map_nclass = weight_map.repeat(num_class).view_as(pred)
        ref_vol = torch.sum(weight_map_nclass * ground, 0)
        intersect = torch.sum(weight_map_nclass * ground * pred, 0)
        seg_vol = torch.sum(weight_map_nclass * pred, 0)
    else:
        intersect = torch.sum(ground * pred, 0)
        ref_vol = torch.sum(ground, 0)
        seg_vol = torch.sum(pred, 0)
    dice_score = (2.0 * intersect + 1e-05) / (ref_vol + seg_vol + 1e-05)
    dice_mean_score = torch.mean(-torch.log(dice_score))
    return dice_mean_score

def get_soft_label(input_tensor, num_class):
    tensor_list = []
    if input_tensor.ndim == 5:
        input_tensor = input_tensor.permute(0, 2, 3, 4, 1)
    if input_tensor.dim() == 3:
        input_tensor = input_tensor.unsqueeze(1)
        input_tensor = input_tensor.permute(0, 2, 3, 1)
    else:
        input_tensor = input_tensor.permute(0, 2, 3, 1)
    for i in range(num_class):
        temp_prob = torch.eq(input_tensor, i * torch.ones_like(input_tensor))
        tensor_list.append(temp_prob)
    output_tensor = torch.cat(tensor_list, dim=-1)
    output_tensor = output_tensor.float()
    return output_tensor

def seg_evidence_loss(p, alpha, c, current_epoch=None, annealing_epoch=None, evidence=None):
    evidence = torch.softmax(evidence, dim=1)
    soft_p = get_soft_label(p, c)
    L_dice = SDiceLoss(evidence, soft_p)
    alpha = alpha.view(alpha.size(0), alpha.size(1), -1)
    alpha = alpha.transpose(1, 2)
    alpha = alpha.contiguous().view(-1, alpha.size(2))
    S = torch.sum(alpha, dim=1, keepdim=True)
    E = alpha - 1
    p = p.long()
    one_hot_label = F.one_hot(p, num_classes=c)
    seg_label = one_hot_label.view(-1, c)
    L_ice = torch.sum(seg_label * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)
    L_ice = torch.mean(L_ice)
    alp = E * (1 - seg_label) + 1
    L_KL = config.KL_WEIGHT * KL(alp, c)
    L_KL = torch.mean(L_KL)
    return L_dice + L_ice + L_KL

def seg_dice_loss(target, pred_seg, c):
    preds = torch.softmax(pred_seg, dim=1)
    soft_target = get_soft_label(target, c)
    L_dice = SDiceLoss(preds, soft_target)
    return L_dice

def seg_ce_loss(target, pred_seg):
    target = target.long().squeeze(1)
    L_ce = F.cross_entropy(pred_seg, target)
    return L_ce
if __name__ == '__main__':
    image = torch.rand((2, 1, 224, 224)).to(torch.float32)
    mask = torch.randint(0, 2, (2, 1, 224, 224)).to(torch.int64)
    print(mask[0][0][128][0])
    label = torch.Tensor([0, 1]).to(torch.int64)
    print(label.type())
    seg_evidence = torch.rand((2, 2, 224, 224)).to(torch.float32)
    seg_alpha = seg_evidence + 1
    test_dice = seg_dice_loss(pred_seg=image, target=mask, c=3)
    print(test_dice)
    test_dice = seg_ce_loss(pred_seg=image, target=mask)
    print(test_dice)

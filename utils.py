from transformers import get_linear_schedule_with_warmup
from torch.optim.lr_scheduler import LambdaLR


def get_constant_schedule_with_warmup(optimizer, num_warmup_steps: int):
    num_warmup_steps = int(num_warmup_steps)

    def lr_lambda(current_step: int):
        if num_warmup_steps <= 0:
            return 1.0
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return 1.0

    return LambdaLR(optimizer, lr_lambda)


def gaussian_kl(mean1, mean2, variance=1.0):
    return 0.5 * ((mean1 - mean2) ** 2 / variance).mean()
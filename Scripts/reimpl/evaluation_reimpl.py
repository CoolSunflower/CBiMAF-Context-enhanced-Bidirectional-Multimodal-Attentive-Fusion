"""Pipeline for reimplemented model."""
from reimpl import models_reimpl as m


def pipeline(train_loader, valid_loader, test_loader, model_path,
             n_heads, epochs, lr_rate, variant='full', finetune_clip=True):
    model, history = m.train(train_loader, valid_loader, model_path,
                             n_heads, epochs, lr_rate, variant=variant,
                             finetune_clip=finetune_clip)
    actual, pred, probs = m.evaluation(model_path, model, test_loader,
                                        variant=variant)
    return actual, pred, probs, history

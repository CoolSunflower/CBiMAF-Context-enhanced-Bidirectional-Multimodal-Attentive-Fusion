import models as m

def pipline(train_loader, valid_loader, test_loader, model_path, n_heads, epochs, lr_rate, variant='full'):

  # call the train function 
  model, history = m.train(train_loader, valid_loader, model_path, n_heads, epochs, lr_rate, variant=variant)

  # call test function
  actual_labels, pred_labels, probs = m.evaluation(model_path, model, test_loader, variant=variant)

  return actual_labels, pred_labels, probs, history
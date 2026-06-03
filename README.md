# MLX training scripts

bunch of training scripts i've been using. not well organized sorry. some work, some are wip.

## what's in here

- `train_bert_mlm.py` - masked LM training on custom text data
- `train_classifier.py` - image classification (i was using this for a product categorization thing)
- `lr_finder.py` - learning rate range test, stole this from fastai basically
- `augmentations.py` - custom data augmentation, has some bugs with color jitter
- `old_experiments/` - don't look in here lol, just old stuff i'm keeping around

## setup

```bash
pip install torch torchvision transformers datasets
```

you probably also need numpy, tqdm, scikit-learn... idk just install stuff as it breaks

## notes

- train_classifier.py has my local paths hardcoded (looking at you `/home/maulana/data/products/`)
- the bert script takes like 6 hours on my machine, adjust batch size accordingly
- lr_finder saved me so much time tuning learning rates

## disclaimer

these are my personal scripts, use at your own risk. some of them are half-broken.


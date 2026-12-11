"""Checkpointed, reproducible CNN experiments."""

import hashlib
import os
import random
import warnings
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .audio import features
from .augmentation import specaugment, waveform
from .config import atomic_path, fingerprint, read_json, write_json
from .features import FEATURE_VERSION, load_clip, normalization, normalize, split_features
from .model import KeywordCNN, export_torchscript, parameter_count
from .scoring import select_threshold


def get_device(choice):
    if choice == 'cpu':
        return torch.device('cpu')
    if torch.cuda.is_available():
        try:
            torch.ones(1, device='cuda').add_(1).cpu()
            return torch.device('cuda')
        except RuntimeError as error:
            if choice == 'cuda':
                raise ValueError(f'CUDA device is unusable: {error}') from error
            warnings.warn(f'CUDA device is unusable, so training will use the CPU: {error}', stacklevel=2)
    if choice == 'cuda':
        raise ValueError('CUDA is unavailable in this PyTorch environment. Use --device cpu or auto.')
    return torch.device('cpu')


def seed_process(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


class AugmentedClips(Dataset):
    def __init__(self, audio, labels, noise_bank, stats, options, seed):
        self.audio = audio
        self.labels = labels
        self.noise_bank = noise_bank
        self.stats = stats
        self.options = options
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, self.epoch, index])
        clip = waveform(self.audio[index], self.options, rng, self.noise_bank)
        mel = normalize(features(clip), self.stats)
        return torch.from_numpy(specaugment(mel, self.options, rng)[None]), self.labels[index]


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, batches = 0.0, []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            outputs = model(x)
            loss = loss_fn(outputs, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach()) * len(y)
            batches.append(outputs.detach().cpu())
    return total_loss / len(loader.dataset), torch.cat(batches)


def cnn_probabilities(model, mels, stats, batch_size=64):
    batches = []
    device = next(model.parameters(), torch.empty(0)).device
    with torch.inference_mode():
        for start in range(0, len(mels), batch_size):
            inputs = torch.from_numpy(normalize(mels[start:start + batch_size], stats)[:, None]).to(device)
            batches.append(model(inputs).softmax(dim=1).cpu().numpy())
    return np.concatenate(batches)


def checkpoint(path, state):
    with atomic_path(path) as temporary:
        torch.save(state, temporary)


@threadpool_limits.wrap(limits=1, user_api='blas')
def train_cnn(data, out, config, device_choice='auto', augmented=False, resume=False):
    options = config['training']
    seed_process(config['seed'])
    torch.set_num_threads(options['cpu_threads'])
    device = get_device(device_choice)
    name = 'cnn_aug' if augmented else 'cnn'
    checkpoint_dir = out / 'checkpoints' / name
    last_path = checkpoint_dir / 'last.pt'
    model_path = out / 'models' / f'{name}.pt'
    meta_path = model_path.with_suffix('.json')
    optimizer_options = {key: value for key, value in options.items() if key not in ('epochs', 'cpu_threads')}
    augmentation_options = config['augmentation'] if augmented else None
    signature = fingerprint(['cnn-v1', FEATURE_VERSION, data['signature'], optimizer_options, augmentation_options])
    run_signature = fingerprint([signature, options['epochs'], config['thresholds'], str(device), str(torch.__version__)])
    if model_path.is_file() and meta_path.is_file() and last_path.is_file():
        saved = read_json(meta_path)
        if saved.get('run_signature') == run_signature:
            return saved

    train_x, train_y = split_features(data, out, 'train')
    val_x, val_y = split_features(data, out, 'validation')
    stats = normalization(train_x)
    y_tensor = torch.from_numpy(train_y)
    if augmented:
        waveforms = np.stack([load_clip(out, row, data['audio_root']) for row in data['splits']['train']])
        noises = (waveforms[train_y == data['classes'].index('silence')]
                  if 'silence' in data['classes'] else waveforms[:0])
        dataset = AugmentedClips(waveforms, y_tensor, noises, stats, augmentation_options, config['seed'])
    else:
        dataset = TensorDataset(torch.from_numpy(normalize(train_x, stats)[:, None]), y_tensor)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(normalize(val_x, stats)[:, None]), torch.from_numpy(val_y)),
                            batch_size=options['batch_size'], pin_memory=device.type == 'cuda')
    model = KeywordCNN(len(data['classes'])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=2)
    class_weights = None
    if options['weighted']:
        class_weights = torch.tensor(len(train_y) / (len(data['classes']) * np.bincount(train_y)),
                                     device=device, dtype=torch.float32)
    train_loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    val_loss_fn = nn.CrossEntropyLoss()
    history, best, bad_epochs, total_seconds = [], -1.0, 0, 0.0
    best_weights = None
    if resume and last_path.is_file():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        if saved['signature'] != signature:
            raise ValueError(f'Checkpoint {last_path} differs from the selected data or training settings')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        history, best, bad_epochs, total_seconds = (saved[key] for key in
                                                     ('history', 'best', 'bad_epochs', 'training_seconds'))
        best_weights = saved['best_weights']
        if options['epochs'] < len(history):
            raise ValueError('Configured epochs are lower than the completed checkpoint epoch')

    for epoch in range(len(history), options['epochs']):
        if bad_epochs >= options['patience']:
            break
        start = perf_counter()
        epoch_seed = config['seed'] + epoch
        seed_process(epoch_seed)
        if augmented:
            dataset.epoch = epoch
        loader = DataLoader(dataset, batch_size=options['batch_size'], shuffle=True,
                            generator=torch.Generator().manual_seed(epoch_seed), pin_memory=device.type == 'cuda')
        lr = optimizer.param_groups[0]['lr']
        train_loss, _ = run_epoch(model, loader, train_loss_fn, device, optimizer)
        # Measure training accuracy in inference mode on the original, unaugmented training clips.
        with torch.inference_mode():
            train_predictions = cnn_probabilities(model.eval(), train_x, stats, options['batch_size']).argmax(axis=1)
        val_loss, val_logits = run_epoch(model, val_loader, val_loss_fn, device)
        predicted = val_logits.argmax(dim=1).numpy()
        macro = float(f1_score(val_y, predicted, labels=range(len(data['classes'])), average='macro', zero_division=0))
        scheduler.step(macro)
        if macro > best:
            best, bad_epochs = macro, 0
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            bad_epochs += 1
        total_seconds += perf_counter() - start
        history.append({'epoch': epoch + 1, 'learning_rate': lr, 'train_loss': train_loss, 'val_loss': val_loss,
                        'train_accuracy': float((train_predictions == train_y).mean()),
                        'val_accuracy': float((predicted == val_y).mean()), 'val_macro_f1': macro})
        checkpoint(last_path, {'signature': signature, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                               'scheduler': scheduler.state_dict(), 'history': history, 'best': best,
                               'bad_epochs': bad_epochs, 'best_weights': best_weights, 'training_seconds': total_seconds})
        print(f'{name} epoch {epoch + 1}/{options["epochs"]} [{device}] '
              f'val_macro_f1={macro:.4f} best={best:.4f}', flush=True)
    if best_weights is None:
        raise ValueError('Increase training.epochs and training.patience to at least one')
    model.cpu().load_state_dict(best_weights)
    probabilities = cnn_probabilities(model.eval(), val_x, stats)
    winning_epoch = max(history, key=lambda row: row['val_macro_f1'])['epoch']
    weights_hash = hashlib.sha256()
    for tensor in best_weights.values():
        weights_hash.update(tensor.numpy().tobytes())
    export_signature = fingerprint([run_signature, weights_hash.hexdigest()])
    metadata = {
        'model': name, 'format': 'torchscript-fp32', 'signature': export_signature, 'run_signature': run_signature,
        'split_signature': data['signature'],
        'classes': data['classes'], 'data_kind': data['data_kind'], 'audio': data['audio'], 'normalization': stats,
        'seed': config['seed'], 'device': str(device), 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'augmentation': augmentation_options,
        'parameters': parameter_count(model), 'training_seconds': total_seconds, 'training_options': options,
        'completed_epochs': len(history), 'best_epoch': winning_epoch, 'validation_macro_f1': best,
        'threshold_selection': select_threshold(probabilities, val_y, data['classes'], config['thresholds']),
    }
    checkpoint(checkpoint_dir / 'best.pt', {'weights': best_weights, 'metadata': metadata})
    write_json(checkpoint_dir / 'history.json', history)
    if not augmented:
        write_json(out / 'checkpoints' / 'history.json', history)
    example = torch.from_numpy(normalize(val_x[:1], stats)[:, None])
    export_torchscript(model, example, model_path, metadata)
    write_json(meta_path, metadata)
    return metadata

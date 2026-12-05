import abc
import copy
import math
import torch
import numpy as np
import time
import os.path as osp
from tqdm import tqdm
import sklearn.metrics as skm
from sklearn.preprocessing import label_binarize

from TALENT.model.utils import (
    Timer,
    Averager,
    set_seeds,
    get_device,
    check_softmax
)

from TALENT.model.lib.data import (
    Dataset,
    data_nan_process,
    data_enc_process,
    num_enc_process,
    data_norm_process,
    data_label_process,
    data_loader_process,
    get_categories
)


class Method(object, metaclass=abc.ABCMeta):
    def __init__(self, args, is_regression):
        """
        :param args: argparse object
        :param is_regression: bool, whether the task is regression or not
        """
        self.args = args
        print(args.config)
        self.is_regression = is_regression
        self.D = None

        self.train_step = 0
        self.val_count = 0
        self.continue_training = True
        self.timer = Timer()
        self._in_memory_model_states = {}

        self.trlog = {}
        self.trlog['args'] = vars(args)
        self.trlog['train_loss'] = []
        self.trlog['best_epoch'] = 0
        if self.is_regression:
            self.trlog['best_res'] = 1e10
        else:
            self.trlog['best_res'] = 0 

        self.args.device = get_device()


    def reset_stats_withconfig(self, config):
        """
        Reset the training statistics with a new configuration.

        :param config: dict, new configuration
        """
        set_seeds(self.args.seed)
        self.train_step = 0
        self.val_count = 0
        self.continue_training = True
        self.timer = Timer()
        self._in_memory_model_states = {}
        self.config = self.args.config = config
        
        # train statistics
        self.trlog = {}
        self.trlog['args'] = vars(self.args)
        self.trlog['train_loss'] = []
        self.trlog['best_epoch'] = 0
        if self.is_regression:
            self.trlog['best_res'] = 1e10
        else:
            self.trlog['best_res'] = 0


    def resolve_sample_size(self):
        """
        Resolve the effective training-row cap for this method.

        An explicit ``config['general']['sample_size']`` takes precedence as a
        per-run override; otherwise the method's ``train_row_limit`` from the
        method registry applies (the single source of truth for row limits).
        Returns None when neither is set (no cap).
        """
        general = self.args.config.get('general', {}) or {}
        sample_size = general.get('sample_size')
        if sample_size is not None:
            return sample_size
        from TALENT.model.method_registry import get_method_spec
        try:
            return get_method_spec(self.args.model_type).train_row_limit
        except (KeyError, AttributeError):
            return None


    def subsample_train_rows(self, X, y):
        """
        Cap the training rows at ``resolve_sample_size()`` rows.

        Classification subsamples stratified by label to keep class
        proportions; regression takes a uniform random subset. Both are
        seeded with ``args.seed`` for reproducibility. Returns (X, y)
        unchanged when no cap applies.
        """
        sample_size = self.resolve_sample_size()
        if sample_size is None or X.shape[0] <= sample_size:
            return X, y
        if not self.is_regression:
            from sklearn.model_selection import train_test_split
            X, _, y, _ = train_test_split(
                X, y,
                train_size=sample_size,
                stratify=y,
                random_state=self.args.seed,
            )
        else:
            rng = np.random.RandomState(self.args.seed)
            idx = rng.choice(X.shape[0], size=sample_size, replace=False)
            X = X[idx]
            y = y[idx]
        return X, y


    def data_format(self, is_train = True, N = None, C = None, y = None):
        """
        Format the data for training or testing.

        :param is_train: bool, whether the data is for training or testing
        :param N: dict, numerical data
        :param C: dict, categorical data
        :param y: dict, labels
        """
        if is_train:
            self.N, self.C, self.num_new_value, self.imputer, self.cat_new_value = data_nan_process(self.N, self.C, self.args.num_nan_policy, self.args.cat_nan_policy)
            self.y, self.y_info, self.label_encoder = data_label_process(self.y, self.is_regression)
            self.N,self.num_encoder = num_enc_process(self.N,num_policy = self.args.num_policy, n_bins = self.args.config['training']['n_bins'],y_train=self.y['train'],is_regression=self.is_regression)
            self.N, self.C, self.ord_encoder, self.mode_values, self.cat_encoder = data_enc_process(self.N, self.C, self.args.cat_policy, self.y['train'])
            self.N, self.normalizer = data_norm_process(self.N, self.args.normalization, self.args.seed)
            
            if self.is_regression:
                self.d_out = 1
            else:
                self.d_out = self.y_info['n_classes']
            self.d_in = 0 if self.N is None else self.N['train'].shape[1]
            self.categories = get_categories(self.C)
            self.N, self.C, self.y, self.train_loader, self.val_loader, self.criterion = data_loader_process(self.is_regression, (self.N, self.C), self.y, self.y_info, self.args.device, self.args.batch_size, is_train = True,is_float=self.args.use_float)
        else:
            N_test, C_test, _, _, _ = data_nan_process(N, C, self.args.num_nan_policy, self.args.cat_nan_policy, self.num_new_value, self.imputer, self.cat_new_value)
            y_test, _, _ = data_label_process(y, self.is_regression, self.y_info, self.label_encoder)
            N_test,_ = num_enc_process(N_test,num_policy=self.args.num_policy,n_bins = self.args.config['training']['n_bins'],y_train=None,encoder = self.num_encoder)
            N_test, C_test, _, _, _ = data_enc_process(N_test, C_test, self.args.cat_policy, None, self.ord_encoder, self.mode_values, self.cat_encoder)
            N_test, _ = data_norm_process(N_test, self.args.normalization, self.args.seed, self.normalizer)
            _, _, _, self.test_loader, _ =  data_loader_process(self.is_regression, (N_test, C_test), y_test, self.y_info, self.args.device, self.args.batch_size, is_train = False,is_float=self.args.use_float)                      
            if N_test is not None and C_test is not None:
                self.N_test,self.C_test = N_test['test'],C_test['test']
            elif N_test is None and C_test is not None:
                self.N_test,self.C_test = None,C_test['test']
            else:
                self.N_test,self.C_test = N_test['test'],None
            self.y_test = y_test['test']
    
    
    def fit(self, data, info, train = True, config = None):
        """
        Fit the method to the data.

        :param data: tuple, (N, C, y)
        :param info: dict, information about the data
        :param train: bool, whether to train the method
        :param config: dict, configuration for the method
        """
        # if the method already fit the dataset, skip these steps (such as the hyper-tune process)
        N, C, y = data
        self.D = Dataset(N, C, y, info)
        self.N, self.C, self.y = self.D.N, self.D.C, self.D.y
        self.is_binclass, self.is_multiclass, self.is_regression = self.D.is_binclass, self.D.is_multiclass, self.D.is_regression
        self.n_num_features, self.n_cat_features = self.D.n_num_features, self.D.n_cat_features
        if config is not None:
            self.reset_stats_withconfig(config)
        self.data_format(is_train = True)
        self.construct_model()
        self._initialize_learned_alpha_parameters()
        self.optimizer = self._make_optimizer()
        self.alpha_lr_scheduler = self._make_alpha_lr_scheduler()
        self._record_model_initial_diagnostics()
        # if not train, skip the training process. such as load the checkpoint and directly predict the results
        if not train:
            return

        time_cost = 0
        for epoch in range(self.args.max_epoch):
            tic = time.time()
            self.train_epoch(epoch)
            self._record_model_training_diagnostics(epoch)
            self.validate(epoch)
            if self.alpha_lr_scheduler is not None:
                self.alpha_lr_scheduler.step()
            elapsed = time.time() - tic
            time_cost += elapsed
            print(f'Epoch: {epoch}, Time cost: {elapsed}')
            if not self.continue_training:
                break
        self._save_or_retain_model('epoch-last')
        self.fit_time = time_cost

    def _initialize_learned_alpha_parameters(self):
        """Optionally replace constant alpha initialization with random draws."""
        training = self.args.config['training']
        distribution = training.get('alpha_init_distribution', 'constant')
        if distribution not in {'constant', 'uniform', 'normal'}:
            raise ValueError(
                'training.alpha_init_distribution must be one of: '
                'constant, uniform, normal'
            )
        if distribution == 'constant':
            return

        alpha_parameter_names = {
            'alpha_raw',
            'alpha_col_raw',
            'alpha_row_raw',
        }
        parameters = [
            parameter
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
            and name.rsplit('.', 1)[-1] in alpha_parameter_names
        ]
        if not parameters:
            raise ValueError(
                'random alpha initialization requires learned-alpha parameters'
            )

        alpha_min = float(self.model.alpha_min)
        alpha_max = float(self.model.alpha_max)
        if distribution == 'uniform':
            low = float(training.get('alpha_init_uniform_low', alpha_min))
            high = float(training.get('alpha_init_uniform_high', 2.0))
            if not math.isfinite(low) or not math.isfinite(high) or low >= high:
                raise ValueError(
                    'uniform alpha initialization requires finite low < high'
                )
            if low < alpha_min or high > alpha_max:
                raise ValueError(
                    'uniform alpha initialization must stay within alpha bounds'
                )
        else:
            mean = float(training.get('alpha_init_mean', 1.5))
            std = float(training.get('alpha_init_std', 0.1))
            if not math.isfinite(mean) or not alpha_min < mean < alpha_max:
                raise ValueError('normal alpha mean must lie inside alpha bounds')
            if not math.isfinite(std) or std <= 0:
                raise ValueError('normal alpha std must be finite and positive')

        generators = {}

        def alpha_generator(parameter):
            device = parameter.device
            key = str(device)
            if key not in generators:
                generators[key] = torch.Generator(device=device).manual_seed(
                    int(getattr(self.args, 'seed', 0))
                )
            return generators[key]

        with torch.no_grad():
            for parameter in parameters:
                if distribution == 'uniform':
                    alpha = torch.empty_like(parameter).uniform_(
                        low,
                        high,
                        generator=alpha_generator(parameter),
                    )
                else:
                    alpha = torch.empty_like(parameter).normal_(
                        mean,
                        std,
                        generator=alpha_generator(parameter),
                    )
                epsilon = torch.finfo(parameter.dtype).eps
                probability = ((alpha - alpha_min) / (alpha_max - alpha_min)).clamp(
                    min=epsilon,
                    max=1.0 - epsilon,
                )
                parameter.copy_(torch.logit(probability))

    def _make_optimizer(self):
        """Build AdamW, optionally giving learned Entmax alpha its own LR."""
        training = self.args.config['training']
        learning_rate = float(training['lr'])
        weight_decay = float(training['weight_decay'])
        alpha_lr_multiplier = float(training.get('alpha_lr_multiplier', 1.0))
        configured_alpha_lr = training.get('alpha_lr')
        alpha_weight_decay = float(
            training.get('alpha_weight_decay', weight_decay)
        )
        if not math.isfinite(alpha_lr_multiplier) or alpha_lr_multiplier <= 0:
            raise ValueError('training.alpha_lr_multiplier must be finite and positive')
        if not math.isfinite(alpha_weight_decay) or alpha_weight_decay < 0:
            raise ValueError(
                'training.alpha_weight_decay must be finite and non-negative'
            )
        if configured_alpha_lr is not None:
            alpha_learning_rate = float(configured_alpha_lr)
            if not math.isfinite(alpha_learning_rate) or alpha_learning_rate <= 0:
                raise ValueError('training.alpha_lr must be finite and positive')
            if alpha_lr_multiplier != 1.0:
                raise ValueError(
                    'configure only one of training.alpha_lr and '
                    'training.alpha_lr_multiplier'
                )
        else:
            alpha_learning_rate = learning_rate * alpha_lr_multiplier

        alpha_parameter_names = {
            'alpha_raw',
            'alpha_col_raw',
            'alpha_row_raw',
        }
        regular_parameters = []
        alpha_parameters = []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.rsplit('.', 1)[-1] in alpha_parameter_names:
                alpha_parameters.append(parameter)
            else:
                regular_parameters.append(parameter)

        if not alpha_parameters:
            return torch.optim.AdamW(
                regular_parameters,
                lr=learning_rate,
                weight_decay=weight_decay,
            )
        return torch.optim.AdamW(
            [
                {
                    'params': regular_parameters,
                    'lr': learning_rate,
                    'weight_decay': weight_decay,
                },
                {
                    'params': alpha_parameters,
                    'lr': alpha_learning_rate,
                    'weight_decay': alpha_weight_decay,
                    'group_name': 'learned_alpha',
                },
            ]
        )

    def _make_alpha_lr_scheduler(self):
        """Build an optional epoch-wise scheduler for only the alpha group."""
        training = self.args.config['training']
        scheduler_name = training.get('alpha_lr_scheduler', 'none')
        if scheduler_name not in {'none', 'cosine'}:
            raise ValueError(
                "training.alpha_lr_scheduler must be one of: none, cosine"
            )
        alpha_group_index = next(
            (
                index
                for index, group in enumerate(self.optimizer.param_groups)
                if group.get('group_name') == 'learned_alpha'
            ),
            None,
        )
        if scheduler_name == 'none' or alpha_group_index is None:
            return None

        alpha_lr = float(self.optimizer.param_groups[alpha_group_index]['lr'])
        alpha_lr_min = float(training.get('alpha_lr_min', 0.0))
        if not math.isfinite(alpha_lr_min) or alpha_lr_min < 0:
            raise ValueError('training.alpha_lr_min must be finite and non-negative')
        if alpha_lr_min > alpha_lr:
            raise ValueError('training.alpha_lr_min cannot exceed the initial alpha LR')
        total_epochs = max(1, int(self.args.max_epoch))
        minimum_ratio = alpha_lr_min / alpha_lr

        def alpha_factor(epoch):
            progress = min(max(epoch, 0), total_epochs) / total_epochs
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return minimum_ratio + (1.0 - minimum_ratio) * cosine

        lambdas = [
            alpha_factor if index == alpha_group_index else (lambda epoch: 1.0)
            for index in range(len(self.optimizer.param_groups))
        ]
        return torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambdas,
        )

    def _save_or_retain_model(self, model_name):
        """Persist model weights or retain a CPU copy for this process only."""
        state_dict = self.model.state_dict()
        if getattr(self.args, 'save_checkpoints', True):
            torch.save(
                dict(params=state_dict),
                osp.join(
                    self.args.save_path,
                    '{}-{}.pth'.format(model_name, str(self.args.seed)),
                ),
            )
            return
        if model_name != getattr(self.args, 'evaluate_option', 'best-val'):
            return
        self._in_memory_model_states[model_name] = {
            name: value.detach().cpu().clone()
            if torch.is_tensor(value)
            else copy.deepcopy(value)
            for name, value in state_dict.items()
        }

    def _load_saved_or_retained_model(self, model_name):
        """Load weights from disk, or from RAM when checkpoint saving is off."""
        if getattr(self.args, 'save_checkpoints', True):
            state_dict = torch.load(
                osp.join(
                    self.args.save_path,
                    '{}-{}.pth'.format(model_name, str(self.args.seed)),
                )
            )['params']
        else:
            try:
                state_dict = self._in_memory_model_states[model_name]
            except KeyError as exc:
                raise RuntimeError(
                    'No in-memory {} model state is available'.format(model_name)
                ) from exc
        self.model.load_state_dict(state_dict)

    def _record_model_training_diagnostics(self, epoch):
        """Record lightweight model diagnostics without changing training loops."""
        get_alpha_values = getattr(self.model, 'get_alpha_values', None)
        if get_alpha_values is None:
            return
        alpha_values = get_alpha_values()
        if alpha_values:
            self.trlog.setdefault('attention_alpha', []).append(
                {'epoch': epoch, **alpha_values}
            )
            alpha_group = next(
                (
                    group
                    for group in self.optimizer.param_groups
                    if group.get('group_name') == 'learned_alpha'
                ),
                None,
            )
            if alpha_group is not None:
                self.trlog.setdefault('attention_alpha_lr', []).append(
                    {'epoch': epoch, 'lr': alpha_group['lr']}
                )

    def _record_model_initial_diagnostics(self):
        get_alpha_values = getattr(self.model, 'get_alpha_values', None)
        if get_alpha_values is None:
            return
        alpha_values = get_alpha_values()
        if alpha_values:
            self.trlog['attention_alpha_initial'] = dict(alpha_values)


    def predict(self, data, info, model_name):
        """
        Predict the results of the data.

        :param data: tuple, (N, C, y)
        :param info: dict, information about the data
        :param model_name: str, name of the model
        :return: tuple, (loss, metric, metric_name, predictions)
        """
        N, C, y = data
        self._load_saved_or_retained_model(model_name)
        print('best epoch {}, best val res={:.4f}'.format(self.trlog['best_epoch'], self.trlog['best_res']))
        
        ## Evaluation Stage
        self.model.eval()
        self.data_format(False, N, C, y)
        
        tic = time.time()
        test_logit, test_label = [], []
        with torch.no_grad():
            for i, (X, y) in tqdm(enumerate(self.test_loader)):
                if self.N is not None and self.C is not None:
                    X_num, X_cat = X[0], X[1]
                elif self.C is not None and self.N is None:
                    X_num, X_cat = None, X
                else:
                    X_num, X_cat = X, None  
                        
                pred = self.model(X_num, X_cat)

                test_logit.append(pred)
                test_label.append(y)
        
        self.predict_time = time.time() - tic
        
        test_logit = torch.cat(test_logit, 0)
        test_label = torch.cat(test_label, 0)
        
        vl = self.criterion(test_logit, test_label).item()     
        vres, metric_name = self.metric(test_logit, test_label, self.y_info)

        # Denormalize regression predictions back to original scale for return value
        if self.is_regression and self.y_info.get('policy') == 'mean_std':
            test_logit = test_logit * self.y_info['std'] + self.y_info['mean']

        print('Test: loss={:.4f}'.format(vl))
        for name, res in zip(metric_name, vres):
            print('[{}]={:.4f}'.format(name, res))
        
        return vl, vres, metric_name, test_logit


    def train_epoch(self, epoch):
        """
        Train the model for one epoch.

        :param epoch: int, the current epoch
        """
        self.model.train()
        tl = Averager()
        for i, (X, y) in enumerate(self.train_loader, 1):
            self.train_step = self.train_step + 1
            if self.N is not None and self.C is not None:
                X_num, X_cat = X[0], X[1]
            elif self.C is not None and self.N is None:
                X_num, X_cat = None, X
            else:
                X_num, X_cat = X, None

            loss = self.criterion(self.model(X_num, X_cat), y)

            tl.add(loss.item())
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            if (i-1) % 50 == 0 or i == len(self.train_loader):
                print('epoch {}, train {}/{}, loss={:.4f} lr={:.4g}'.format(
                    epoch, i, len(self.train_loader), loss.item(), self.optimizer.param_groups[0]['lr']))
            del loss
        tl = tl.item()
        self.trlog['train_loss'].append(tl)    


    def validate(self, epoch):
        """
        Validate the model.

        :param epoch: int, the current epoch
        """
        print('best epoch {}, best val res={:.4f}'.format(
            self.trlog['best_epoch'], 
            self.trlog['best_res']))
        
        ## Evaluation Stage
        self.model.eval()
        test_logit, test_label = [], []
        with torch.no_grad():
            for i, (X, y) in tqdm(enumerate(self.val_loader)):
                if self.N is not None and self.C is not None:
                    X_num, X_cat = X[0], X[1]
                elif self.C is not None and self.N is None:
                    X_num, X_cat = None, X
                else:
                    X_num, X_cat = X, None                            

                pred = self.model(X_num, X_cat)

                test_logit.append(pred)
                test_label.append(y)
                
        test_logit = torch.cat(test_logit, 0)
        test_label = torch.cat(test_label, 0)
        
        vl = self.criterion(test_logit, test_label).item()   

        if self.is_regression:
            task_type = 'regression'
            measure = np.less_equal
        else:
            task_type = 'classification'
            measure = np.greater_equal

        vres, metric_name = self.metric(test_logit, test_label, self.y_info)

        print('epoch {}, val, loss={:.4f} {} result={:.4f}'.format(epoch, vl, task_type, vres[0]))
        from TALENT.model.lib.tuning_metric import select_objective
        _score, _higher = select_objective(vres, metric_name, self.args, self.is_regression)
        self.trlog.setdefault('validation', []).append({
            'epoch': epoch,
            'loss': float(vl),
            'metrics': {
                name: float(value) for name, value in zip(metric_name, vres)
            },
            'selection_score': float(_score),
        })
        measure = np.greater_equal if _higher else np.less_equal
        if measure(_score, self.trlog['best_res']) or epoch == 0:
            self.trlog['best_res'] = _score
            self.trlog['best_epoch'] = epoch
            self._save_or_retain_model('best-val')
            self.val_count = 0
        else:
            self.val_count += 1
            if self.val_count > 20:
                self.continue_training = False
        torch.save(self.trlog, osp.join(self.args.save_path, 'trlog'))   


    def metric(self, predictions, labels, y_info, threshold=None):
        """
        Compute the evaluation metric.

        :param predictions: np.ndarray, predictions
        :param labels: np.ndarray, labels
        :param y_info: dict, information about the labels
        :param threshold: float or None. If given **and** the task is binary
            classification, use ``predictions[:, 1] >= threshold`` for the
            hard-prediction metrics (Accuracy, Avg_Recall, Avg_Precision,
            F1). Threshold-independent metrics (LogLoss, AUC, Brier, ECE)
            are not affected. Silently ignored for regression/multiclass.
        :return: tuple, (metric, metric_name). For classification, the
            tuple includes Brier and ECE in addition to the existing
            metrics; they are appended at the end so positional access of
            existing fields is preserved.
        """
        if not isinstance(labels, np.ndarray):
            labels = labels.cpu().numpy()
        if not isinstance(predictions, np.ndarray):
            predictions = predictions.cpu().numpy()
        if self.is_regression:
            mae = skm.mean_absolute_error(labels, predictions)
            rmse = skm.mean_squared_error(labels, predictions) ** 0.5
            r2 = skm.r2_score(labels, predictions)
            if y_info['policy'] == 'mean_std':
                mae *= y_info['std']
                rmse *= y_info['std']
            return (mae, r2, rmse), ("MAE", "R2", "RMSE")
        elif self.is_binclass:
            # If not already in [0,1] summing to 1, convert.
            predictions = check_softmax(predictions)
            # Hard predictions: prefer the user-supplied threshold; else argmax.
            if threshold is not None:
                hard_preds = (predictions[:, 1] >= threshold).astype(int)
            else:
                hard_preds = predictions.argmax(axis=-1)
            accuracy = skm.accuracy_score(labels, hard_preds)
            avg_recall = skm.balanced_accuracy_score(labels, hard_preds)
            avg_precision = skm.precision_score(labels, hard_preds, average='macro', zero_division=0)
            f1_score = skm.f1_score(labels, hard_preds, average='binary')
            log_loss = skm.log_loss(labels, predictions, labels=y_info['classes'])
            auc = skm.roc_auc_score(labels, predictions[:, 1], labels=y_info['classes']) if len(np.unique(labels)) == 2 else float("nan")
            # Calibration metrics (threshold-independent).
            from TALENT.model.lib.calibration import brier_score, expected_calibration_error
            brier = brier_score(labels, predictions)
            ece = expected_calibration_error(labels, predictions)
            return (
                (accuracy, avg_recall, avg_precision, f1_score, log_loss, auc, brier, ece),
                ("Accuracy", "Avg_Recall", "Avg_Precision", "F1", "LogLoss", "AUC", "Brier", "ECE"),
            )
        elif self.is_multiclass:
            # if not softmax, convert to probabilities
            predictions = check_softmax(predictions)
            hard_preds = predictions.argmax(axis=-1)
            accuracy = skm.accuracy_score(labels, hard_preds)
            avg_recall = skm.balanced_accuracy_score(labels, hard_preds)
            avg_precision = skm.precision_score(labels, hard_preds, average='macro', zero_division=0)
            f1_score = skm.f1_score(labels, hard_preds, average='macro')
            log_loss = skm.log_loss(labels, predictions, labels=y_info['classes'])

            present_classes = np.unique(labels)
            if len(present_classes) < 2:
                auc = float("nan")
            else:
                labels_bin = label_binarize(labels, classes=y_info['classes'])
                class_indices = [i for i, c in enumerate(y_info['classes']) if c in present_classes]
                preds_sliced = predictions[:, class_indices]
                labels_bin = labels_bin[:, class_indices]
                auc = skm.roc_auc_score(labels_bin, preds_sliced, labels=present_classes, average='macro', multi_class='ovr')

            # Calibration metrics (use full-class probability vector).
            from TALENT.model.lib.calibration import brier_score, expected_calibration_error
            brier = brier_score(labels, predictions)
            ece = expected_calibration_error(labels, predictions)

            return (
                (accuracy, avg_recall, avg_precision, f1_score, log_loss, auc, brier, ece),
                ("Accuracy", "Avg_Recall", "Avg_Precision", "F1", "LogLoss", "AUC", "Brier", "ECE"),
            )
        else:
            raise ValueError("Unknown tabular task type")

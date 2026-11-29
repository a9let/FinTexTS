import argparse
import hashlib
import os
import random
import json
import time
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml
from forecasting_task.models.GroupText import (
    TextModel, TEXT_GROUPS, mlp_structure, validate_initial_group_weights,
    validate_fixed_uniform_weights, build_text_model,
)
from forecasting_task.models.DLinear import Model as DLinear
from forecasting_task.models.PatchTST import Model as PatchTST
from forecasting_task.models.Informer import Model as Informer
from forecasting_task.models.Autoformer import Model as Autoformer
from forecasting_task.models.iTransformer import Model as iTransformer

from forecasting_task.models.Reformer import Model as Reformer
from forecasting_task.models.Crossformer import Model as Crossformer
from forecasting_task.models.Transformer import Model as Transformer
from forecasting_task.models.FiLM import Model as FiLM
from forecasting_task.models.Nonstationary_Transformer import Model as Nonstationary_Transformer
from forecasting_task.models.TSMixer import Model as TSMixer
from forecasting_task.models.TiDE import Model as TiDE

from forecasting_task.data_provider.dataset import get_dataset_dataloader

def _parse_used_col_prefixes(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [v.strip() for v in value.split(",") if v.strip()]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="forecasting_task runner")
    parser.add_argument("--save_window_io", action="store_true",
                        help="Save selected-checkpoint normalized validation/test windows and dates")
    parser.add_argument("--task_name", default="short_term_forecast")
    parser.add_argument("--seq_len", type=int, default=64)
    parser.add_argument("--pred_len", type=int, default=3)
    parser.add_argument("--label_len", type=int, default=16)
    
    
    parser.add_argument(
        "--used_col_prefixes",
        type=_parse_used_col_prefixes,
        default=list(TEXT_GROUPS),
        help="Comma-separated list, e.g. macro,sector,targetCompany,relatedCompany",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--root_path", type=str, default="data/")
    parser.add_argument("--data_path", default="fintexts/NVDA.parquet")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--model_type", type=str, default="PatchTST")
    parser.add_argument("--moving_avg", type=int, default=25)
    parser.add_argument("--patch_len", type=int, default=8)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--e_layers", type=int, default=2)
    parser.add_argument("--d_ff", type=int, default=64)
    
    parser.add_argument("--text_hidden_size", type=int, default=64)
    parser.add_argument("--text_num_layers", type=int, default=1)
    parser.add_argument("--text_weight", type=float, default=0.1)
    parser.add_argument("--fusion_mode", choices=["blend", "residual"], default="blend")
    parser.add_argument("--group_weight_mode", choices=["learnable", "fixed_uniform"], default=None)
    parser.add_argument("--group_gate", choices=["static", "context_novelty", "context_no_novelty", "context_price_only"], default=None,
                        help="Separate fixed-alpha=0.1 anchored group-gating experiment")
    parser.add_argument("--text_family", choices=["han", "huang", "tlstm", "last", "memto_group", "titans_linear_group", "xtime_group", "mean_price_grid"], default=None)
    parser.add_argument("--family_hidden_size", type=int, choices=[8, 16, 32], default=32)
    parser.add_argument("--text_window", type=int, default=20)
    parser.add_argument("--price_gate_lags", default=None, help="Ordered comma-separated OHLC lags for mean_price_grid")
    parser.add_argument("--group_weight_condition", choices=["price_only", "uniform", "learnable_constant"], default="price_only")
    parser.add_argument("--kd_beta", type=float, choices=[0., .5], default=0.)
    parser.add_argument("--memory_cache", default=None)
    parser.add_argument("--memory_progress", default=None)
    parser.add_argument("--memory_stage", choices=["final", "normal"], default="final")
    parser.add_argument("--memory_smoke", action="store_true")
    parser.add_argument("--code_commit", default=os.environ.get("CODE_COMMIT"))
    parser.add_argument("--huang_hidden_size", type=int, default=32)
    parser.add_argument("--huang_recurrent_steps", type=int, default=20)
    parser.add_argument("--huang_attention_lookback", type=int, default=10)
    parser.add_argument("--text_temporal_pool", choices=["last", "group_gru_attention", "group_han_temporal", "group_han_uniform",
                        "last_matched", "han_h32_linear", "han_h16_linear", "han_h32_mlp", "last_han_h32_residual",
                        "huang_recurrent_query", "huang_constant_query", "huang_recurrent_replace", "group_gate_experiment"], default="last")
    parser.add_argument(
        "--initial_group_weights", type=float, nargs="+", default=None,
        help="Positive weights summing to 1, in --used_col_prefixes order; default: uniform",
    )
    
    parser.add_argument("--activation", type=str, default="relu")
    parser.add_argument("--factor", type=int, default=1)
    parser.add_argument("--output_attention", type=bool, default=False)
    parser.add_argument("--embed", type=str, default="timeF")
    parser.add_argument("--freq", type=str, default="d")
    parser.add_argument("--distil", type=bool, default=True)
    
    parser.add_argument("--num_epoch", type=int, default=10)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--logdir",
        type=str,
        default="logs/tmp_test",
    )
    
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    
    args = parser.parse_args(argv)
    if not args.save_window_io:
        del args.save_window_io
    elif args.text_family != "mean_price_grid":
        parser.error("--save_window_io requires mean_price_grid")
    if args.text_family == "mean_price_grid":
        from forecasting_task.models.GroupText import validate_price_lags
        try:
            supplied = "1,5" if args.price_gate_lags is None else args.price_gate_lags
            args.price_gate_lags = list(validate_price_lags([int(lag) for lag in supplied.split(",")], args.seq_len))
        except ValueError as error:
            parser.error(f"Invalid --price_gate_lags: {error}")
        if not (1 <= args.text_window <= args.seq_len or (args.seq_len, args.text_window) == (64, 80)):
            parser.error("--text_window must fit seq_len, or use 80 text rows with seq_len=64")
        if args.family_hidden_size != 32:
            parser.error("mean_price_grid uses the default family_hidden_size")
        if args.group_weight_condition == "uniform":
            args.group_coefficient_mode = "fixed_uniform"
            args.price_gate_lags_role = "unused_uniform_compatibility"
            args.fixed_group_coefficients = dict.fromkeys(TEXT_GROUPS,.2)
        elif args.group_weight_condition == "learnable_constant":
            args.group_coefficient_mode = "learnable_constant"
            args.price_gate_lags_role = "unused_constant_compatibility"
            args.initial_group_logits = dict.fromkeys(TEXT_GROUPS,0.)
            args.initial_constant_group_weights = dict.fromkeys(TEXT_GROUPS,.2)
    else:
        if args.price_gate_lags is not None or args.text_window not in (5,20):
            parser.error("Custom text windows and price gate lags require mean_price_grid")
        del args.price_gate_lags
    if args.text_family in ("memto_group", "xtime_group") and not args.memory_cache:
        parser.error("--memory_cache is required for phased experiments")
    if args.memory_progress and args.text_family not in ("memto_group", "titans_linear_group", "xtime_group"):
        parser.error("--memory_progress is reserved for memory families")
    if args.memory_stage == "normal" and (args.text_family != "xtime_group" or args.kd_beta):
        parser.error("The normal phase is shared by xTime beta values and runs with beta=0")
    if args.kd_beta and args.text_family != "xtime_group":
        parser.error("--kd_beta requires xtime_group")
    if args.text_family == "xtime_group" and args.memory_stage == "final" and args.num_epoch != 1:
        parser.error("Use --num_epoch 1 for xTime final evaluation after its staged training")
    if args.text_family is not None:
        if args.text_temporal_pool not in ('last', 'group_gate_experiment') or args.group_gate not in (None, 'context_price_only'):
            parser.error('--text_family cannot override an existing architecture or gate condition')
        if args.text_family == 'last' and (args.family_hidden_size != 32 or args.text_window != 20):
            parser.error('last controls use the default placeholders H=32/window=20 and read only the last row')
        args.text_temporal_pool = "group_gate_experiment"
        args.group_gate = "context_price_only"
        if (args.text_family != "mean_price_grid"
                and args.seq_len < args.text_window + (10 if args.text_family == "huang" else 0)):
            parser.error("Text history exceeds the price input window")
    elif args.group_weight_condition != 'price_only' or args.family_hidden_size != 32 or args.text_window != 20:
        parser.error('Family parameters require --text_family')
    from forecasting_task.models.GroupHuangQuery import HUANG_ALL_MODES, HUANG_DEFAULTS, huang_options
    try:
        huang_parameters = huang_options(vars(args))
    except ValueError as error:
        parser.error(str(error))
    if args.text_temporal_pool in HUANG_ALL_MODES:
        if args.group_gate != "context_price_only" or args.seq_len < args.huang_recurrent_steps + args.huang_attention_lookback:
            parser.error("Huang requires context_price_only and recurrent_steps + attention_lookback <= seq_len")
    elif huang_parameters != HUANG_DEFAULTS:
        parser.error("Nondefault --huang_* parameters require a Huang query mode")
    if (args.text_family != "mean_price_grid" and args.text_temporal_pool not in ("last", "last_matched", *HUANG_ALL_MODES)
            and (args.group_gate != "context_price_only" or args.seq_len < 20)):
        parser.error("temporal text modes require context_price_only and seq_len>=20")
    if args.text_temporal_pool == "last_matched" and args.group_gate != "context_price_only":
        parser.error("last_matched requires context_price_only")
    if args.group_weight_mode is None:
        args.group_weight_mode = "fixed_uniform" if args.group_gate else "learnable"
    if args.group_gate:
        if (args.model_type.lower() != "film" or args.text_weight != 0.1 or args.fusion_mode != "blend"
                or args.group_weight_mode != "fixed_uniform"):
            parser.error("--group_gate requires FiLM, alpha=0.1, blend and fixed_uniform")
        if args.text_family != "mean_price_grid" and args.seq_len < 6:
            parser.error("--group_gate requires seq_len>=6")
        if not args.code_commit:
            try:
                args.code_commit = subprocess.check_output(
                    ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "--verify", "HEAD"],
                    text=True, stderr=subprocess.DEVNULL,
                ).strip()
            except (OSError, subprocess.CalledProcessError):
                parser.error("Pass --code_commit or CODE_COMMIT when Git is unavailable")
        if len(args.code_commit) not in (40, 64) or any(c not in "0123456789abcdefABCDEF" for c in args.code_commit):
            parser.error("--code_commit must be a full hexadecimal Git SHA")
        from forecasting_task.data_provider.context_novelty import NOVELTY_POLICY
        args.novelty_policy = NOVELTY_POLICY.copy()
        args.fixed_alpha = 0.1
        args.text_weight_mode = "fixed"
        args.gate_structure = ({"type": "Linear", "in_features": 18, "out_features": 5,
                                "parameters": 95, "initialization": "zeros"}
                               if args.group_gate != "static" else None)
        args.sampling_policy = "independent_train_generator"
    if not 0 < args.text_weight < 1:
        parser.error("--text_weight must satisfy 0 < text_weight < 1")
    if args.text_num_layers < 1 or args.text_hidden_size < 1 or args.pred_len < 1:
        parser.error("--text_num_layers, --text_hidden_size and --pred_len must be positive")
    if (not args.used_col_prefixes or len(set(args.used_col_prefixes)) != len(args.used_col_prefixes)
            or not set(args.used_col_prefixes).issubset(TEXT_GROUPS)):
        parser.error("--used_col_prefixes must contain unique names from " + ",".join(TEXT_GROUPS))
    if args.num_epoch < 1:
        parser.error("--num_epoch must be positive")
    try:
        args.initial_group_weights = validate_initial_group_weights(
            args.initial_group_weights, len(args.used_col_prefixes)
        )
        if args.group_weight_mode == "fixed_uniform":
            if tuple(args.used_col_prefixes) != TEXT_GROUPS or args.text_num_layers != 1:
                parser.error("fixed_uniform requires all five groups in order and --text_num_layers 1")
            validate_fixed_uniform_weights(args.initial_group_weights, len(TEXT_GROUPS))
    except ValueError as error:
        parser.error(str(error))
    args.text_model_config = {
        "hidden_size": args.text_hidden_size,
        "pred_len": args.pred_len,
        "num_layers": args.text_num_layers,
        "used_col_prefixes": list(args.used_col_prefixes),
        "initial_text_weight": args.text_weight,
        "fusion_mode": args.fusion_mode,
        "initial_group_weights": args.initial_group_weights.copy(),
    }
    if args.group_gate:
        args.text_model_config["group_gate"] = args.group_gate
        if args.group_gate == "context_price_only":
            from forecasting_task.models.GroupGRUAttention import temporal_structure
            parameters = huang_parameters if args.text_temporal_pool in HUANG_ALL_MODES else {}
            if args.text_family is not None:
                from forecasting_task.models.GroupGateExperiment import experiment_structure
                parameters = dict(text_family=args.text_family, family_hidden_size=args.family_hidden_size,
                                  text_window=args.text_window, group_weight_condition=args.group_weight_condition)
                if args.text_family == "mean_price_grid":
                    parameters["price_gate_lags"] = args.price_gate_lags
                    gate_width = 4 * len(args.price_gate_lags) + 10
                    args.gate_structure.update(in_features=gate_width, parameters=(gate_width+1)*5)
                args.temporal_pool_structure = experiment_structure(
                    args.text_family, args.family_hidden_size, args.text_window,
                    args.group_weight_condition, args.pred_len, args.kd_beta,
                    **{key: parameters[key] for key in ("price_gate_lags",) if key in parameters})
                if args.text_family in ("memto_group", "titans_linear_group", "xtime_group"):
                    parameters["kd_beta"] = args.kd_beta
                if args.group_weight_condition == "uniform":
                    args.gate_structure = None
                elif args.group_weight_condition == "learnable_constant":
                    args.gate_structure = dict(type="ConstantGroupLogits", parameters=5,
                                               initialization="zeros", input_features=0)
            else:
                args.temporal_pool_structure = temporal_structure(args.text_temporal_pool, args.pred_len, **parameters)
            args.text_model_config.update(text_temporal_pool=args.text_temporal_pool,
                                          temporal_pool_structure=args.temporal_pool_structure, **parameters)
        if args.group_gate != "static":
            args.group_weight_mode = args.group_gate
    args.text_mlp_structure = mlp_structure(args.text_hidden_size, args.pred_len, args.text_num_layers)
    if args.group_gate == "context_price_only" and "head_structure" in args.temporal_pool_structure:
        args.text_mlp_structure = args.temporal_pool_structure["head_structure"]
    args.enc_in = 4
    args.dec_in = 4
    args.c_out = 4
    args.d_layers = args.e_layers
    args.p_hidden_dims = [128,128]
    args.p_hidden_layers = 2
    if os.path.isdir(args.logdir) and os.listdir(args.logdir):
        raise FileExistsError(
            f"Output directory is not empty: {args.logdir}. "
            "Choose a new --logdir."
    )
    os.makedirs(args.logdir, exist_ok=True)
    
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _prepare_batch(batch, device, pred_len, label_len):
    seq_price_x, seq_price_y, seq_text_x, seq_x_mark, seq_y_mark, _ = batch[:6]
    seq_price_x = seq_price_x.float().to(device)
    seq_price_y = seq_price_y.float().to(device)
    seq_text_x = seq_text_x.float().to(device)
    seq_x_mark = seq_x_mark.float().to(device)
    seq_y_mark = seq_y_mark.float().to(device)

    dec_inp = torch.zeros_like(seq_price_y[:, -pred_len:, :]).float().to(device)
    dec_inp = torch.cat([seq_price_y[:, :label_len, :], dec_inp], dim=1).float().to(device)
    ground_truth = seq_price_y[:, -pred_len:, :]
    return seq_price_x, seq_text_x, seq_x_mark, seq_y_mark, dec_inp, ground_truth


def _inverse_transform_batch(dataset, tensor):
    array = tensor.detach().cpu().numpy()
    batch, length, channels = array.shape
    flat = array.reshape(-1, channels)
    inv = dataset.inverse_transform(flat)
    return inv.reshape(batch, length, channels)

def synchronize_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _configure_gate_sampling(loader, seed):
    generator = torch.Generator().manual_seed(seed)
    loader.generator = generator
    loader.sampler.generator = generator
    return generator

def _run_epoch(
    dataloader, dataset, model, text_model, args, device, optimizer=None, collect_io=False
):
    is_train = optimizer is not None
    group_gate = getattr(args, "group_gate", None)
    if group_gate:
        from forecasting_task.data_provider.context_novelty import gate_batch_inputs
    if is_train:
        model.train()
        text_model.train()
    else:
        model.eval()
        text_model.eval()

    mse_sum = 0.0
    mae_sum = 0.0
    count = 0
    input_chunks = []
    output_chunks = []
    gt_chunks = []
    batch_audit = hashlib.sha256() if is_train and group_gate == "context_price_only" else None
    audit_windows, audit_batches = 0, 0

    for batch in dataloader:
        if batch_audit is not None:
            indices = np.asarray(batch[5], dtype="<i8")
            batch_audit.update(np.asarray([len(indices)], dtype="<i8").tobytes())
            batch_audit.update(indices.tobytes())
            audit_windows += len(indices)
            audit_batches += 1
        seq_price_x, seq_text_x, seq_x_mark, seq_y_mark, dec_inp, ground_truth = _prepare_batch(
            batch, device, args.pred_len, args.label_len
        )

        if is_train:
            optimizer.zero_grad()

        output = model(seq_price_x, seq_x_mark, dec_inp, seq_y_mark)
        if group_gate:
            metadata = gate_batch_inputs(batch[6], seq_text_x, device,
                                         use_window=getattr(args, "text_temporal_pool", "last") != "last")
            output = text_model(output, seq_price_x[:, -1], seq_text_x[:, -1], price_window=seq_price_x, **metadata)
        else:
            output = text_model(output, seq_price_x[:, -1, :], seq_text_x[:, -1, :, :])

        mse_loss = torch.mean((output - ground_truth) ** 2)
        mae_loss = torch.mean(torch.abs(output - ground_truth))

        if is_train:
            mse_loss.backward()
            optimizer.step()

        if collect_io:
            input_chunks.append(seq_price_x.detach().cpu())
            output_chunks.append(output.detach().cpu())
            gt_chunks.append(ground_truth.detach().cpu())

        batch_size = output.shape[0]
        mse_sum += mse_loss.item() * batch_size
        mae_sum += mae_loss.item() * batch_size
        count += batch_size

    if batch_audit is not None:
        dataloader.fintexts_batch_order = {"sha256": batch_audit.hexdigest(), "windows": audit_windows,
                                           "batches": audit_batches, "batch_size": dataloader.batch_size,
                                           "drop_last": dataloader.drop_last}
    mse = mse_sum / max(count, 1)
    mae = mae_sum / max(count, 1)
    if collect_io:
        inputs = torch.cat(input_chunks, dim=0) if input_chunks else None
        outputs = torch.cat(output_chunks, dim=0) if output_chunks else None
        gts = torch.cat(gt_chunks, dim=0) if gt_chunks else None
        return mse, mae, inputs, outputs, gts
    return mse, mae


def main(argv=None):
    run_started = time.perf_counter()
    args = parse_args(argv)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader_factory = get_dataset_dataloader
    if args.group_gate:
        from forecasting_task.data_provider.context_novelty import get_context_novelty_dataloader
        loader_factory = get_context_novelty_dataloader
        if args.text_family is not None:
            from functools import partial
            loader_factory = partial(loader_factory, include_calendar_days=True)
            if args.text_family == "mean_price_grid" and args.text_window > args.seq_len:
                loader_factory = partial(loader_factory, extended_text_window=args.text_window)
    train_dataset, train_dataloader = loader_factory(
        seq_len=args.seq_len,
        label_len=args.label_len,
        pred_len=args.pred_len,
        flag="train",
        used_col_prefixes=args.used_col_prefixes,
        data_path=args.data_path,
        root_path=args.root_path,
        batch_size=args.batch_size,
    )
    val_dataset, val_dataloader = loader_factory(
        seq_len=args.seq_len,
        label_len=args.label_len,
        pred_len=args.pred_len,
        flag="val",
        used_col_prefixes=args.used_col_prefixes,
        data_path=args.data_path,
        root_path=args.root_path,
        batch_size=args.batch_size,
    )
    test_dataset, test_dataloader = loader_factory(
        seq_len=args.seq_len,
        label_len=args.label_len,
        pred_len=args.pred_len,
        flag="test",
        used_col_prefixes=args.used_col_prefixes,
        data_path=args.data_path,
        root_path=args.root_path,
        batch_size=args.batch_size,
    )
    train_generator = _configure_gate_sampling(train_dataloader, args.seed) if args.group_gate else None
    if args.group_gate == "context_price_only":
        from forecasting_task.window_evidence import window_evidence, SPLIT_POLICY
        args.split_policy = SPLIT_POLICY.copy()
        args.window_evidence = {"val": window_evidence(val_dataset), "test": window_evidence(test_dataset)}
        if args.text_family == "mean_price_grid" and args.text_window > args.seq_len:
            args.extended_text_evidence = {
                split: dataset.extended_text_evidence()
                for split, dataset in (("train", train_dataset), ("val", val_dataset), ("test", test_dataset))
            }
    if args.model_type.lower() == "dlinear":
        model = DLinear(args)
    elif args.model_type.lower() == "patchtst":
        model = PatchTST(args)
    elif args.model_type.lower() == "informer":
        model = Informer(args)
    elif args.model_type.lower() == "itransformer":
        model = iTransformer(args)
    elif args.model_type.lower() == "autoformer":
        model = Autoformer(args)
    elif args.model_type.lower() == "reformer":
        model = Reformer(args)
    elif args.model_type.lower() == "pyraformer":
        model = Pyraformer(args)
    elif args.model_type.lower() == "crossformer":
        model = Crossformer(args)
    elif args.model_type.lower() == "transformer":
        model = Transformer(args)
    elif args.model_type.lower() == "film":
        model = FiLM(args)
    elif args.model_type.lower() == "nonstationary_transformer":
        model = Nonstationary_Transformer(args)
    elif args.model_type.lower() == "fedformer":
        model = FEDformer(args)
    elif args.model_type.lower() == "timemixer":
        model = TimeMixer(args)
    elif args.model_type.lower() == "tsmixer":
        model = TSMixer(args)
    elif args.model_type.lower() == "tide":
        model = TiDE(args)
    elif args.model_type.lower() == "micn":
        model = MICN(args)
    else:
        raise ValueError(f"Invalid model type: {args.model_type}")
    model = model.to(device)
    
    text_model = build_text_model(args.text_model_config, args.group_weight_mode).to(device)
    if args.group_gate == "context_price_only":
        from forecasting_task.experiment_evidence import common_initialization, source_data_evidence, state_fingerprint
        args.common_initialization = common_initialization(model, text_model)
        args.temporal_initialization_sha256 = state_fingerprint(text_model.temporal_pool) if hasattr(text_model, "temporal_pool") else None
        args.source_data_evidence = source_data_evidence({"train": train_dataset, "val": val_dataset, "test": test_dataset})
        if args.text_family is not None:
            args.initial_prediction_evidence = None
            args.experiment_initialization = state_fingerprint(text_model.core, exclude_prefixes=("gate.",))
        from forecasting_task.models.HANHeadAblation import ABLATION_MODES, initial_prediction_evidence
        from forecasting_task.models.GroupHuangQuery import HUANG_ALL_MODES, HUANG_REPLACE, huang_options
        if args.text_temporal_pool in HUANG_ALL_MODES:
            args.huang_initialization = {g: state_fingerprint(module, exclude_prefixes=("query",))
                                         for g, module in text_model.temporal_pool.groups.items()}
            args.initial_prediction_evidence = (None if args.text_temporal_pool == HUANG_REPLACE else
                                                initial_prediction_evidence(model, text_model, val_dataset, args, device, _prepare_batch))
        if args.text_temporal_pool in ABLATION_MODES:
            args.head_ablation_initialization = {
                "encoder_input_projection_sha256": state_fingerprint(text_model.temporal_pool.projection) if hasattr(text_model, "temporal_pool") else None,
                "encoder_sha256": args.temporal_initialization_sha256}
            args.initial_prediction_evidence = (initial_prediction_evidence(model, text_model, val_dataset, args, device, _prepare_batch)
                                                if args.text_temporal_pool in ("last_matched", "last_han_h32_residual") else None)
    staged_order = None
    if args.text_family == "memto_group":
        from forecasting_task.memory_phases import prepare_memto
        args.memory_phases = prepare_memto(text_model, train_dataset, args, device)
        args.experiment_initialization = state_fingerprint(text_model.core, exclude_prefixes=("gate.",))
    if args.text_family == "xtime_group":
        from forecasting_task.memory_phases import prepare_xtime, train_classes
        if args.memory_stage == "final":
            args.memory_phases, staged_order = prepare_xtime(model,text_model,train_dataset,args,device,_prepare_batch)
        else:
            _, thresholds = train_classes(train_dataset)
            args.memory_phases = {"thresholds":thresholds}
    args.initial_text_alpha = text_model.get_alpha().detach().cpu().item()
    if args.group_weight_mode == "learnable":
        # Capture the effective softmax values before the optimizer can update G.
        args.initial_group_weights = text_model.get_group_weights().detach().cpu().tolist()
        args.initial_group_logits = text_model.G.detach().cpu().tolist()
    elif args.group_weight_mode == "fixed_uniform":
        args.fixed_group_coefficients = text_model.fixed_group_coefficients()
    # FiLM also records its fixed ratio on args during construction.
    with open(os.path.join(args.logdir, "args.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(vars(args), f, sort_keys=False)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(text_model.parameters()), lr=args.lr
    )

    best_val = float("inf")
    best_text_alpha = None
    best_group_weights = None
    best_test_mse = float("inf")
    best_test_mae = float("inf")
    best_test_inputs = None
    best_test_outputs = None
    patience_counter = 0

    history = []
    best_epoch = None
    history_path = os.path.join(args.logdir, "history.jsonl")
    first_epoch = 1
    best_io = None
    best_checkpoint = None
    resume_path = Path(args.memory_progress)/'supervised.pt' if args.memory_progress and staged_order is None else None
    if resume_path is not None:
        from forecasting_task.memory_phases import read_phase, save_phase
        signature = {key:value for key,value in vars(args).items() if key not in ('logdir','memory_phases')}
        saved = read_phase(resume_path,signature,'cpu')
        if saved:
            model.load_state_dict(saved['model'])
            text_model.load_state_dict(saved['text'])
            optimizer.load_state_dict(saved['optimizer'])
            train_generator.set_state(saved['generator'])
            torch.set_rng_state(saved['rng'])
            if device.type == 'cuda':
                torch.cuda.set_rng_state(saved['cuda_rng'],device)
            history, patience_counter = saved['history'], saved['patience']
            first_epoch = len(history)+1
            best_checkpoint, best_io = saved['best'], saved['best_io']
            best_checkpoint['args'] = vars(args).copy()
            best_epoch = best_checkpoint['epoch']
            best_record = best_checkpoint['metrics']
            best_val, best_test_mse, best_test_mae = (best_record[k] for k in ('val_mse','test_mse','test_mae'))
            best_text_alpha = best_record['text_alpha']
            best_test_inputs,best_test_outputs,best_test_gts,best_test_inputs_inv,best_test_outputs_inv,best_test_gts_inv = best_io
            with open(history_path,'x',encoding='utf-8') as handle:
                handle.writelines(json.dumps(record,allow_nan=False)+'\n' for record in history)
            torch.save(best_checkpoint,Path(args.logdir)/'best_checkpoint.pt')

    for epoch in range(first_epoch, args.num_epoch + 1):
        if first_epoch > 1 and patience_counter >= args.patience:
            break
        synchronize_device(device)
        started = time.perf_counter()

        if staged_order is None:
            train_mse, train_mae = _run_epoch(
                train_dataloader, train_dataset, model, text_model, args, device, optimizer=optimizer,
            )
        else:
            train_dataloader.fintexts_batch_order = staged_order
            with torch.no_grad():
                train_mse, train_mae = _run_epoch(train_dataloader, train_dataset, model, text_model, args, device)

        synchronize_device(device)
        train_seconds = time.perf_counter() - started

        with torch.no_grad():
            synchronize_device(device)
            started = time.perf_counter()

            val_mse, val_mae = _run_epoch(
                val_dataloader,
                val_dataset,
                model,
                text_model,
                args,
                device,
            )

            synchronize_device(device)
            val_seconds = time.perf_counter() - started

            started = time.perf_counter()

            test_mse, test_mae, test_inputs, test_outputs, test_gts = _run_epoch(
                test_dataloader,
                test_dataset,
                model,
                text_model,
                args,
                device,
                collect_io=True,
            )

            synchronize_device(device)
            test_seconds = time.perf_counter() - started

        record = {
            "epoch": epoch,
            "group_weight_mode": args.group_weight_mode,
            **text_model.fusion_state(),
            "train_mse": train_mse,
            "train_mae": train_mae,
            "val_mse": val_mse,
            "val_mae": val_mae,
            "test_mse": test_mse,
            "test_mae": test_mae,
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "test_seconds": test_seconds,
        }
        if args.group_gate:
            record["code_commit"] = args.code_commit
        if args.group_gate == "context_price_only":
            record["text_temporal_pool"] = args.text_temporal_pool
            record["train_batch_order"] = train_dataloader.fintexts_batch_order
        history.append(record)

        with open(history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")

        print(
            f"[Epoch {epoch}] "
            f"train_mse={train_mse:.6f} "
            f"val_mse={val_mse:.6f} "
            f"test_mse={test_mse:.6f} "
            f"test_mae={test_mae:.6f} "
            f"alpha={record['text_alpha']:.6f} "
            f"train_s={train_seconds:.2f} "
            f"val_s={val_seconds:.2f} "
            f"test_s={test_seconds:.2f}"
        )
        # print(
        #     f"[Epoch {epoch}] "
        #     f"train_mse={train_mse:.6f} "
        #     f"val_mse={val_mse:.6f} "
        #     f"test_mse={test_mse:.6f} "
        #     f"test_mae={test_mae:.6f}"
        # )

        improved = val_mse < best_val
        if improved:
            best_val = val_mse
            best_text_alpha = record["text_alpha"]
            if args.group_weight_mode == "learnable":
                best_group_weights = record["group_weights"].copy()
            best_test_mse = test_mse
            best_test_mae = test_mae
            best_epoch = epoch

            checkpoint = {
                "epoch": epoch,
                "group_weight_mode": args.group_weight_mode,
                "model_state_dict": model.state_dict(),
                "text_model_state_dict": text_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "args": vars(args).copy(),
                "metrics": record.copy(),
                "scaler_mean": train_dataset.scaler.mean_.tolist(),
                "scaler_scale": train_dataset.scaler.scale_.tolist(),
                "scaler_var": train_dataset.scaler.var_.tolist(),
            }
            if args.group_gate:
                checkpoint.update(group_gate=args.group_gate, fixed_alpha=0.1, text_weight_mode="fixed",
                                  code_commit=args.code_commit, train_generator_state=train_generator.get_state())
                if args.group_gate == "context_price_only":
                    checkpoint.update(text_temporal_pool=args.text_temporal_pool, split_policy=args.split_policy,
                                      window_evidence=args.window_evidence, temporal_pool_structure=args.temporal_pool_structure)
                    checkpoint.update(common_initialization=args.common_initialization,
                                      temporal_initialization_sha256=args.temporal_initialization_sha256,
                                      source_data_evidence=args.source_data_evidence,
                                      train_batch_orders=[r["train_batch_order"] for r in history])
                    if args.text_family is not None:
                        checkpoint.update(experiment_initialization=args.experiment_initialization, initial_prediction_evidence=None,
                                          text_family=args.text_family, family_hidden_size=args.family_hidden_size,
                                          text_window=args.text_window, group_weight_condition=args.group_weight_condition)
                        if args.text_family == "mean_price_grid":
                            checkpoint["price_gate_lags"] = args.price_gate_lags
                            if args.group_weight_condition == "uniform":
                                checkpoint.update(group_coefficient_mode=args.group_coefficient_mode,
                                    fixed_group_coefficients=args.fixed_group_coefficients,
                                    price_gate_lags_role=args.price_gate_lags_role)
                            elif args.group_weight_condition == "learnable_constant":
                                checkpoint.update(group_coefficient_mode=args.group_coefficient_mode,
                                    initial_group_logits=args.initial_group_logits,
                                    initial_constant_group_weights=args.initial_constant_group_weights,
                                    group_logits=record["group_logits"], group_weights=record["group_weights"],
                                    price_gate_lags_role=args.price_gate_lags_role)
                            if hasattr(args, "extended_text_evidence"):
                                checkpoint["extended_text_evidence"] = args.extended_text_evidence
                    if hasattr(args, "head_ablation_initialization"):
                        checkpoint.update(head_ablation_initialization=args.head_ablation_initialization,
                                          initial_prediction_evidence=args.initial_prediction_evidence)
                    if hasattr(args, "huang_initialization"):
                        checkpoint.update(huang_initialization=args.huang_initialization,
                                          initial_prediction_evidence=args.initial_prediction_evidence,
                                          **huang_options(vars(args)))

            checkpoint_path = os.path.join(
                args.logdir, "best_checkpoint.pt"
            )
            temporary_path = checkpoint_path + ".tmp"

            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, checkpoint_path)
            patience_counter = 0
            best_test_inputs = test_inputs
            best_test_outputs = test_outputs
            best_test_gts = test_gts
            best_test_inputs_inv = (
                _inverse_transform_batch(test_dataset, test_inputs)
                if test_inputs is not None
                else None
            )
            best_test_outputs_inv = (
                _inverse_transform_batch(test_dataset, test_outputs)
                if test_outputs is not None
                else None
            )
            best_test_gts_inv = (
                _inverse_transform_batch(test_dataset, test_gts)
                if test_gts is not None
                else None
            )
            if resume_path is not None:
                best_checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=True)
                best_io = (best_test_inputs,best_test_outputs,best_test_gts,best_test_inputs_inv,best_test_outputs_inv,best_test_gts_inv)
                best_io = tuple(torch.as_tensor(item) for item in best_io)
        else:
            patience_counter += 1
        if resume_path is not None:
            save_phase(resume_path, dict(signature=signature, model=model.state_dict(),text=text_model.state_dict(),
                        optimizer=optimizer.state_dict(), generator=train_generator.get_state(),rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
                        history=history,patience=patience_counter,best=best_checkpoint,best_io=best_io))
            elapsed = sum(r["train_seconds"]+r["val_seconds"]+r["test_seconds"] for r in history)
            print(f"PHASE {args.memory_stage}/supervised epoch={epoch}/{args.num_epoch} "
                  f"seconds={elapsed:.2f} ETA_seconds={elapsed/epoch*(args.num_epoch-epoch):.2f}",flush=True)
        if not improved and patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch} (best val_mse={best_val:.6f})")
            break

    print(
        f"[Best] val_mse={best_val:.6f} test_mse={best_test_mse:.6f} test_mae={best_test_mae:.6f}"
    )
    os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "result.txt"), "w") as f:
        f.write(
            f"best_val_mse={best_val:.6f}\n"
            f"best_test_mse={best_test_mse:.6f}\n"
            f"best_test_mae={best_test_mae:.6f}\n"
        )
    if best_test_inputs is not None and best_test_outputs is not None:
        payload = {
                "inputs": best_test_inputs,
                "outputs": best_test_outputs,
                "ground_truths": best_test_gts,
                "inputs_inv": best_test_inputs_inv,
                "outputs_inv": best_test_outputs_inv,
                "ground_truths_inv": best_test_gts_inv,
            }
        if getattr(args, "save_window_io", False):
            from forecasting_task.gate_diagnostics import window_dates
            payload.update(window_dates(test_dataset))
        torch.save(payload, os.path.join(args.logdir, "test_io.pt"))
    final_fusion_state = text_model.fusion_state()
    gate_diagnostics = None
    diagnostic_seconds = 0.0
    if args.group_gate:
        from forecasting_task.gate_diagnostics import write_gate_validation
        synchronize_device(device)
        diagnostic_started = time.perf_counter()
        checkpoint = torch.load(os.path.join(args.logdir, "best_checkpoint.pt"), map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        text_model.load_state_dict(checkpoint["text_model_state_dict"])
        # Keep the persisted reconstruction configuration immutable.
        diagnostic_args = argparse.Namespace(**vars(args), diagnostic_best_val_mse=best_val)
        gate_diagnostics = write_gate_validation(val_dataloader, val_dataset, model, text_model,
                                                diagnostic_args, device, _prepare_batch)
        synchronize_device(device)
        diagnostic_seconds = time.perf_counter() - diagnostic_started
    synchronize_device(device)
    total_seconds = time.perf_counter() - run_started

    summary = {
        "model": args.model_type,
        "data_path": args.data_path,
        "seed": args.seed,
        "fusion_mode": args.fusion_mode,
        "group_weight_mode": args.group_weight_mode,
        "text_weight_mode": "fixed" if args.group_gate else "learnable",
        "initial_text_weight": args.text_weight,
        "initial_text_alpha": args.initial_text_alpha,
        "text_mlp_structure": args.text_mlp_structure,
        "best_text_alpha": best_text_alpha,
        "final_text_alpha": final_fusion_state["text_alpha"],
        "used_col_prefixes": args.used_col_prefixes,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_mse": best_val,
        "best_test_mse": best_test_mse,
        "best_test_mae": best_test_mae,
        "train_seconds": sum(r["train_seconds"] for r in history),
        "val_seconds": sum(r["val_seconds"] for r in history),
        "test_seconds": sum(r["test_seconds"] for r in history),
        "total_seconds": total_seconds,
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None
        ),
        "torch_version": str(torch.__version__),
    }

    if args.group_weight_mode == "learnable":
        summary["initial_group_weights"] = args.initial_group_weights
        summary["best_group_weights"] = best_group_weights
        summary["final_group_weights"] = final_fusion_state["group_weights"]
    elif args.group_weight_mode == "fixed_uniform":
        summary["fixed_group_coefficients"] = args.fixed_group_coefficients

    if args.group_gate:
        summary.update(group_gate=args.group_gate, fixed_alpha=0.1, code_commit=args.code_commit,
                       gate_structure=args.gate_structure, novelty_policy=args.novelty_policy,
                       sampling_policy=args.sampling_policy, validation_diagnostics=gate_diagnostics,
                       diagnostic_seconds=diagnostic_seconds)

    if args.group_gate == "context_price_only":
        summary.update(text_temporal_pool=args.text_temporal_pool, split_policy=args.split_policy,
                       window_evidence=args.window_evidence, temporal_pool_structure=args.temporal_pool_structure)
        summary.update(common_initialization=args.common_initialization, source_data_evidence=args.source_data_evidence,
                       temporal_initialization_sha256=args.temporal_initialization_sha256,
                       train_batch_orders=[r["train_batch_order"] for r in history])
        if args.text_family is not None:
            summary.update(experiment_initialization=args.experiment_initialization, initial_prediction_evidence=None, text_family=args.text_family,
                           family_hidden_size=args.family_hidden_size, text_window=args.text_window,
                           group_weight_condition=args.group_weight_condition)
            if args.text_family == "mean_price_grid":
                summary["price_gate_lags"] = args.price_gate_lags
                if args.group_weight_condition == "uniform":
                    summary.update(group_coefficient_mode=args.group_coefficient_mode,
                        fixed_group_coefficients=args.fixed_group_coefficients,
                        price_gate_lags_role=args.price_gate_lags_role)
                elif args.group_weight_condition == "learnable_constant":
                    summary.update(group_coefficient_mode=args.group_coefficient_mode,
                        initial_group_logits=args.initial_group_logits,
                        initial_constant_group_weights=args.initial_constant_group_weights,
                        best_group_logits=checkpoint["metrics"]["group_logits"],
                        best_group_weights=checkpoint["metrics"]["group_weights"],
                        final_group_logits=final_fusion_state["group_logits"],
                        final_group_weights=final_fusion_state["group_weights"],
                        price_gate_lags_role=args.price_gate_lags_role)
                if hasattr(args, "extended_text_evidence"):
                    summary["extended_text_evidence"] = args.extended_text_evidence
        if hasattr(args, "head_ablation_initialization"):
            summary.update(head_ablation_initialization=args.head_ablation_initialization,
                           initial_prediction_evidence=args.initial_prediction_evidence)
        if hasattr(args, "huang_initialization"):
            summary.update(huang_initialization=args.huang_initialization,
                           initial_prediction_evidence=args.initial_prediction_evidence,
                           **huang_options(vars(args)))
    if hasattr(args, "memory_phases"):
        summary["memory_phases"] = args.memory_phases
    if args.model_type.lower() == "patchtst":
        summary["actual_patch_len"] = model.patch_embedding.patch_len
        summary["actual_stride"] = model.patch_embedding.stride

    with open(
        os.path.join(args.logdir, "summary.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    print(f"Total run time: {total_seconds:.2f} seconds")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        from forecasting_task.memory_phases import InsufficientTrainData
        if not isinstance(error, InsufficientTrainData):
            raise
        print(f"TRAIN_DATA_INSUFFICIENT: {error}", flush=True)
        raise SystemExit(42) from error

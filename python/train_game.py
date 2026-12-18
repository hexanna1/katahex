#!/usr/bin/python3
import os
import argparse
import random
import math
import time
import logging
import json
import datetime
from datetime import timezone
import gc
import atexit
from collections import defaultdict
from threading import BrokenBarrierError

import torch
import torch.nn
import torch.optim
import torch.distributed
from torch.optim.swa_utils import AveragedModel
from torch.cuda.amp import GradScaler, autocast

import modelconfigs
from load_model import checkpoint_for_save, load_training_checkpoint
from model_pytorch import Model
from metrics_pytorch import Metrics
from katago.train import checkpoints, load_model
from katago.train.metrics_logging import accumulate_training_metrics, log_metrics, setup_training_log
from katago.train import trainloop_helpers
import data_processing_pytorch

# HANDLE COMMAND AND ARGS -------------------------------------------------------------------

if __name__ == "__main__":

    description = """
    Train a neural net on batches of selfplay positions.
    """

    parser = argparse.ArgumentParser(description=description,add_help=False)
    required_args = parser.add_argument_group('required arguments')
    optional_args = parser.add_argument_group('optional arguments')
    optional_args.add_argument(
        '-h',
        '--help',
        action='help',
        default=argparse.SUPPRESS,
        help='show this help message and exit'
    )

    required_args.add_argument('-traindir', help='Dir to write to for recording training results', required=True)
    required_args.add_argument('-datadir', help='Shuffled NPZ dataset with a train subdirectory', required=True)
    optional_args.add_argument('-exportdir', help='Directory to export models periodically', required=False)
    optional_args.add_argument('-exportprefix', help='Prefix to append to names of models', required=False)
    optional_args.add_argument('-initial-checkpoint', help='If no training checkpoint exists, initialize from this checkpoint', required=False)

    required_args.add_argument('-pos-len', help='Spatial edge length of the training tensors', type=int, required=True)
    optional_args.add_argument('-board-shape', help='Board geometry: hex, y, bentY, or yavalath', default='y', required=False)
    required_args.add_argument('-batch-size', help='Per-GPU batch size to use for training', type=int, required=True)
    optional_args.add_argument('-samples-per-epoch', help='Number of data samples to consider as one epoch', type=int, required=False)
    optional_args.add_argument('-model-kind', help='String name for what model config to use', required=False)
    optional_args.add_argument("-use-muon", help="Use Muon with auxiliary Adam and no Lookahead", action="store_true")
    optional_args.add_argument('-muon-warmup-samples', help='Ramp Muon LR from one tenth to full rate over this many samples', type=int, default=0)
    optional_args.add_argument('-muon-weight-decay', help='Override the default Muon weight decay before applying parameter group multipliers', type=float)
    optional_args.add_argument('-lr-scale', help='LR multiplier on the hardcoded schedule', type=float, required=False)
    optional_args.add_argument('-lr-scale-auto', help='Scale 2 below 1M samples, 1 from 1M to 3M, and 0.5 from 3M onward', required=False, action='store_true')
    optional_args.add_argument('-lr-scale-schedule', help='Sample-count LR scales, e.g. 0:2,1000000:1,3000000:0.5')
    optional_args.add_argument('-lr-scale-override', help='Fixed LR scale overriding -lr-scale and sample-count schedules', type=float)
    optional_args.add_argument('-lr-warmup-samples', help='Ramp LR from one tenth to full rate over this many samples', type=int)
    optional_args.add_argument('-gnorm-clip-scale', help='Multiplier on gradient clipping threshold', type=float, required=False)
    optional_args.add_argument('-sub-epochs', help='Reload training data up to this many times per epoch', type=int, default=1, required=False)
    optional_args.add_argument('-swa-period-samples', help='How frequently to average an SWA sample, in samples', type=float, required=False)
    optional_args.add_argument('-swa-scale', help='Number of samples to average in expectation together for SWA', type=float, required=False)
    optional_args.add_argument('-lookahead-k', help='Use lookahead optimizer', type=int, default=6, required=False)
    optional_args.add_argument('-lookahead-alpha', help='Use lookahead optimizer', type=float, default=0.5, required=False)
    optional_args.add_argument('-lookahead-print', help='Only print on lookahead syncs', required=False, action='store_true')

    optional_args.add_argument('-multi-gpus', help='Use multiple gpus, comma-separated device ids', required=False)
    optional_args.add_argument('-device', help='Training device: auto, cuda, mps, or cpu', default='auto', required=False)
    optional_args.add_argument('-use-fp16', help='Use fp16 training', required=False, action='store_true')
    optional_args.add_argument('-no-compile', help='Disable compiled MPS training', action='store_true')
    optional_args.add_argument('-mps-fp32', help='Use FP32 instead of BF16 for compiled MPS training', action='store_true')

    optional_args.add_argument('-epochs-per-export', help='Export model once every this many epochs', type=int, required=False)
    optional_args.add_argument('-export-prob', help='Export model with this probablity', type=float, required=False)
    optional_args.add_argument('-max-epochs-this-instance', help='Terminate training after this many more epochs', type=int, required=False)
    optional_args.add_argument('-sleep-seconds-per-epoch', help='Sleep this long between epochs', type=int, required=False)
    optional_args.add_argument('-max-train-bucket-per-new-data', help='When data added, add this many train rows per data row to bucket', type=float, required=False)
    optional_args.add_argument('-max-train-bucket-size', help='Approx total number of train rows allowed if data stops', type=float, required=False)
    optional_args.add_argument('-max-train-steps-since-last-reload', help='Approx total of training allowed if shuffling stops', type=float, required=False)
    optional_args.add_argument('-stop-when-train-bucket-limited', help='Terminate due to train bucket rather than waiting for more', required=False, action='store_true')
    optional_args.add_argument('-no-export', help='Do not export models', required=False, action='store_true')
    optional_args.add_argument('-no-repeat-files', help='Track what shuffled data was used and do not repeat, even when killed and resumed', required=False, action='store_true')
    optional_args.add_argument('-quit-if-no-data', help='If no data, quit instead of waiting for data', required=False, action='store_true')

    optional_args.add_argument('-gnorm-stats-debug', required=False, action='store_true')

    optional_args.add_argument('-soft-policy-weight-scale', type=float, default=8.0, help='Soft policy loss coeff', required=False)
    optional_args.add_argument('-value-loss-scale', type=float, default=0.6, help='Additional value loss coeff', required=False)
    optional_args.add_argument('-td-value-loss-scales', type=str, default="0.6,0.6,0.6", help='Additional td value loss coeffs, 3 comma separated values', required=False)

    optional_args.add_argument('-main-loss-scale', type=float, help='Loss factor scale for main head', required=False)
    optional_args.add_argument('-intermediate-loss-scale', type=float, help='Loss factor scale for intermediate head', required=False)

    args = vars(parser.parse_args())


def multiprocessing_setup(rank: int, world_size: int):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '23456'
    logging.info("Running torch.distributed.init_process_group")
    torch.distributed.init_process_group("nccl", rank=rank, world_size=world_size)
    logging.info(f"Returned from torch.distributed.init_process_group, my rank = {rank}, world_size={world_size}")

def multiprocessing_cleanup():
    torch.distributed.destroy_process_group()


def stop_for_data(barrier):
    # Rank zero is the only worker inspecting data and the train bucket.
    # Peers may already be waiting for the next epoch or list of files.
    if barrier is not None:
        barrier.abort()
    raise SystemExit(0)


def wait_for_peers(barrier):
    if barrier is not None:
        try:
            barrier.wait()
        except BrokenBarrierError:
            # Only stop_for_data aborts this barrier.
            raise SystemExit(0) from None


def compile_mps_training_step(raw_model, metrics_obj, use_bf16, loss_kwargs):
    def forward(batch):
        with torch.autocast(device_type="mps", dtype=torch.bfloat16, enabled=use_bf16):
            outputs = raw_model(batch["binaryInputNCHW"], batch["globalInputNC"])
        with torch.autocast(device_type="mps", enabled=False):
            outputs = raw_model.float32ify_output(outputs)
            return metrics_obj.metrics_dict_batchwise(
                raw_model, raw_model.postprocess_output(outputs), batch,
                compute_model_norms=False, **loss_kwargs,
            )

    return torch.compile(forward, dynamic=False, fullgraph=True, options={
        "layout_optimization": False,
        "max_fusion_unique_io_buffers": 24,
    })


def main(rank: int, world_size: int, args, multi_gpu_device_ids, readpipes, writepipes, barrier):
    traindir = args["traindir"]
    datadir = args["datadir"]
    exportdir = args["exportdir"]
    exportprefix = args["exportprefix"]
    initial_checkpoint = args["initial_checkpoint"]

    pos_len = args["pos_len"]
    board_shape = data_processing_pytorch.normalize_board_shape(args["board_shape"])
    batch_size = args["batch_size"]
    samples_per_epoch = args["samples_per_epoch"]
    model_kind = args["model_kind"]
    use_muon = args["use_muon"]
    muon_weight_decay = args["muon_weight_decay"]
    muon_warmup_samples = args["muon_warmup_samples"]
    lr_scale = args["lr_scale"]
    lr_scale_auto = args["lr_scale_auto"]
    lr_scale_schedule = ([(int(samples), float(scale)) for samples, scale in
                          (point.split(':') for point in args['lr_scale_schedule'].split(','))]
                         if args['lr_scale_schedule'] else None)
    if args['lr_scale_override'] is not None:
        lr_scale = args['lr_scale_override']
        lr_scale_auto = False
        lr_scale_schedule = None
    lr_warmup_samples = args['lr_warmup_samples']
    gnorm_clip_scale = args["gnorm_clip_scale"]
    sub_epochs = args["sub_epochs"]
    swa_period_samples = args["swa_period_samples"]
    swa_scale = args["swa_scale"]
    lookahead_k = args["lookahead_k"]
    lookahead_alpha = args["lookahead_alpha"]
    lookahead_print = args["lookahead_print"]

    use_fp16 = args["use_fp16"]
    device_arg = args["device"].lower()

    epochs_per_export = args["epochs_per_export"]
    export_prob = args["export_prob"]
    max_epochs_this_instance = args["max_epochs_this_instance"]
    sleep_seconds_per_epoch = args["sleep_seconds_per_epoch"]
    max_train_bucket_per_new_data = args["max_train_bucket_per_new_data"]
    max_train_bucket_size = args["max_train_bucket_size"]
    max_train_steps_since_last_reload = args["max_train_steps_since_last_reload"]
    stop_when_train_bucket_limited = args["stop_when_train_bucket_limited"]
    no_export = args["no_export"]
    no_repeat_files = args["no_repeat_files"]
    quit_if_no_data = args["quit_if_no_data"]

    gnorm_stats_debug = args["gnorm_stats_debug"]

    soft_policy_weight_scale = args["soft_policy_weight_scale"]
    value_loss_scale = args["value_loss_scale"]
    td_value_loss_scales = [float(x) for x in args["td_value_loss_scales"].split(",")]

    main_loss_scale = args["main_loss_scale"]
    intermediate_loss_scale = args["intermediate_loss_scale"]

    if lr_scale is None:
        lr_scale = 1.0
    if lr_scale_auto:
        assert lr_scale == 1.0, "Cannot specify both lr_scale and lr_scale_auto"

    if samples_per_epoch is None:
        samples_per_epoch = 1000000
    if max_train_bucket_size is None:
        max_train_bucket_size = 1.0e30
    if epochs_per_export is None:
        epochs_per_export = 1
    if swa_period_samples is None:
        swa_period_samples = max(1, samples_per_epoch // 2)
    if swa_scale is None:
        swa_scale = 8

    assert lookahead_alpha > 0.0 and lookahead_alpha <= 1.0
    if use_muon or lookahead_alpha >= 1.0:  # 1.0 means to disable lookahead optimizer
        lookahead_alpha = None
        lookahead_k = None

    longterm_checkpoints_dir = os.path.join(traindir, "longterm_checkpoints")

    assert (swa_period_samples is None) == (swa_scale is None)
    assert (lookahead_k is None) == (lookahead_alpha is None)

    # SET UP LOGGING -------------------------------------------------------------

    setup_training_log(traindir, rank)
    if args['lr_scale_override'] is not None:
        logging.info("Fixed LR scale override: %s", lr_scale)

    # FIGURE OUT MULTIGPU ------------------------------------------------------------
    if world_size > 1:
        if device_arg not in ("auto", "cuda"):
            raise ValueError("Multi-GPU training is only supported with CUDA")
        multiprocessing_setup(rank, world_size)
        atexit.register(multiprocessing_cleanup)
        assert torch.cuda.is_available()

    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    if device_arg == "auto":
        if torch.cuda.is_available():
            device_arg = "cuda"
        elif has_mps:
            device_arg = "mps"
        else:
            device_arg = "cpu"

    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but torch.cuda.is_available() is false")
        my_gpu_id = multi_gpu_device_ids[rank]
        torch.cuda.set_device(my_gpu_id)
        logging.info("Using GPU device: " + torch.cuda.get_device_name())
        device = torch.device("cuda", my_gpu_id)
    elif device_arg == "mps":
        if not has_mps:
            raise ValueError("MPS requested but torch.backends.mps.is_available() is false")
        logging.info("Using MPS device")
        device = torch.device("mps")
    elif device_arg == "cpu":
        logging.warning("WARNING: Using CPU")
        device = torch.device("cpu")
    else:
        raise ValueError("Unknown -device value: " + device_arg)

    if use_fp16 and device.type != "cuda":
        raise ValueError("-use-fp16 is currently only supported with CUDA training")

    # LOAD MODEL ---------------------------------------------------------------------

    def lr_scale_auto_factor(train_state):
        if lr_scale_schedule:
            return next(scale for samples, scale in reversed(lr_scale_schedule)
                        if train_state['global_step_samples'] >= samples)
        if not lr_scale_auto:
            return 1.0

        if train_state["global_step_samples"] < 1_000_000:
            return 2.0
        if train_state["global_step_samples"] < 3_000_000:
            return 1.0
        return 0.5

    def save(ddp_model, swa_model, optimizer, running_metrics, train_state, path=None):
        if gnorm_stats_debug:
            logging.warning("Skipping save since debugging gnorm stats")
            return
        if rank == 0:
            state_dict = {}
            state_dict["model"] = ddp_model.state_dict()
            state_dict["optimizer"] = optimizer.state_dict()
            state_dict["running_metrics"] = running_metrics
            state_dict["train_state"] = train_state
            state_dict["config"] = model_config

            if swa_model is not None:
                state_dict["swa_model"] = swa_model.state_dict()

            state_dict = checkpoint_for_save(state_dict)
            if path is None:
                checkpoints.save_latest(traindir, state_dict)
            else:
                logging.info("Saving checkpoint: " + path)
                torch.save(state_dict, path + ".tmp")
                os.replace(path + ".tmp", path)

    def get_weight_decay(lr_scale, warmup_scale, train_state, running_metrics, group_name):
        lr_scale *= lr_scale_auto_factor(train_state)
        if use_muon:
            factor = {"normal": 1.0, "normal_attn": 0.5, "normal_gamma": 0.1, "output": 0.25, "noreg": 0.001, "output_noreg": 0.001}[group_name]
            if muon_weight_decay is not None:
                return factor * muon_weight_decay
            rate = 6e-6 * lr_scale * math.sqrt(batch_size * world_size)
            return factor * batch_size * world_size / (rate * 1e7 * lr_scale ** -2)
        if group_name in ("noreg", "output_noreg"):
            return 0.0
        if group_name == "output":
            return 0.000001 * world_size * batch_size / 256.0

        # Keep the model norm close to its initial value so that the effective
        # learning rate after normalization remains stable. Vary decay by up to 4x each way.
        adaptive_scale = 1.0
        if "norm_normal_batch" in running_metrics.get("sums", {}):
            norm = running_metrics["sums"]["norm_normal_batch"] / running_metrics["weights"]["norm_normal_batch"]
            ratio = norm / (train_state["modelnorm_normal_baseline"] + 1e-30)
            adaptive_scale = math.pow(2.0, 2.0 * math.tanh(math.log(ratio+1e-30) * 1.5))

        # Scale decay sublinearly with the learning rate to account for larger
        # gradient norms at low rates. Regularize batch norm gammas more gently.
        gamma_scale = 0.125 if group_name == "normal_gamma" else 1.0
        return 0.00125 * world_size * batch_size / 256.0 * math.pow(lr_scale * warmup_scale,0.75) * adaptive_scale * gamma_scale

    def get_param_groups(raw_model, train_state, running_metrics):
        reg_dict = {}
        raw_model.add_reg_dict(reg_dict)
        # Optimizer checkpoints address parameter groups by position.
        groups = []
        for name in ("normal", "normal_attn", "normal_gamma", "output", "noreg", "output_noreg"):
            if name in ("normal_attn", "normal_gamma") and not reg_dict.get(name):
                continue
            groups.append({
                "params": reg_dict[name],
                "weight_decay": get_weight_decay(lr_scale, 1.0, train_state, running_metrics, name),
                "group_name": name,
            })
        assert sum(len(g["params"]) for g in groups) == len(list(raw_model.parameters()))
        return groups

    def make_optimizer(raw_model, train_state, running_metrics):
        groups = get_param_groups(raw_model, train_state, running_metrics)
        if use_muon:
            from muon_optimizer import Muon
            return Muon(groups)
        return torch.optim.SGD(groups, lr=1.0, momentum=0.9)

    def set_norm_baseline(raw_model, train_state):
        norm = Metrics.get_model_norm_metrics(raw_model)["norm_normal_batch"]
        if world_size > 1:
            # A checkpoint can need this baseline before DDP synchronizes the initial weights.
            norm = norm.to(device)
            torch.distributed.broadcast(norm, src=0)
        baseline = norm.item()
        train_state["modelnorm_normal_baseline"] = baseline
        logging.info(f"Model norm normal baseline computed: {baseline}")

    def load():
        path_to_load_from, _ = checkpoints.select_checkpoint(traindir, initial_checkpoint)

        state_dict = None
        if path_to_load_from is None:
            logging.info("Initializing new model!")
            assert model_kind is not None, "Model kind is none or unspecified but the model is being created fresh"
            model_config = modelconfigs.config_of_name[model_kind]
            train_state = {}
            running_metrics = {}
        else:
            state_dict = load_training_checkpoint(path_to_load_from, map_location=device)
            model_config = state_dict["config"] if "config" in state_dict else modelconfigs.config_of_name[model_kind]
            if "train_state" not in state_dict:
                logging.info("WARNING: Train state not found in state dict, using fresh train state")
            if "running_metrics" not in state_dict:
                logging.info("WARNING: Running metrics not found in state dict, using fresh running metrics")
            train_state = state_dict.get("train_state", {})
            running_metrics = state_dict.get("running_metrics", {})

        train_state.setdefault("global_step_samples", 0)
        logging.info(str(model_config))
        raw_model = Model(model_config, pos_len)
        raw_model.initialize()
        if state_dict is not None:
            # A missing baseline must be measured before restoring trained weights.
            if "modelnorm_normal_baseline" not in train_state:
                set_norm_baseline(raw_model, train_state)
            raw_model.load_state_dict(load_model.load_model_state_dict(state_dict))

        raw_model.to(device)
        ddp_model = raw_model
        if world_size > 1:
            ddp_model = torch.nn.parallel.DistributedDataParallel(raw_model, device_ids=[device])

        swa_model = None
        if rank == 0 and swa_scale is not None:
            new_factor = 1.0 / swa_scale

            def ema_avg(avg_param, cur_param, num_averaged):
                return avg_param + new_factor * (cur_param - avg_param)

            swa_model = AveragedModel(raw_model, avg_fn=ema_avg)
            if state_dict is not None:
                swa_state = load_model.load_swa_model_state_dict(state_dict)
                if swa_state is not None:
                    swa_model.load_state_dict(swa_state)

        if state_dict is None:
            set_norm_baseline(raw_model, train_state)
        optimizer = make_optimizer(raw_model, train_state, running_metrics)
        if state_dict is not None:
            if "optimizer" in state_dict:
                optimizer.load_state_dict(state_dict["optimizer"])
            else:
                logging.info("WARNING: Optimizer not found in state dict, using fresh optimizer")
        return model_config, ddp_model, raw_model, swa_model, optimizer, running_metrics, train_state

    (model_config, ddp_model, raw_model, swa_model, optimizer, running_metrics, train_state) = load()

    metrics_obj = Metrics(world_size,raw_model)
    use_mps_bf16 = False
    compile_mps = device.type == "mps" and not args["no_compile"]
    if compile_mps:
        from torch._functorch import config as functorch_config
        functorch_config.backward_pass_autocast = "off"
        use_mps_bf16 = not args["mps_fp32"]
        logging.info("Using compiled MPS model and loss in %s with FP32 master weights",
                     "BF16 autocast" if use_mps_bf16 else "FP32")


    if max_train_bucket_per_new_data is not None:
        train_state.setdefault("train_bucket_level", samples_per_epoch)
    train_state.setdefault("train_steps_since_last_reload", 0)
    train_state.setdefault("export_cycle_counter", 0)
    train_state.setdefault("total_num_data_rows", 0)
    train_state.setdefault("old_train_data_dirs", [])
    train_state.setdefault("data_files_used", set())
    train_state.setdefault("swa_sample_accum", 0.0)

    if intermediate_loss_scale is not None:
        assert raw_model.get_has_intermediate_head(), "Model must have intermediate head to use intermediate loss"

    # If the user specified an intermediate head but no loss scale, pick something reasonable by default
    if raw_model.get_has_intermediate_head():
        if intermediate_loss_scale is None and main_loss_scale is None:
            if model_config["trunk_normless"]:
                # fson-bnh default
                assert model_config["intermediate_head_blocks"] == len(model_config["block_kind"]), "If these are unequal, don't know what you intend, please specify intermediate_loss_scale"
                intermediate_loss_scale = 0.8
                main_loss_scale = 0.2
            else:
                # Intermediate head in the middle of the trunk
                intermediate_loss_scale = 0.5
                main_loss_scale = 0.5
        elif intermediate_loss_scale is None:
            assert False, "Please specify both of main_loss_scale and intermediate_loss_scale or neither when using an architecture with an intermediate head."


    loss_kwargs = dict(
        soft_policy_weight_scale=soft_policy_weight_scale,
        value_loss_scale=value_loss_scale,
        td_value_loss_scales=td_value_loss_scales,
        main_loss_scale=main_loss_scale,
        intermediate_loss_scale=intermediate_loss_scale,
    )
    training_metrics = None
    if compile_mps:
        training_metrics = compile_mps_training_step(raw_model, metrics_obj, use_mps_bf16, loss_kwargs)

    logging.info(f"swa_period_samples {swa_period_samples}")
    logging.info(f"swa_scale {swa_scale}")
    logging.info("optimizer Muon" if use_muon else "optimizer SGD")
    if lr_scale_schedule:
        logging.info(f"lr_scale_schedule {lr_scale_schedule}")
    if lr_warmup_samples is not None:
        logging.info(f"lr_warmup_samples {lr_warmup_samples}")
    if use_muon:
        logging.info(f"muon_warmup_samples {muon_warmup_samples}")
    logging.info(f"lookahead_alpha {lookahead_alpha}")
    logging.info(f"lookahead_k {lookahead_k}")
    logging.info(f"soft_policy_weight_scale {soft_policy_weight_scale}")
    logging.info(f"value_loss_scale {value_loss_scale}")
    logging.info(f"td_value_loss_scales {td_value_loss_scales}")
    logging.info(f"main_loss_scale {main_loss_scale}")
    logging.info(f"intermediate_loss_scale {intermediate_loss_scale}")

    load_model.log_model_parameters(raw_model)
    lookahead = trainloop_helpers.Lookahead(optimizer, lookahead_alpha, lookahead_k)

    # EPOCHS AND LR ---------------------------------------------------------------------

    def update_and_return_lr_and_wd():
        per_sample_lr = 0.00003 * lr_scale * lr_scale_auto_factor(train_state)
        if use_muon:
            per_sample_lr = 6e-6 * lr_scale * lr_scale_auto_factor(train_state) * math.sqrt(batch_size * world_size)

        samples = train_state["global_step_samples"]
        warmup_samples = lr_warmup_samples
        if warmup_samples is None and use_muon:
            warmup_samples = max(0, muon_warmup_samples)
        if warmup_samples is not None:
            progress = min(1.0, samples / warmup_samples) if warmup_samples else 1.0
            warmup_scale = 0.1 + 0.9 * progress
        else:
            schedule = ((1_000_000, 5), (2_000_000, 3), (4_000_000, 2), (6_000_000, 1.4))
            warmup_scale = next((1.0 / divisor for end, divisor in schedule if samples < end), 1.0)

        normal_weight_decay = 0.0
        for param_group in optimizer.param_groups:
            group_name = param_group["group_name"]
            group_scale = 0.5 if group_name in ("output", "output_noreg") else 1.0
            if use_muon and group_name in ("noreg", "output_noreg"):
                group_scale = 0.2

            # For lookahead optimizer, use weight decay appropriate for lr scale,
            # but tell optimizer to take larger steps so as to maintain the same
            # effective learning rate after lookahead averaging.
            if lookahead_alpha is not None:
                param_group["lr"] = per_sample_lr * warmup_scale * group_scale / lookahead_alpha
            else:
                param_group["lr"] = per_sample_lr * warmup_scale * group_scale

            param_group["weight_decay"] = get_weight_decay(
                lr_scale,
                warmup_scale=warmup_scale,
                train_state=train_state,
                running_metrics=running_metrics,
                group_name=group_name,
            )
            if group_name == "normal":
                normal_weight_decay = param_group["weight_decay"]

        return per_sample_lr * warmup_scale, normal_weight_decay

    # DATA RELOADING GENERATOR ------------------------------------------------------------

    # Some globals
    last_curdatadir = None
    train_files = []
    next_file = 0

    def list_training_files(tdatadir):
        try:
            names = os.listdir(tdatadir)
        except FileNotFoundError:
            return []
        # The shuffler writes each array before its row count.
        metadata = {name for name in names if name.endswith(".json")}
        files = [
            os.path.join(tdatadir, name) for name in names
            if name.endswith(".npz") and name[:-4] + ".json" in metadata
        ]
        if no_repeat_files:
            old_len = len(files)
            files = [path for path in files if path not in train_state["data_files_used"]]
            logging.info(f"Dropping {old_len-len(files)}/{old_len} files in: {tdatadir} as already used")
        return files

    def maybe_reload_training_data():
        nonlocal last_curdatadir, train_files, next_file

        assert rank == 0, "Helper ddp training processes should not call maybe_reload_training_data"

        while True:
            curdatadir = os.path.realpath(datadir)

            if curdatadir != last_curdatadir or not train_files:
                if not os.path.exists(curdatadir):
                    if quit_if_no_data:
                        logging.info("Shuffled data path does not exist, there seems to be no data or not enough data yet, quitting: %s" % curdatadir)
                        stop_for_data(barrier)
                    logging.info("Shuffled data path does not exist, there seems to be no shuffled data yet, waiting and trying again later: %s" % curdatadir)
                    time.sleep(30)
                    continue

                trainjsonpath = os.path.join(curdatadir,"train.json")
                if not os.path.exists(trainjsonpath):
                    if quit_if_no_data:
                        logging.info("Shuffled data train.json file does not exist, there seems to be no data or not enough data yet, quitting: %s" % trainjsonpath)
                        stop_for_data(barrier)
                    logging.info("Shuffled data train.json file does not exist, there seems to be no shuffled data yet, waiting and trying again later: %s" % trainjsonpath)
                    time.sleep(30)
                    continue

                # An empty directory may still be populated while we wait.
                tdatadir = os.path.join(curdatadir, "train")
                files = list_training_files(tdatadir)
                if not files:
                    if quit_if_no_data:
                        logging.info(f"No new training files found in: {tdatadir}, quitting")
                        stop_for_data(barrier)
                    logging.info(f"No new training files found in: {tdatadir}, waiting 30s and trying again")
                    time.sleep(30)
                    continue

                train_files = files
                next_file = 0
                # A retry in the same shuffle must not reset its training limits.
                if curdatadir == last_curdatadir:
                    continue
                logging.info("Updated training data: " + curdatadir)
                last_curdatadir = curdatadir

                with open(trainjsonpath) as f:
                    datainfo = json.load(f)
                trainloop_helpers.record_shuffle(
                    train_state, datainfo["range"][1], max_train_bucket_per_new_data, max_train_bucket_size, samples_per_epoch
                )

                # Update history of what training data we used
                if tdatadir not in train_state["old_train_data_dirs"]:
                    train_state["old_train_data_dirs"].append(tdatadir)
                # Clear out tracking of sufficiently old files
                while len(train_state["old_train_data_dirs"]) > 20:
                    old_dir = train_state["old_train_data_dirs"][0]
                    train_state["old_train_data_dirs"] = train_state["old_train_data_dirs"][1:]
                    for filename in list(train_state["data_files_used"]):
                        if os.path.dirname(filename) == old_dir:
                            train_state["data_files_used"].remove(filename)

            # Same directory as before, no new shuffle
            else:
                if max_train_steps_since_last_reload is not None:
                    if train_state["train_steps_since_last_reload"] + 0.99 * samples_per_epoch/sub_epochs > max_train_steps_since_last_reload:
                        logging.info(
                            "Too many train steps since last reload, waiting 5m and retrying (current %f)" %
                            train_state["train_steps_since_last_reload"]
                        )
                        time.sleep(300)
                        continue

            break

    # Load all the files we should train on during a subepoch
    def get_files_for_subepoch():
        nonlocal next_file
        assert rank == 0, "Helper ddp training processes should not call get_files_for_subepoch"

        num_batches_per_epoch = int(round(samples_per_epoch / batch_size))
        num_batches_per_subepoch = num_batches_per_epoch / sub_epochs

        # Pick enough files to get the number of batches we want
        train_files_to_use = []
        batches_to_use_so_far = 0
        too_small = set()
        while train_files:
            if next_file == len(train_files):
                if no_repeat_files or len(too_small) == len(train_files):
                    # Check for arrivals since the last scan before waiting or quitting.
                    known = set(train_files)
                    files = list_training_files(os.path.join(last_curdatadir, "train"))
                    added = [path for path in files if path not in known]
                    if not added:
                        train_files.clear()
                        return None
                    random.shuffle(added)
                    train_files.extend(added)
                else:
                    next_file = 0
            if next_file == 0:
                random.shuffle(train_files)
            filename = train_files[next_file]
            jsonfilename = os.path.splitext(filename)[0] + ".json"
            with open(jsonfilename) as f:
                trainfileinfo = json.load(f)

            # select_rank_rows discards the tail of each file unless every rank
            # can take a whole batch. Count the batches across all ranks.
            steps = trainfileinfo["num_rows"] // (batch_size * world_size)
            if steps <= 0:
                next_file += 1
                too_small.add(filename)
                continue

            num_batches_this_file = steps * world_size
            # Skip the last file in proportion to the overshoot, but always take at least one.
            excess = batches_to_use_so_far + num_batches_this_file - num_batches_per_subepoch
            if train_files_to_use and excess > 0 and random.random() <= excess / num_batches_this_file:
                # With no repeats this is the next subepoch's first file.
                if not no_repeat_files:
                    next_file += 1
                break

            next_file += 1
            train_files_to_use.append(filename)
            batches_to_use_so_far += num_batches_this_file

            #Sanity check - load a max of 100000 files.
            if batches_to_use_so_far >= num_batches_per_subepoch or len(train_files_to_use) > 100000:
                break
        train_state["data_files_used"].update(train_files_to_use)
        return train_files_to_use

    # METRICS -----------------------------------------------------------------------------------
    def format_train_metrics(values):
        return (f"{exportprefix}: nsamp={int(values['nsamp'])}, time={values['time_since_last_print']:.2f}, "
                f"p0loss={values['p0loss']:.4f}, vloss={values['vloss']:.4f}")

    rank_suffix = "" if rank == 0 else f"_rank{rank}"
    train_metrics_out = open(os.path.join(traindir, f"metrics_train{rank_suffix}.json"), "a")

    # TRAIN! -----------------------------------------------------------------------------------

    last_longterm_checkpoint_save_time = datetime.datetime.now()
    num_epochs_this_instance = 0
    print_train_loss_every_batches = 100 if not gnorm_stats_debug else 1000

    for key in ("sums", "weights"):
        running_metrics[key] = defaultdict(float, running_metrics.get(key, {}))

    torch.backends.cudnn.benchmark = True

    if use_fp16:
        logging.info("Training in FP16! Creating scaler")
        scaler = GradScaler()
    elif use_mps_bf16:
        logging.info("Training with BF16 forward autocast and FP32 losses, gradients and optimizer state.")
    else:
        logging.info("Training in FP32.")

    # All ddp threads should be lined up at this point before continuing
    wait_for_peers(barrier)

    while True:
        if rank == 0:
            maybe_reload_training_data()

            if max_train_bucket_per_new_data is not None:
                if train_state["train_bucket_level"] > 0.99 * samples_per_epoch:
                    logging.info("Consuming %.0f rows from train bucket (%.0f -> %.0f)" % (
                        samples_per_epoch, train_state["train_bucket_level"], train_state["train_bucket_level"]-samples_per_epoch
                    ))
                    train_state["train_bucket_level"] -= samples_per_epoch
                else:
                    if stop_when_train_bucket_limited:
                        logging.info(
                            "Exceeding train bucket, not enough new data rows, terminating (current level %f)" %
                            train_state["train_bucket_level"]
                        )
                        stop_for_data(barrier)
                    else:
                        logging.info(
                            "Exceeding train bucket, not enough new data rows, waiting 5m and retrying (current level %f)" %
                            train_state["train_bucket_level"]
                        )
                        time.sleep(300)
                        continue

        # DDP need to wait on the main process after reloading data and/or training bucket waiting
        wait_for_peers(barrier)

        logging.info("GC collect")
        gc.collect()

        logging.info("=========================================================================")
        logging.info("BEGINNING NEXT EPOCH " + str(num_epochs_this_instance))
        logging.info("=========================================================================")
        logging.info("Current time: " + str(datetime.datetime.now()))
        logging.info("Global step: %d samples" % (train_state["global_step_samples"]))
        logging.info("Currently up to data row " + str(train_state["total_num_data_rows"]))
        logging.info(f"Training dir: {traindir}")
        logging.info(f"Export dir: {exportdir}")
        if use_fp16:
            logging.info(f"Current grad scale: {scaler.get_scale()}")

        lr_right_now, normal_weight_decay_right_now = update_and_return_lr_and_wd()
        last_auto_lr_scale = lr_scale_auto_factor(train_state)

        # SUB EPOCH LOOP -----------
        batch_count_this_epoch = 0
        last_train_stats_time = time.perf_counter()
        for i in range(sub_epochs):

            if rank == 0:
                if i != 0:
                    maybe_reload_training_data()
                train_files_to_use = get_files_for_subepoch()
                while not train_files_to_use:
                    if quit_if_no_data:
                        logging.info("Not enough data files to fill a subepoch! Quitting.")
                        stop_for_data(barrier)
                    logging.info("Not enough data files to fill a subepoch! Waiting 5m before retrying.")
                    time.sleep(300)
                    maybe_reload_training_data()
                    train_files_to_use = get_files_for_subepoch()

            wait_for_peers(barrier)
            if rank == 0:
                for wpipe in writepipes:
                    wpipe.send(train_files_to_use)
            else:
                train_files_to_use = readpipes[rank-1].recv()

            # DDP need to wait on the main process after reloading data and sending files to train with
            wait_for_peers(barrier)

            logging.info("Beginning training subepoch!")
            logging.info("This subepoch, using files: " + str(train_files_to_use))
            logging.info("Currently up to data row " + str(train_state["total_num_data_rows"]))
            lookahead_counter = 0
            for batch in data_processing_pytorch.read_npz_training_data(
                train_files_to_use,
                batch_size,
                world_size,
                rank,
                pos_len=pos_len,
                device=device,
                randomize_symmetries=True,
                model_config=model_config,
                board_shape=board_shape
            ):
                optimizer.zero_grad(set_to_none=True)
                compute_model_norms = batch_count_this_epoch == 0 or (batch_count_this_epoch + 1) % print_train_loss_every_batches == 0
                if training_metrics is not None:
                    metrics = training_metrics(batch)
                    if compute_model_norms:
                        metrics.update(metrics_obj.get_model_norm_metrics(raw_model))
                elif use_fp16:
                    with autocast():
                        model_outputs = ddp_model(batch["binaryInputNCHW"],batch["globalInputNC"])
                    model_outputs = raw_model.float32ify_output(model_outputs)
                else:
                    model_outputs = ddp_model(batch["binaryInputNCHW"],batch["globalInputNC"])

                if training_metrics is None:
                    postprocessed = raw_model.postprocess_output(model_outputs)
                    metrics = metrics_obj.metrics_dict_batchwise(
                        raw_model,
                        postprocessed,
                        batch,
                        compute_model_norms=compute_model_norms,
                        **loss_kwargs,
                    )

                # DDP averages loss across instances, so to preserve LR as per-sample lr, we scale by world size.
                loss = metrics["loss_sum"] * world_size

                # Reduce gradients across DDP
                if use_fp16:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()

                gnorm_cap = 2500.0 * (1.0 if gnorm_clip_scale is None else gnorm_clip_scale)

                if gnorm_stats_debug:
                    metrics.update(metrics_obj.get_specific_norms_and_gradient_stats(raw_model))

                if model_config.get("use_repvgg_learning_rate"):
                    gradscale_constant = torch.tensor([[1.0,1.0,1.0],[1.0,2.0,1.0],[1.0,1.0,1.0]],dtype=torch.float32,device=device,requires_grad=False).view(1,1,3,3)
                    for name, param in ddp_model.named_parameters():
                        if "normactconv" in name and ".conv.weight" in name and len(param.shape) == 4 and param.shape[2] == 3 and param.shape[3] == 3:
                            param.grad *= gradscale_constant

                # Loosen gradient clipping as we shift to smaller learning rates
                gnorm_cap = gnorm_cap / math.sqrt(max(0.0000001,lr_scale * lr_scale_auto_factor(train_state)))

                gnorm = torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), gnorm_cap).detach()
                metrics["gnorm_batch"] = gnorm
                metrics["exgnorm_sum"] = torch.clamp(gnorm - gnorm_cap, min=0.0) * batch_size

                metrics["pslr_batch"] = lr_right_now
                metrics["wdnormal_batch"] = normal_weight_decay_right_now

                if use_fp16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                batch_count_this_epoch += 1
                train_state["train_steps_since_last_reload"] += batch_size * world_size
                train_state["global_step_samples"] += batch_size * world_size

                metrics = trainloop_helpers.detensorify_metrics(metrics)

                # Only active losses have a running average. Drop inactive sums and
                # their weights together so they cannot persist in exported metadata.
                if batch_count_this_epoch == 1:
                    for key in running_metrics["sums"].keys() - metrics.keys():
                        if key.endswith("_sum"):
                            del running_metrics["sums"][key]
                            del running_metrics["weights"][key]

                accumulate_training_metrics(
                    running_metrics, metrics, batch_size, 0.001,
                    lookahead_k if lookahead_print else None, lookahead_counter
                )

                if batch_count_this_epoch % print_train_loss_every_batches == 0:
                    t1 = time.perf_counter()
                    timediff = t1 - last_train_stats_time
                    last_train_stats_time = t1
                    metrics["time_since_last_print"] = timediff
                    log_metrics(
                        running_metrics["sums"], running_metrics["weights"], metrics, train_metrics_out,
                        formatter=format_train_metrics if "p0loss_sum" in running_metrics["sums"] else None,
                    )

                # Keep warmup smooth and apply schedule changes before the next batch.
                auto_lr_scale = lr_scale_auto_factor(train_state)
                if (train_state["global_step_samples"] <= 50000000 and batch_count_this_epoch % 10 == 0
                        or auto_lr_scale != last_auto_lr_scale):
                    lr_right_now, normal_weight_decay_right_now = update_and_return_lr_and_wd()
                    last_auto_lr_scale = auto_lr_scale

                lookahead_counter = lookahead.step(lookahead_counter)
                trainloop_helpers.update_swa(
                    swa_model, raw_model, train_state, batch_size * world_size, swa_period_samples, lookahead_counter
                )

            logging.info("Finished training subepoch!")

        # END SUB EPOCH LOOP ------------

        lookahead.restore()

        save(ddp_model, swa_model, optimizer, running_metrics, train_state)

        num_epochs_this_instance += 1

        if rank == 0:
            train_state["export_cycle_counter"] += 1
            logging.info("Export cycle counter = " + str(train_state["export_cycle_counter"]))

            is_time_to_export = False
            if train_state["export_cycle_counter"] >= epochs_per_export:
                if no_export:
                    train_state["export_cycle_counter"] = epochs_per_export
                else:
                    train_state["export_cycle_counter"] = 0
                    is_time_to_export = True

            skip_export_this_time = False
            if export_prob is not None:
                if random.random() > export_prob:
                    skip_export_this_time = True
                    logging.info("Skipping export model this time")

            if not no_export and is_time_to_export and not skip_export_this_time and exportdir is not None and not gnorm_stats_debug:
                def write_export(path):
                    save(ddp_model, swa_model, optimizer, running_metrics, train_state, path=path)

                checkpoints.queue_export(exportdir, exportprefix, train_state, write_export)

        if max_epochs_this_instance is not None and max_epochs_this_instance >= 0 and num_epochs_this_instance >= max_epochs_this_instance:
            logging.info("Hit max epochs this instance, done")
            break

        if sleep_seconds_per_epoch is None:
            time.sleep(1)
        else:
            time.sleep(sleep_seconds_per_epoch)

        if rank == 0:
            now = datetime.datetime.now()
            if now - last_longterm_checkpoint_save_time >= datetime.timedelta(hours=12):
                last_longterm_checkpoint_save_time = now
                os.makedirs(longterm_checkpoints_dir, exist_ok=True)
                dated_name = datetime.datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
                save(ddp_model, swa_model, optimizer, running_metrics, train_state, path=os.path.join(longterm_checkpoints_dir,f"{dated_name}.ckpt"))

    train_metrics_out.close()


if __name__ == "__main__":
    os.makedirs(args["traindir"], exist_ok=True)
    trainloop_helpers.launch_workers(main, args)

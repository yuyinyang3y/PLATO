"""Training entry points for user-provided windows."""

import argparse
import importlib
import itertools
import json
import os
import random
import shutil
import time
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from ..data.dataset import load_dataset
from ..data.temporal_sampler import (
    BlockSampler,
    GlobalSampler,
    TaggedDataset,
    TrainingBatches,
)
from .schedule import adamw_groups, learning_rate


def training_batches(dataset, cfg, rank, world, batch_size, shuffle_block):
    seed = cfg["seed"] - (5 if cfg.get("benchmark") == "robotwin" else 0)
    if shuffle_block:
        sampler = BlockSampler(len(dataset), shuffle_block, rank, world, seed)
    else:
        sampler = GlobalSampler(len(dataset), rank, world, seed)
    drop_last = "benchmark" in cfg and hasattr(dataset, "apply_recipe")
    batches = TrainingBatches(sampler, batch_size, drop_last)
    if not len(batches):
        raise ValueError(
            "No complete training batch. Reduce --batch-size or the number of ranks."
        )
    return batches


def loader_options(args, cfg, is_lerobot):
    defaults = cfg.get("loader", {}) if is_lerobot else {}

    def value(key, fallback):
        arg = getattr(args, key)
        return defaults.get(key, fallback) if arg is None else arg

    return dict(
        workers=value("workers", 2 if is_lerobot else 0),
        shuffle_block=value("shuffle_block", 0),
        prefetch_factor=value("prefetch_factor", None),
        in_order=value("in_order", True),
    )


def batches(
    dataset,
    cfg,
    rank,
    world,
    batch_size,
    workers=0,
    shuffle_block=0,
    *,
    prefetch_factor=None,
    in_order=True,
    cursor=None,
):
    if cursor is None:
        cursor = training_batches(dataset, cfg, rank, world, batch_size, shuffle_block)
    loader = DataLoader(
        TaggedDataset(dataset),
        batch_sampler=cursor,
        collate_fn=list,
        num_workers=workers,
        persistent_workers=workers > 0,
        prefetch_factor=prefetch_factor if workers else None,
        in_order=in_order,
        multiprocessing_context="spawn" if workers else None,
    )
    while True:
        for rows in loader:
            cursor.advance(rows[0][0])
            yield [row for _, row in rows]
        cursor.finish_epoch()


def prepare_host(host, rows, device):
    if hasattr(host, "prepare_batch"):
        return host.prepare_batch(rows, device)
    items = [host.prepare_window(row, device) for row in rows]
    if len(items) == 1:
        return items[0]
    from torch.utils._pytree import tree_map

    def merge(*xs):
        if all(x is None for x in xs):
            return None
        if not all(torch.is_tensor(x) for x in xs):
            raise TypeError(
                "Implement host.prepare_batch(rows, device) for non-tensor windows"
            )
        return torch.cat(xs, dim=0)

    return tree_map(merge, *items)


def build(args, cfg, device, dataset):
    if "stage" in cfg:
        from .tokenizer_trainer import TokenizerTrainer

        if cfg["stage"] == "stage2" and not args.init_from:
            raise ValueError("Provide the Stage 1 weights via --init-from")
        return TokenizerTrainer(cfg, args.init_from).to(device)
    if cfg["benchmark"] == "pi05":
        if not args.host:
            from ..policies.pi05.policy import build_native

            return build_native(args, cfg, device, dataset)
        from .. import PLATOTokenizer
        from ..policies.pi05.adapter import Pi05PLATO

        module, name = args.host.split(":")
        host = getattr(importlib.import_module(module), name)(args.pretrained)
        tok = PLATOTokenizer.from_pretrained(
            args.tokenizer, decoder=False, device=device
        )
        return Pi05PLATO(
            host, tok, context=cfg["context"], weight=cfg["scene_weight"]
        ).to(device)
    from .. import PLATOPolicy
    from .policy_trainer import PolicyTrainer

    if not args.pretrained:
        raise ValueError("Supply --pretrained using a compatible source model")
    if (cfg["context"] or cfg["scene_weight"]) and not args.tokenizer:
        raise ValueError("This recipe requires --tokenizer")
    policy = PLATOPolicy.from_pretrained(
        args.pretrained,
        device=device,
        tokenizer=args.tokenizer,
        num_flow_samples=cfg["flow_samples"],
        attention=cfg["attention"],
    )
    return PolicyTrainer(policy, cfg, args.config.parent)


def export(model, cfg, dest, weights, step):
    dest.mkdir(exist_ok=cfg.get("benchmark") != "pi05", parents=True)

    def dump(name, value):
        (dest / name).write_text(json.dumps(value, indent=2) + "\n")

    if "stage" in cfg:
        student = {
            k: v
            for k, v in weights.items()
            if not k.startswith(("backbone.", "reference.", "criterion."))
            and k != "loss_ema"
        }
        if cfg["stage"] == "stage1":
            save_file(student, dest / "stage1.safetensors")
            return
        for name, prefixes in (
            (
                "encoder",
                (
                    "student_encoder.",
                    "quantizer.pre_quant.",
                    "quantizer.attention_projection.",
                    "quantizer.to_vq.",
                    "quantizer.vq.",
                ),
            ),
            (
                "decoder",
                ("discrete_decoder.", "quantizer.post_quant.", "quantizer.from_vq."),
            ),
            ("dynamics", ("dynamics.",)),
        ):
            save_file(
                {k: v for k, v in student.items() if k.startswith(prefixes)},
                dest / f"{name}.safetensors",
            )
        dump(
            "config.json",
            dict(model=cfg["model"], step=step, model_type="plato_tokenizer"),
        )
    elif cfg["benchmark"] == "pi05" and hasattr(model, "inputs"):
        from ..policies.pi05.policy import export_native

        export_native(model, cfg, dest, weights, step)
    elif cfg["benchmark"] == "pi05":
        save_file(
            {k: v for k, v in weights.items() if k.startswith("scene.")},
            dest / "scene.safetensors",
        )
        torch.save(
            {k: v for k, v in weights.items() if k.startswith("host.")},
            dest / "host.pt",
        )
    else:
        p = model.policy
        p.processor.save_pretrained(dest / "processor")
        shutil.copytree(
            p.path / "action_tokenizer", dest / "action_tokenizer", dirs_exist_ok=True
        )
        architecture = json.loads((p.path / "config.json").read_text())
        architecture["text_config"]["vocab_size"] = len(p.processor.tokenizer)
        architecture["vla_config"]["use_state_string_representation"] = cfg[
            "state_as_string"
        ]
        dump("config.json", architecture)
        dump("normalization.json", p.stats)
        dump("policy_config.json", dict(p.info, step=step))
        from huggingface_hub import split_torch_state_dict_into_shards

        state = {
            k.removeprefix("net."): v
            for k, v in weights.items()
            if k.startswith("net.") and k != "net.lm_head.weight"
        }
        split = split_torch_state_dict_into_shards(state, max_shard_size="4GB")
        for filename, names in split.filename_to_tensors.items():
            save_file({k: state[k].contiguous() for k in names}, dest / filename)
        dump(
            "model.safetensors.index.json",
            dict(metadata=split.metadata, weight_map=split.tensor_to_filename),
        )


def apply_training_defaults(args, cfg, world):
    native = cfg.get("benchmark") == "pi05" and not args.host
    if args.save_every is None:
        args.save_every = cfg.get("save_every", 2000)
    if args.dmuon_backend is None:
        args.dmuon_backend = cfg.get("dmuon_backend", "fsdp2")
    if not native:
        return
    if args.optimizer is None:
        args.optimizer = cfg.get("optimizer", "dmuon") if world > 1 else "adamw"
    if args.batch_size is None:
        args.batch_size = cfg["batch_size"] if world > 1 else 1
        target = cfg.get("global_batch_size")
        if target and args.accumulation is None:
            local_batch = world * args.batch_size
            if target % local_batch:
                raise ValueError(
                    "Set --batch-size or --accumulation for this world size"
                )
            args.accumulation = target // local_batch


def pi05_output_path(args, cfg):
    if args.output is not None:
        return args.output
    if args.resume is not None:
        return args.resume.parent
    variant = cfg.get("variant", args.config.stem)
    if not variant or variant == ".." or Path(variant).name != variant:
        raise ValueError("Use a single directory name for the pi0.5 variant")
    return Path("outputs/pi05") / variant


@contextmanager
def reserve_pi05_output(output, resume):
    """Hold one writer lock per run, including the intervals between saves."""
    import fcntl

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".pi05.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another pi0.5 job is writing to {output}") from exc
        recovery = output / "resume.pt"
        same_run = (
            resume is not None
            and recovery.is_file()
            and resume.resolve() == recovery.resolve()
        )
        if not same_run and (recovery.exists() or any(output.glob("step_*"))):
            raise FileExistsError(
                f"Checkpoints already exist in {output}. Choose a new --output "
                "or resume with this directory's resume.pt."
            )
        yield


def train(kind):
    with ExitStack() as resources:
        _train(kind, resources)


def _train(kind, resources):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        type=Path,
        help="LeRobot field mapping YAML, e.g. configs/datasets/libero.yaml",
    )
    parser.add_argument(
        "--data-root", help="Local dataset root, overrides the YAML root"
    )
    parser.add_argument(
        "--prefetch-factor", type=int, help="Batches prefetched by each data worker"
    )
    parser.add_argument(
        "--in-order", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--workers", type=int, help="Decoder workers per rank")
    parser.add_argument(
        "--shuffle-block",
        type=int,
        help="Shuffle windows within shuffled blocks. 0 gives fully random ordering",
    )
    parser.add_argument(
        "--benchmark-steps",
        type=int,
        default=0,
        help="Time optimizer steps without saving checkpoints",
    )
    parser.add_argument(
        "--benchmark-start-step",
        type=int,
        default=0,
        help="Profile a later loss schedule without loading optimizer state",
    )
    parser.add_argument(
        "--benchmark-warmup",
        type=int,
        default=3,
        help="Untimed optimizer steps before benchmarking",
    )
    parser.add_argument("--dataset-factory")
    parser.add_argument(
        "--output", type=Path, help="Defaults to outputs/pi05/<variant> for pi0.5"
    )
    parser.add_argument("--pretrained")
    parser.add_argument("--host", help="Optional legacy external pi0.5 adapter")
    parser.add_argument("--text-tokenizer", type=Path)
    parser.add_argument("--norm-stats", type=Path)
    parser.add_argument("--attention", choices=["sdpa", "flash_mask"])
    parser.add_argument(
        "--xcompute", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--dmuon-backend", choices=["pure", "fsdp2"])
    parser.add_argument(
        "--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--tokenizer")
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accumulation", type=int)
    parser.add_argument(
        "--weights-only",
        action="store_true",
        help="Export inference weights without optimizer state",
    )
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--optimizer", choices=["adamw", "dmuon"])
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    tokenizer = kind == "tokenizer"
    if "stage" in cfg and cfg["stage"] not in ("stage1", "stage2"):
        parser.error("Tokenizer stage must be stage1 or stage2")
    if any(
        n is not None and n < 0
        for n in (
            args.benchmark_steps,
            args.benchmark_warmup,
            args.workers,
            args.shuffle_block,
        )
    ):
        parser.error("Worker, shuffle and benchmarking counts cannot be negative")
    if tokenizer != ("stage" in cfg):
        parser.error("Configuration does not match entry point")
    if args.benchmark_start_step and (
        args.benchmark_start_step < 0 or not args.benchmark_steps or args.resume
    ):
        parser.error("--benchmark-start-step requires benchmarking without --resume")
    pi05 = cfg.get("benchmark") == "pi05"
    native = pi05 and not args.host
    if pi05:
        args.output = pi05_output_path(args, cfg)
    elif args.output is None:
        parser.error("--output is required")
    if args.host and not pi05:
        parser.error("--host is for pi0.5 only")
    if args.norm_stats and not native:
        parser.error("--norm-stats is for native pi0.5 only")
    if args.host and not args.tokenizer:
        parser.error("The legacy adapter requires --tokenizer")
    if pi05:
        if not args.pretrained:
            parser.error("Provide --pretrained with a pi0.5 safetensors directory")
        if (cfg["scene_weight"] or cfg["context"]) and not args.tokenizer:
            parser.error("Provide --tokenizer for PLATO features")
        if cfg.get("context") == "pre_vq":
            cfg["context"] = "continuous"
        if cfg.get("context") not in (None, "continuous"):
            parser.error("Expected null or continuous context")
        if bool(cfg["scene_weight"]) != bool(cfg["future_offset"]):
            parser.error(
                "Scene supervision requires both scene_weight and future_offset"
            )
    if (
        not tokenizer
        and not pi05
        and cfg.get("context") not in (None, "pre_vq", "continuous")
    ):
        parser.error("Wall-OSS expects null or pre_vq context")
    if not tokenizer:
        from .kernels import configure

        cfg["attention"] = args.attention or cfg.get("attention", "sdpa")
        cfg["xcompute"] = (
            args.xcompute if args.xcompute is not None else cfg.get("xcompute", False)
        )
        if args.gradient_checkpointing is not None:
            cfg["gradient_checkpointing"] = args.gradient_checkpointing
        configure(cfg["attention"], cfg["xcompute"])
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    if pi05 and rank == 0 and not args.benchmark_steps:
        resources.enter_context(reserve_pi05_output(args.output, args.resume))
        print(f"Checkpoint directory: {args.output}", flush=True)
    apply_training_defaults(args, cfg, world)
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"] + rank)
    random.seed(cfg["seed"] + rank)
    distributed = world > 1
    if any(
        i is not None and i < 1
        for i in (
            args.max_steps,
            args.save_every,
            args.batch_size,
            args.accumulation,
            args.prefetch_factor,
        )
    ):
        parser.error("Step counts must be positive")
    if distributed:
        dist.init_process_group("nccl", device_id=device)
    use_muon = (
        args.optimizer
        or ("adamw" if tokenizer or args.host or not distributed else "dmuon")
    ) == "dmuon"
    if use_muon and (not distributed or tokenizer or args.host):
        parser.error(
            "DMuon requires torchrun with at least two ranks and a native policy"
        )
    batch_size = args.batch_size or cfg["batch_size"]
    accumulation = args.accumulation or cfg["accumulation"]
    dataset = load_dataset(
        args.data_root, args.dataset_factory, config=args.dataset, recipe=cfg
    )
    is_lerobot = hasattr(dataset, "apply_recipe")
    if is_lerobot:
        dataset.apply_recipe(cfg)
    options = loader_options(args, cfg, is_lerobot)
    workers = options["workers"]
    block = options["shuffle_block"]
    cursor = training_batches(dataset, cfg, rank, world, batch_size, block)
    data = batches(
        dataset,
        cfg,
        rank,
        world,
        batch_size,
        cursor=cursor,
        **options,
    )
    if rank == 0:
        if cfg.get("stage") == "stage2" and is_lerobot and not dataset.dynamics:
            print(
                "Stage 2 uses RGB only. To enable FDM and IDM set dynamics: true and provide absolute state in --dataset.",
                flush=True,
            )
        print(
            f"{type(dataset).__name__} windows={len(dataset)} loader={options} "
            f"optimizer={'dmuon/' + args.dmuon_backend if use_muon else 'adamw'} "
            f"ranks={world} batch_per_rank={batch_size} accumulation={accumulation} "
            f"global_batch={world * batch_size * accumulation} save_every={args.save_every}",
            flush=True,
        )
    model = build(args, cfg, device, dataset).train()
    if cfg.get("stage") == "stage2" and not args.resume:
        model.initialize_codebook(itertools.islice(data, cfg["codebook_init_batches"]))
    if use_muon:
        import dmuon

        from .distributed import clip_dmuon, wrap_dmuon

        net = model if native else model.net
        opt = wrap_dmuon(net, world, cfg, args.dmuon_backend)
        wrapped = model
    else:
        if native:
            model.float()
            model.paligemma_with_expert.compute_dtype = torch.float32
        opt = torch.optim.AdamW(
            adamw_groups(model, cfg),
            weight_decay=0.01 if tokenizer else 1e-8,
            betas=(0.9, 0.999) if tokenizer else (0.95, 0.95),
            foreach=False,
        )
        wrapped = (
            torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[local], find_unused_parameters=True
            )
            if distributed
            else model
        )
    initial = [g["lr"] for g in opt.param_groups]
    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        if ck["config"] != cfg:
            raise ValueError("Resume configuration mismatch")
        if native and ck.get("normalization", model.inputs.stats) != model.inputs.stats:
            raise ValueError(
                "Resume normalization mismatch. Pass --norm-stats from the last step directory"
            )
        if use_muon:
            dmuon.set_model_state_dict(net, ck["model"])
            dmuon.set_optimizer_state_dict(net, opt, ck["optimizer"])
        else:
            missing, extra = model.load_state_dict(ck["model"], strict=False)
            if extra or any(
                not name.startswith(("backbone.", "tokenizer.")) for name in missing
            ):
                raise ValueError(f"Invalid recovery weights: {missing}, {extra}")
            opt.load_state_dict(ck["optimizer"])
        start = ck["step"]
        if "samplers" in ck:
            if len(ck["samplers"]) != world:
                raise ValueError("Resume requires the original world size")
            cursor.load_state_dict(ck["samplers"][rank])
        elif rank == 0:
            print(
                "Legacy checkpoint without sampler state. Data order restarts.",
                flush=True,
            )
        del ck
    torch.manual_seed(cfg["seed"] + rank + start)
    last = args.max_steps or cfg["max_steps"]
    if args.benchmark_steps:
        start = args.benchmark_start_step or start
        last = start + args.benchmark_warmup + args.benchmark_steps
        timings = []
        waits = []
        counts = []
    for step in range(start, last):
        if args.benchmark_steps:
            torch.cuda.synchronize(device)
            if step == start + args.benchmark_warmup:
                torch.cuda.reset_peak_memory_stats(device)
            wait = 0.0
            windows = 0
            tick = time.perf_counter()
        for g, lr in zip(opt.param_groups, initial):
            g["lr"] = learning_rate(cfg, g.get("name"), lr, step)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for micro in range(accumulation):
            if args.benchmark_steps:
                fetch = time.perf_counter()
            rows = next(data)
            if args.benchmark_steps:
                wait += time.perf_counter() - fetch
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not tokenizer):
                if native:
                    feed = model.inputs.prepare(rows)
                    output = wrapped(**feed)
                    flow = output["flow_loss"].mean()
                    scene = output.get("scene_loss", flow.new_zeros(())).mean()
                    loss = cfg["flow_weight"] * flow + cfg["scene_weight"] * scene
                elif pi05:
                    loss = wrapped(prepare_host(model.host, rows, device))
                else:
                    loss = wrapped(rows, step)
                loss = loss / accumulation
            used = len(rows) if tokenizer or pi05 else model.effective_batch_size
            if args.benchmark_steps:
                windows += used
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at {step}")
            # Accumulated pi0.5 updates reduce DMuon gradients on the last microbatch.
            sync = not (native and use_muon) or micro + 1 == accumulation
            with nullcontext() if sync else dmuon.no_sync(net):
                loss.backward()
            total += loss.detach().item()
        if use_muon:
            clip_dmuon(net, opt, cfg["clip"], args.dmuon_backend)
        else:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["clip"], error_if_nonfinite=True
            )
        opt.step()
        if rank == 0:
            details = (
                f" flow={flow.item():.6f} scene={scene.item():.6f}" if native else ""
            )
            if not tokenizer and not pi05:
                details = f" flow_samples={model.effective_flow_samples}"
            print(
                f"step {step + 1} loss {total:.6f} batch={used}{details}",
                flush=True,
            )
        if args.benchmark_steps:
            torch.cuda.synchronize(device)
            if step >= start + args.benchmark_warmup:
                timings.append(time.perf_counter() - tick)
                waits.append(wait)
                counts.append(windows)
            continue
        if (step + 1) % args.save_every == 0 or step + 1 == last:
            if not args.weights_only:
                samplers = [cursor.state_dict()]
                if distributed:
                    samplers = [None] * world
                    dist.all_gather_object(samplers, cursor.state_dict())
            weights = (
                dmuon.get_model_state_dict(net) if use_muon else model.state_dict()
            )
            optim = (
                None
                if args.weights_only
                else (
                    dmuon.get_optimizer_state_dict(net, opt)
                    if use_muon
                    else opt.state_dict()
                )
            )
            if rank == 0:
                dest = args.output / f"step_{step + 1:08d}"
                exported = (
                    {"net." + k: v for k, v in weights.items()}
                    if use_muon and not native
                    else weights
                )
                export(model, cfg, dest, exported, step + 1)
                del exported
                if not args.weights_only:
                    tmp = args.output / "resume.pt.tmp"
                    train_state = {
                        k: v
                        for k, v in weights.items()
                        if not k.startswith(("backbone.", "tokenizer."))
                    }
                    torch.save(
                        dict(
                            step=step + 1,
                            config=cfg,
                            model=train_state,
                            optimizer=optim,
                            samplers=samplers,
                            normalization=model.inputs.stats if native else None,
                        ),
                        tmp,
                    )
                    tmp.replace(args.output / "resume.pt")
            del weights, optim
            if distributed:
                dist.barrier()
    if args.benchmark_steps:
        report = dict(
            device=torch.cuda.get_device_name(device),
            rank=rank,
            world_size=world,
            recipe=args.config.name,
            dataset=type(dataset).__name__,
            workers=workers,
            shuffle_block=block,
            prefetch_factor=options["prefetch_factor"],
            in_order=options["in_order"],
            warmup=args.benchmark_warmup,
            batch_size=batch_size,
            accumulation=accumulation,
            start_step=start,
            steps=len(timings),
            windows=sum(counts),
            seconds=sum(timings),
            windows_per_second=sum(counts) / sum(timings),
            median_step_ms=1000 * float(np.median(timings)),
            p95_step_ms=1000 * float(np.percentile(timings, 95)),
            data_wait_pct=100 * sum(waits) / sum(timings),
            peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
            last_loss=total,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"benchmark-rank{rank}.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps(report), flush=True)
    if distributed:
        dist.destroy_process_group()

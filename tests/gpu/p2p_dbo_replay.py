# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Three-rank real P2P regression using native DBO threads and CUDA graphs.

Launch ranks 0, 1, 2 together with a bounded external launcher. Rank 0 is FFN;
1 and 2 are attention. Unequal peer/stage shapes and changing replay inputs
expose stale output, crossed stages, and allocator lifetime bugs. No model or
transport is mocked. The same public connector calls work on the base revision.
"""

import argparse
import json
import threading
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
from vllm.forward_context import ForwardContext
from vllm.v1.worker.ubatching import make_ubatch_contexts

from afd_plugin.config import AFDConfig
from afd_plugin.connectors.gpu.p2p import P2pNcclAFDConnector
from afd_plugin.connectors.metadata import (
    AFDControlPayload,
    AFDDPMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite-input", action="store_true")
    parser.add_argument("--rank", type=int, choices=range(3), required=True)
    parser.add_argument("--host", default="10.60.6.2")
    parser.add_argument("--port", type=int, default=19591)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--layers", type=int, default=27)
    parser.add_argument("--replays", type=int, default=3)
    parser.add_argument("--mode", choices=("eager", "graph"), required=True)
    args = parser.parse_args()
    if not (
        2 <= args.tokens <= 512 and 1 <= args.layers <= 64 and 1 <= args.replays <= 10
    ):
        parser.error("Use 2..512 tokens, 1..64 layers, and 1..10 replays")
    torch.cuda.set_device(0)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://{args.host}:{args.port}",
        world_size=3,
        rank=args.rank,
        timeout=timedelta(seconds=45),
    )
    barrier_group = dist.group.WORLD
    text_config = SimpleNamespace(hidden_size=2048, num_hidden_layers=args.layers)
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            enforce_eager=args.mode == "eager",
            hf_text_config=text_config,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=2,
            data_parallel_rank=max(0, args.rank - 1),
            prefill_context_parallel_size=1,
            tensor_parallel_size=1,
            enable_dbo=True,
        ),
    )
    connector = P2pNcclAFDConnector(
        args.rank,
        0,
        config,
        AFDConfig(
            role="attention" if args.rank else "ffn",
            num_attention_ranks=2,
            num_ffn_ranks=1,
            host=args.host,
            port=args.port + 1,
        ),
        role_rank=max(0, args.rank - 1),
    )
    connector.init_afd_connector()
    sizes = [[args.tokens, args.tokens - 1], [args.tokens // 2, args.tokens // 2 + 1]]
    connector.control_plane.update_state_from_dp_metadata(
        AFDControlPayload(
            dp_metadata_list={s: AFDDPMetadata(row) for s, row in enumerate(sizes)},
            is_graph_capturing=args.mode == "graph",
            is_warmup=False,
        )
    )
    compute, comm = torch.cuda.Stream(), torch.cuda.Stream()
    inputs = (
        [
            torch.empty(
                (sizes[s][args.rank - 1], 2048), dtype=torch.bfloat16, device="cuda"
            )
            for s in range(2)
        ]
        if args.rank
        else []
    )
    outputs = [torch.empty_like(x) for x in inputs]
    errors = []

    def emit(event, **extra):
        print(json.dumps({"rank": args.rank, "event": event, **extra}), flush=True)

    def ffn_step():
        for _ in range(args.layers):
            for stage in range(2):
                payload = connector.recv_attn_output(stage)
                connector.send_ffn_output(payload.hidden_states + 1, payload.context)

    def prepare_attention():
        barrier = threading.Barrier(3)
        contexts = make_ubatch_contexts(
            2, compute, comm, [ForwardContext({}, {}, {}) for _ in range(2)], barrier
        )

        @torch.inference_mode()
        def worker(context):
            try:
                torch.cuda.set_device(0)
                with context:
                    stage = context.id
                    value = inputs[stage]
                    for layer in range(args.layers):
                        # New tensors exercise allocator reuse and send lifetime.
                        sent = value.clone()
                        connector.send_attn_output(
                            sent,
                            AFDTransferContext(
                                AFDTransferMetadata.create_attention_metadata(
                                    layer_idx=layer,
                                    stage_idx=stage,
                                    seq_len=sent.shape[0],
                                )
                            ),
                        )
                        if args.overwrite_input:
                            # A same-stream send permits later writes by the
                            # caller; a side-stream implementation must preserve
                            # the value already submitted to its peer.
                            sent.fill_(-100)
                        context.yield_()
                        value = connector.recv_ffn_output(sent, stage)
                    outputs[stage].copy_(value)
            except BaseException as error:
                errors.append(error)
                emit("worker-error", error=repr(error))
                raise

        threads = [threading.Thread(target=worker, args=(c,)) for c in contexts]
        for thread in threads:
            thread.start()
        barrier.wait()

        def finish():
            contexts[0].cpu_wait_event.set()
            for thread in threads:
                thread.join()
            if errors:
                raise RuntimeError("DBO worker failed") from errors[0]

        return finish

    # Warm NCCL allocation outside capture with a single stage, as model startup
    # does. Avoid executing the failing two-stage schedule before graph capture.
    with torch.cuda.stream(compute):
        if args.rank:
            connector.send_attn_output(
                inputs[0],
                AFDTransferContext(
                    AFDTransferMetadata.create_attention_metadata(
                        layer_idx=0, stage_idx=0, seq_len=inputs[0].shape[0]
                    )
                ),
            )
            connector.recv_ffn_output(outputs[0], 0)
        else:
            payload = connector.recv_attn_output(0)
            connector.send_ffn_output(payload.hidden_states, payload.context)
    compute.synchronize()
    emit("warmup-complete")
    dist.barrier(group=barrier_group)
    graph = torch.cuda.CUDAGraph()
    if args.mode == "graph":
        finish = prepare_attention() if args.rank else ffn_step
        with torch.cuda.graph(graph, stream=compute):
            finish()
        emit("captured")
        dist.barrier(group=barrier_group)
    for replay in range(args.replays):
        with torch.cuda.stream(compute):
            for stage, value in enumerate(inputs):
                value.fill_(10 * args.rank + stage + replay)
                outputs[stage].fill_(-1)
            if args.mode == "graph":
                graph.replay()
            elif args.rank:
                prepare_attention()()
            else:
                ffn_step()
        emit("submitted", replay=replay)
        compute.synchronize()
        for stage, value in enumerate(outputs):
            expected = 10 * args.rank + stage + replay + args.layers
            torch.testing.assert_close(
                value, torch.full_like(value, expected), rtol=0, atol=0
            )
        emit("verified", replay=replay)
        dist.barrier(group=barrier_group)
    connector.close()
    dist.destroy_process_group()
    emit("passed")


if __name__ == "__main__":
    main()

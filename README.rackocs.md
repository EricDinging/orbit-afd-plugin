# RackOCS AFD fork

This fork contains the local DBO connector fix and its regression tests.

- Fork: <https://github.com/EricDinging/orbit-afd-plugin>
- Upstream: <https://github.com/vllm-project/afd-plugin>
- Tested upstream code revision: `6cdda100a2e2d31fbdf6f2dc4ba227885a3e4db6`.

The fork also retains the destination's newer documentation-only commit.
Upstream code keeps its Apache-2.0 license and copyright notices.

## What changed

- `afd_plugin/connectors/gpu/p2p.py`: separate DBO communication streams and
  private send buffers prevent graph replay ordering and buffer reuse errors.
- `tests/unit/connectors/test_p2p_connector.py`: connector regression coverage.
- `tests/gpu/p2p_dbo_replay.py`: real GPU graph/eager replay regression, including
  immediate reuse of the caller's send buffer.

The fix was tested with the unmodified vLLM 0.34.0 wheel, PyTorch 2.14.0,
NCCL 2.30.7, and eight L40 GPUs. DBO off/on matched 136 complete output sequences,
960 fixed-prefix next-token checks, and 512 maximum-batch warmup outputs.
The real connector regression passed eager and graph replay with immediate
input overwrite. These checks establish the tested DBO equivalence, not general
model quality: separate full-model versus disaggregated execution comparisons
still showed numerical differences.

The RackOCS experiment tutorial and raw-result references are in the parent
`orbit-ocs` repository at
`testbed-experiment/online-serving/docs/dbo-stream-fix.md`.

## Get the source

Standalone checkout:

```bash
git clone git@github.com:EricDinging/orbit-afd-plugin.git
```

Within `orbit-ocs`, the plugin is a submodule at `vllm/afd-plugin`:

```bash
git submodule update --init --recursive vllm/afd-plugin
```

Commit and push plugin edits in this repository first. Then stage
`vllm/afd-plugin` in the parent repository to record the new commit. Normal clones
use that recorded revision; tracking `main` does not silently update it.

## Build and install

From `~/orbit-ocs/testbed`, build a new named overlay on the four idle servers:

```bash
.venv/bin/python ../testbed-experiment/online-serving/prepare_dbo_patch.py \
  --name my-dbo-overlay
```

The helper fetches the exact upstream revision into a temporary directory,
records the production-code diff, and builds the local source with an explicit
package version. Existing named overlays remain unchanged; choose a new name
when the source changes. `prepare.py` builds the unmodified baseline from its
own temporary upstream checkout and never resets these local edits.

For a local wheel only, run from this plugin's root:

```bash
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.dev1+rackocs \
  uv build --wheel --out-dir /tmp/afd-wheels .
```

The explicit version labels the local build consistently. Keep the upstream
revision, production patch, and wheel SHA-256 with each experiment result.

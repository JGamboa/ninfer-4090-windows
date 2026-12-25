# Weight conversion

NInfer's converter creates `.ninfer` artifacts from local weights and a Python recipe. A recipe
can reuse an official conversion, change selected layers or projections, combine sources, or call
your own conversion method. The artifact contains the resulting configuration, encoded weights,
logical bindings and frontend resources.

Run the commands below from the repository root.

## Upgrade an existing v2 artifact

The offline upgrade tool supports the official Qwen3.6/3.8-27B groupwise-int and NVFP4 artifacts,
and Qwen3.6-35B-A3B groupwise-int. Update your checkout to the current `master` and
[rebuild NInfer](../README.md#quick-start), then run with Python 3.11:

```bash
python3 tools/upgrade_ninfer_v2_to_v3.py \
  models/qwen3_8_27b_nvfp4.ninfer \
  models/qwen3_8_27b_nvfp4.v3.ninfer
```

The output must use a new path. After upgrading, use it directly or rename it to replace the
original file. Stored weight values and formats are preserved. The upgrade also installs the
matching template from `tools/chat_templates/`. Published SHA-256 checksums apply only to
downloaded files.

## Start with an official recipe

Source-weight conversion requires a Python 3.11 environment with PyTorch and NumPy. It uses CUDA
by default; `--device cpu` selects CPU conversion. The input paths below are placeholders for your
local checkpoint directories.

For Qwen3.6-27B floating-point source weights:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe qwen3_6_27b \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --proposal \
  --name qwen3.6-27b \
  --out models/qwen3_6_27b.ninfer
```

`--components` defaults to `text`. Include only the optional components you want to distribute.
`--proposal` adds the indexed proposal head used by speculative decoding; it uses the repository's
token ranking and defaults to 131,072 rows. The ordinary full-vocabulary output head is retained.

The built-in recipes are ordinary Python functions in
[`official_recipes.py`](../tools/convert/official_recipes.py):

| Recipe | Main representation choices | Additional source |
|---|---|---|
| `qwen3_6_27b` | Q4/Q5 projections, Q6 vocabulary weights | None |
| `qwen3_6_27b_a8_mtp_q4q5` | `qwen3_6_27b` with `AllowA8` (as `qwen3_8_27b_a8`) and the MTP layer in the Q4/Q5 mix | Optional `reference` |
| `qwen3_8_27b` | Q4/Q5 projections, Q8 vocabulary weights | None |
| `qwen3_8_27b_a8` | `qwen3_8_27b` with `AllowA8` on the text layers' Q4/Q5 projection inputs | Optional `reference` |
| `qwen3_8_27b_a8_mtp_q4q5` | `qwen3_8_27b_a8` with the MTP layer's projections in the Q4/Q5 mix instead of Q8 | Optional `reference` |
| `qwen3_6_35b_a3b` | Q4 experts, Q5/Q6 expert down, Q8 shared/projection weights | None |
| `qwen3_5_4b` | Qwen3.5-4B (hidden 2560): Q5 text projections, Q6 embedding and output head; text only; optional DFlash draft (`--components text,dflash`), stored in Q5 | `dflash` (with that component) |
| `qwen3_5_4b_a8` | `qwen3_5_4b` with `AllowA8` on the text projections (faster prefill) | None |
| `muse_glimmer_1_5_int4` | Meta Muse Glimmer 1.5 30B INT4 language model: exact import of `fractional_q4` (`fq4_g256_fp16`) projections, embedding and head, BF16 norms, `AllowA8` on every projection input; `--model` is the Hugging Face export directory ([Muse Glimmer model](maintainer/muse-glimmer-model.md)) | None |
| `qwen3_6_27b_nvfp4` | Imported NVFP4, selected BF16 projections, Q8 vocabulary weights | `quantized` |
| `qwen3_8_27b_nvfp4` | Imported NVFP4/FP8, FP8 embedding generated from BF16 | `quantized` |

These names select conversion choices. Runtime execution is selected from the architecture,
configuration and actual bindings stored in the artifact. `--name` sets the public model name;
it does not select kernels.

For a Qwen3.8-27B NVFP4/FP8 artifact with DFlash2:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b_nvfp4 \
  --source quantized=/path/to/Qwen3.8-27B-NVFP4 \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b \
  --out models/qwen3_8_27b_nvfp4.ninfer
```

`qwen3_8_27b_a8` stores the same representation as `qwen3_8_27b` and grants `AllowA8` to the
inputs of the text layers' attention Q/K/gate/V and output, GDN Q/K/V/Z and output, and MLP
gate/up/down projections. Their prefill widths (129 columns or more) then run int8 tensor-core
GEMMs over a per-token, per-64-column int8 quantization of the activation
([Op development](maintainer/op-development.md), section 6.4); decode is unchanged. This changes
prefill numerics: on the quick perplexity corpus the result is 4.794439 against 4.800742 for
`qwen3_8_27b`. Without a BF16 checkpoint, the recipe copies an existing `qwen3_8_27b` artifact
word for word (weights, indexed proposal head and resources) through `--source reference=...`;
`--model` then only supplies the configuration, and `--proposal` must be omitted:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B-config \
  --recipe qwen3_8_27b_a8 \
  --source reference=models/qwen3_8_27b.ninfer \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --name qwen3.8-27b \
  --out models/qwen3_8_27b_a8.ninfer
```

`qwen3_8_27b_a8_mtp_q4q5` is `qwen3_8_27b_a8` with the MTP layer's attention and MLP
projections in the same Q4/Q5 mix as the text layers (Q4 for query/key and gate/up, Q5 for the
rest); `mtp/input_projection` stays Q8. With `--source reference=...` those projections are
requantized from the reference's decoded values and everything else is copied word for word.
The draft runs this layer once per draft token, so the smaller layer shortens each MTP round
(Qwen3.8 MTP 3 on the RTX 4090: 22.79 to 22.20 ms per round, with the same acceptance). Main
model outputs are not changed by the MTP format, but greedy text can resolve near-ties
differently because the acceptance pattern changes the verification order.

Qwen4-35B-A3B has no A8 recipe; `tools/convert/qwen4_a8_override.py` is an `--override` after
`--recipe qwen4_35b_a3b` that grants `AllowA8` to the text layers' Q8 attention Q/K/gate/V/output and
GDN Q/K/V/Z/output projections (per token and 32-column group, [Op development](maintainer/op-development.md)
section 6.5) and to the routed experts' Q4 gate/up and Q4/Q5/Q6 down banks (per token and 64-column
group, section 6.4). Stored words do not change. The MoE shared expert and the hyper-connection
mixers stay A16, and the Ops quantize only from 129 columns, so decode and speculative
verification are unchanged. Add `--source reference=PATH` with an existing `qwen4_35b_a3b` artifact
to copy its words instead of quantizing again. Measurements are in
[Qwen4 model](maintainer/qwen4-model.md#int8-activation-prefill-a8).

**Replacing only the MTP layer of a Qwen4 artifact.** When the checkpoint republishes just the
`mtp.*` weights (Qwen/Qwen4-35B-A3B, 2026-12-07 commit `e45bb95`), `python -m tools.convert.qwen4_mtp_update
--artifact OLD.ninfer --model CHECKPOINT_DIR --out NEW.ninfer [--a8]` requantizes the MTP layer alone with the
`qwen4_35b_a3b` assignments and writes a new artifact whose every other object, the object layout and the bindings
are those of `OLD.ninfer`, byte for byte. `CHECKPOINT_DIR` needs `config.json`, the index and the shards holding
`mtp.*`. `--a8` also rewrites the Use records as `qwen4_a8_override.py` does. `python -m tools.artifact.compare A B`
hashes two artifacts object by object.

**Dense Q5/Q6 projections of a Qwen4 artifact.** `tools/convert/qwen4_densequant.py:rco` is an
`--override` (after `qwen4_a8_override.py` when that one is used) that stores the text layers' GDN and
attention input parents and output projections Q5, and nine output projections Q6 (the GSQ-RCO
allocation; [Qwen4 model](maintainer/qwen4-model.md#dense-q5q6-projections)). `python -m
tools.convert.qwen4_dense_update --artifact A8.ninfer --model CHECKPOINT_DIR --variant rco --out NEW.ninfer
[--resource ROLE=PATH ...]` applies the same formats to an existing artifact and copies every other object
byte for byte; the Q5 and Q6 projections keep the reference's Use records (`AllowA8` on the A8
artifact). The checkpoint's frontend files are only read to build the model description: point
`--resource tokenizer.json=...` (and `tokenizer_config.json`, `chat_template.jinja`) at
`tokenizer-compat/` when the checkpoint root has none.

The configuration directory holds the Qwen3.8 `config.json` and the frontend resource files
(`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`,
`preprocessor_config.json`, `video_preprocessor_config.json`); the recipe replaces the resources by
the reference's bytes. The DFlash2 source supplies only its configuration here.

MTP and Vision use the main source. DFlash and DFlash2 use the corresponding named source, supplied
as `--source dflash=PATH` or `--source dflash2=PATH`. An artifact may contain several optional
components; the Engine loads only the ones selected at startup, including at most one speculative
backend. Component availability and startup selection are independent.

## Qwen4-35B-A3B

`Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`, `model_type` `qwen4_moe`) converts with
the `qwen4_35b_a3b` recipe. The text component and the MTP draft (stem, one hyper-connection block,
final mixer; `--components text,mtp`) are converted today; the Vision tower maps with Q4/Q5 and is
not yet qualified. Logical parameter names are the ones the Qwen4Exp model binds (the artifact
declares `Qwen4ExpForCausalLM`; the MTP draft declares `Qwen4MoeMTP`). The MTP stem projections
(`mtp/embedding_projection`, `mtp/hidden_projection`, 2048x2048) stay BF16 because the Q8 Linear
route has no registered shape for them. The MTP serves `--spec mtp --draft-tokens N` with the full
output head only.

```bash
python3 -m tools.convert   --model /path/to/Qwen4-35B-A3B   --recipe qwen4_35b_a3b   --components text,mtp   --name qwen4-35b-a3b   --out models/qwen4_35b_a3b.ninfer
```

Formats: the embedding is Q8, the LM head Q6, attention, Gated DeltaNet, shared-expert and routed
expert projections follow the Qwen3.6-35B-A3B mix (routed gate/up Q4, down Q5, the rest Q8), router,
norms and hyper-connection mixers stay BF16.

The checkpoint's fused expert tensors and the query/gate and indexer packings are split into the
logical projections by the recipe's mapping; the indexer's `index_qk_proj` is split into four
128-wide query heads and one key head.

**PLE n-gram table.** The table of the PLE layer is 128 BF16 row shards (about 41 GB). The recipe
quantizes it to raw `fp8_e4m3fn` words with one per-table BF16 scale (`table_scale`):

1. A first streaming pass reads every shard in bounded chunks to find the table max-abs. The scale is
   the smallest BF16 value with `max_abs / scale <= 448`, so nothing saturates.
2. Each shard is then streamed again and rounded to nearest even E4M3FN words of `value / scale`.

No shard is held in full, so conversion memory does not grow with the table. The scale is stored as
a BF16 scalar; the logical value is `decode_e4m3fn(word) * scale`.

The table is the only object that needs a read-only file mapping at load time (`Residency::Mapped`),
and a mapped object must lie within a single file. The recipe therefore emits the table shards
first; with the default 32 GB `--max-file-bytes` the 20.5 GB table fills the head of the first file.
The converter fails before writing if any mapped object would cross a file boundary.

**IQ4_NL table (half the host RAM).** `tools/convert/qwen4_ple_iq4_override.py` is a ready override for
users with little free RAM. It stores the same table as `iq4_nl_g32_fp16` rows (`iq4_nl_row_v1`): 32-value
blocks of one binary16 scale and 16 nibble codes into the 16 llama.cpp `kvalues_iq4nl` levels
(`-127 ... 113`), 72 bytes per 128-value row, so the table is about 10.7 GiB instead of 20.5 GB. Each block
is quantized by alternating nearest-level assignment with the least-squares scale (3 refinements), the
scale is rounded to binary16 and the codes are re-picked against the stored scale; `table_scale` is 1.
The decoded value is `levels[code] * d`. The default recipe is unchanged:

```bash
python3 -m tools.convert --model /path/to/Qwen4-35B-A3B --recipe qwen4_35b_a3b \
  --override tools/convert/qwen4_ple_iq4_override.py --components text,mtp \
  --name qwen4-35b-a3b-pleiq4 --out models/qwen4_35b_a3b_pleiq4.ninfer
```

The rounding error is larger than FP8 (median per-row relative RMS 0.076 against 0.026); the measured
quality cost is in [the Qwen4 maintainer notes](maintainer/qwen4-model.md#ple-table-variants).

The PLE hash buffers (`layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets`) are
derived from the configuration (seed, `ngram_vocab_size_base`, `ngram_size`, `heads_per_ngram`,
`split_ngram_parts`, `ple_embed_dim`) and compared with the checkpoint's buffers when they are
present; a mismatch stops the conversion. The table's shard count and row count must match the
runtime shard rule.

Expected output for the real checkpoint (from tensor shapes, not yet measured): about 42 GB in two
files (20.5 GB FP8 table, about 18.9 GB routed experts including the MTP layer, about 2 GB for
attention, Gated DeltaNet, shared experts, mixers, embedding and head). Conversion streams, so peak
host memory is bounded by one fused expert tensor (about 1 GB BF16 per layer) plus a few chunks;
time is dominated by reading the 41 GB table twice and quantizing the experts.

## Change part of a recipe

Save the following as `my_recipe.py`:

```python
from tools.convert.official_recipes import qwen3_6_27b


def configure(model, recipe, sources):
    qwen3_6_27b(model, recipe, sources)
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method="grouped_absmax",
    )
```

Run it with the same source and component selection:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe my_recipe.py \
  --components text,vision,mtp \
  --proposal \
  --out models/my_qwen.ninfer
```

The default entry function is `configure`; `--recipe my_recipe.py:customize` selects another
function. Alternatively, use an official `--recipe` and put only the changes in an `--override`
file. Overrides run after the base recipe and optional proposal-head setup.

`model.parameters` maps logical names to their shape, source and mathematical inputs. To see the
available names for your selected components, a recipe can print them:

```python
for name, parameter in model.parameters.items():
    print(name, parameter.shape, parameter.inputs)
```

`recipe.assign` accepts one name, a list of names, or shell-style patterns such as
`text/layers/*/mlp/down`. A selector that matches nothing fails. Assignments run in Python order;
later assignments replace only the explicitly supplied choices. Changing `format` does not
automatically change `method`. Use `layout="auto"` to select the registered layout for the format
when overriding an earlier explicit layout choice.

The principal choices are:

| Argument | Meaning |
|---|---|
| `format` | Persistent numeric format |
| `layout` | Physical encoding; inferred from format unless explicitly set |
| `method` | Built-in method name or Python callable |
| `source` | Logical values or encoded rows from the selected source |
| `parameters` | JSON-serializable numerical parameters passed to the method |
| `rows=(begin, end)` | Override complete leading-axis rows in a half-open range |
| `activation_policy` | Permission for activation precision at the parameter's mathematical inputs |

For example, `rows=(0, 128)` can give the first 128 rows a different format. This creates multiple
physical parts when necessary. The container can represent that result; the intended Op must also
support consuming those parts. Current native projections generally require a contiguous parent
region, so arbitrary splits of one projection are not automatically executable.

## Formats, methods and activation precision

The converter currently writes these formats:

| Format | Built-in method for floating-point input | Import of already encoded input |
|---|---|---|
| `bf16`, `fp32`, `int32` | `cast_direct` | Direct words through the source reader |
| `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16` | `grouped_absmax` | Supply a custom method/source if needed |
| `fp8_e4m3fn_row_bf16` | `fp8_row_maxabs` | `import_encoded` |
| `nvfp4` | Supply a custom quantizer | `import_encoded` |

`grouped_absmax` stores one FP16 scale per group and signed integer codes. `fp8_row_maxabs` first
rounds input values to BF16, then produces E4M3FN codes and one BF16 multiplier per row.
`import_encoded` preserves compatible code and scale words, including NVFP4's matrix weight divisor.
It does not dequantize and requantize them.

The exact numeric and packing rules are in [numeric formats](maintainer/tensor-formats.md) and
[storage layouts](maintainer/storage-layouts.md). Source format names alone do not establish
compatibility: scale direction, granularity, code meaning and axis order must also match.

Activation permissions are independent of the stored weight format:

| Policy | Permitted activation paths |
|---|---|
| `A16Only` | A16 |
| `AllowA8` | A16, A8 |
| `AllowA4` | A16, A8, A4 |

They permit choices; they do not force a kernel to use the lowest precision. A fused operation that
shares one activation across several projections must respect the intersection of their
permissions. `recipe.use(parameter, input_name, ...)` can set one mathematical input independently;
the names are available in `parameter.inputs`.

An NVFP4 A4 input requires a positive finite activation divisor. `import_encoded` obtains it from
the selected source, or a recipe supplies it through
`recipe.use(..., auxiliaries={"activation_input_divisor": value})`. Shared weights retain separate
Use records; sharing weights does not share calibration implicitly.

## Fused parents and logical projections

The Qwen adapter exposes Q, K, gate and V separately, even when they came from fused source tensors.
It also supplies finite packing groups for attention, GDN, MLP and MoE. Compatible selections are
packed into a shared parent automatically by the built-in methods.

For the Dense groupwise recipe, attention Q/K form one Q4 parent and gate/V form one Q5 parent.
The native fused Op receives two weights. To use the supported single-parent FP8 form, an override
can assign all four projections together:

```python
def configure(model, recipe, sources):
    for layer, kind in enumerate(model.config["layer_types"]):
        if kind != "full_attention":
            continue
        prefix = f"text/layers/{layer}/attention/"
        recipe.assign(
            [prefix + role for role in ("query", "key", "gate", "value")],
            format="fp8_e4m3fn_row_bf16",
            layout="auto",
            method="fp8_row_maxabs",
            activation_policy="AllowA8",
        )
```

Use this file as `--override` after `qwen3_6_27b` or `qwen3_8_27b`. It leaves the other parameters
under that recipe. The adapter handles source Q/gate row order; the override works with logical
projections. Changing their representation can change numerical results and the physical kernels.

For explicit organization, `recipe.group([names...])` concatenates compatible selections in the
given order, `recipe.separate(names)` disables automatic grouping for those parameters, and
`recipe.share(parameter, target)` binds equal-shaped parameters to the same physical data.
Explicit groups must be disjoint and use unsplit selections with matching format, layout, method
and method parameters. NVFP4 parents also require a common weight divisor. Automatic grouping is
limited to built-in methods; custom methods can request explicit groups.

Grouping chooses storage. Model execution code chooses the supported fused implementation. The
loader uploads the stored representation, without repacking an inconvenient arrangement.

## Read another source

`--model` supplies the main config, default resources and the source named `base`. Add other
Safetensors sources with repeated `--source NAME=PATH`; they are opened when used. Single-file
Safetensors and indexed shards are supported. Additional tensor-only sources can omit model config;
sources carrying config are checked against the relevant model geometry.

To replace a logical parameter from another compatible checkpoint in a recipe:

```python
name = "text/layers/0/mlp/down"
recipe.assign(
    name,
    source=model.source(name, sources["alternate"]),
    format="q6_g64_fp16",
    method="grouped_absmax",
)
```

Supply `--source alternate=/path/to/alternate-checkpoint`. `model.source` applies the architecture's
source-name and axis mapping, including Q/gate extraction. The built-in compressed-tensors reader
understands the implemented per-row FP8 and NVFP4 code/scale conventions. It can expose decoded
values for another quantizer or encoded rows for exact import.

For another file format or quantization convention, provide a `LogicalSource`. Its value reader
accepts flat C-order element bounds and returns exactly that range. For example, a recipe can read
a logical matrix from a NumPy file stored beside the recipe:

```python
from pathlib import Path
import numpy as np
import torch
from tools.convert.sources.logical import LogicalSource


def configure(model, recipe, sources):
    name = "text/layers/0/mlp/down"
    path = Path(__file__).with_name("mlp-down.npy")
    data = np.load(path, mmap_mode="r")
    if tuple(data.shape) != model.parameters[name].shape or not data.flags.c_contiguous:
        raise ValueError("mlp-down.npy must have the logical shape and C-order storage")

    def read_values(begin, end):
        values = data.reshape(-1)[begin:end].astype(np.float32, copy=True)
        return torch.from_numpy(values)

    source = LogicalSource(tuple(data.shape), str(path), read_values)
    recipe.assign(name, source=source, format="q6_g64_fp16", method="grouped_absmax")
```

Use this as an override. The NumPy file must already follow the logical row/column order. For an
unfamiliar quantized source, its reader performs the corresponding decoding before returning
values. To preserve existing compatible encoded words, also provide `read_encoded` returning
`EncodedRows`, and the format's required divisor accessors. Their definitions are in
[`sources/logical.py`](../tools/convert/sources/logical.py).

## Write a conversion method

A method receives a `PrepareRequest` and returns `request.job(produce=...)`. Preparation validates
the target and determines auxiliary values. The `produce` function reads bounded source regions
and writes values or codes/scales through `TensorOutput`; the writer owns placement and file I/O.

This example adds explicit clipping before the existing grouped quantizer. It demonstrates the
method interface; the clipping threshold is a numerical choice made by the recipe author.

```python
import math
import torch
from tools.artifact.formats import QuantFormat, get_format
from tools.convert.quantization.groupwise import quantize_matrix


def clipped_grouped(request):
    if len(request.target.shape) != 2 or not isinstance(
        get_format(request.target.format), QuantFormat
    ):
        raise ValueError("clipped_grouped requires a grouped-integer matrix")
    limit = float(request.parameters["clip"])
    if not math.isfinite(limit) or limit <= 0 or request.rows_per_chunk <= 0:
        raise ValueError("clip and rows_per_chunk must be positive")
    n, k = request.target.shape

    def produce(output):
        for begin in range(0, n, request.rows_per_chunk):
            end = min(n, begin + request.rows_per_chunk)
            values = request.values(begin * k, end * k).reshape(end - begin, k)
            if not bool(torch.isfinite(values).all()):
                raise ValueError("source contains non-finite values")
            encoded = quantize_matrix(
                values.clamp(-limit, limit),
                request.target.format,
                device=request.device,
            )
            output.write_codes(begin, encoded.codes, encoded.scales)

    return request.job(produce=produce)


def configure(model, recipe, sources):
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method=clipped_grouped,
        parameters={"clip": 1.0},
    )
```

Use this as an override. `request.values` traverses the prepared logical inputs in parent order,
including explicit groups. `output.write_codes` performs the registered packing and validates
codes/scales; the method should not duplicate that byte-layout logic. Direct output uses
`output.write_values`. Keep source blocks and temporary device tensors bounded to the method's
working set. `--rows-per-chunk` defaults to 512; custom methods own how they use it.

## Resources, files and inspection

Text includes `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and
`generation_config.json`. Vision adds its image and video processor configs. Resources come from
`--model`; `--resource ROLE=PATH` replaces a selected resource:

```text
--resource chat_template.jinja=/path/to/chat_template.jinja
```

The official conversion examples select these maintained templates:

| Model | Template | Defaults |
|---|---|---|
| Qwen3.6 Dense/MoE | [qwen3_6.jinja](../tools/chat_templates/qwen3_6.jinja) | thinking on; closed-turn reasoning omitted |
| Qwen3.8 | [qwen3_8.jinja](../tools/chat_templates/qwen3_8.jinja) | thinking on; effort `xhigh`; closed-turn reasoning retained |

Use your own Jinja file to change the artifact's default template. A startup
[`--chat-template FILE`](cli.md#text-input) overrides the stored template.
`generation_config.json` is preserved; sampling presets remain determined by the architecture
and explicit application/request settings.

The default maximum file size is 32,000,000,000 bytes, including framing. Smaller artifacts remain
one file. Larger artifacts use an entry such as `models/my_qwen.ninfer` plus
`my_qwen.ninfer.part-0001`, `my_qwen.ninfer.part-0002`, and so on in the same directory. Pass only the
entry path to NInfer and keep all its recorded parts together. `--max-file-bytes` changes the limit.

Conversion writes `models/my_qwen.ninfer.conversion.json` alongside the artifact, recording sources,
methods, formats, component configs, files and timing. Existing output files are not overwritten.
The report is useful for reproducing a recipe; the Engine reads the artifact itself.

```bash
python3 -m tools.artifact.inspect models/my_qwen.ninfer --objects --bindings
python3 -m tools.artifact.inspect models/my_qwen.ninfer --json
```

Inspection reads directory facts without running inference. Conversion rejects missing logical
coverage, invalid source geometry, unsupported encodings and invalid method output. Actual Op
support is checked by consumers during preparation, resource queries, warmup or execution. A
valid file may need additional Op support before its chosen combination can run. Exercise the
phases and optional components you intend to use through the normal [CLI](cli.md) or
[serving](serving.md) route.
